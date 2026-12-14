# Sticky MoE Cache (`--moe-cache-sticky`)

**Sticky MoE** is an opt-in operating mode for `llama_moe_cache` (`-cmoe --moe-cache-mib <N> --moe-cache-sticky`) designed for memory-constrained unified-memory or VRAM-limited hosts (such as a **16 GB Apple M4 Mac Mini** running `n = 1` Metal/ANE inference) where a quantized MoE model is slightly larger than the desired resident RAM budget (e.g. a `9.7–11.0 GiB` model targeting `~8.0 GiB` resident model memory so `2+ GiB` remains free for a long KV cache).

Instead of stalling every decode token on synchronous SSD reads when the router selects an uncached expert, Sticky MoE **masks the router to only pick from the currently resident expert subset** (guaranteeing **100% cache hits** and **zero synchronous SSD stalls**), while **tracking the unmasked router's true preferences via per-expert exponential moving averages (Vote-EMA / Usage-EMA)** and **promoting persistently hot cold experts asynchronously on a background I/O thread**.

---

## 1. Motivation: Why Standard MoE NVMe Streaming Stalls

Standard `llama_moe_cache` (ClassLRU, without `--moe-cache-sticky`) keeps a GPU cache of $C < E$ experts per layer and serves misses synchronously:

1. On every layer $l$, the graph splits before `MUL_MAT_ID` so the CPU can read `selected_experts` from the GPU (`ggml_backend_synchronize`).
2. Every uncached expert selected by the current token is read synchronously from disk (`O_DIRECT` / mmap) and uploaded into the cache before that layer's `MUL_MAT_ID` can execute.
3. For a 40-layer, 256-expert, top-8 MoE model at 80% cache capacity, even with Zipfian routing, $\sim 5\text{--}15\%$ of selected experts miss per token — i.e. **15–40 synchronous SSD reads per token** plus **40 GPU↔CPU synchronization barriers per token**.
4. Worse, on a 16 GB unified-memory system, mmap page faults pollute the OS page cache and trigger memory pressure / swap thrashing.

Sticky MoE eliminates **both** bottlenecks:
- **Zero synchronous SSD stalls** during decode (and optionally during prefill).
- **Zero per-layer GPU↔CPU graph splits** (the entire forward pass runs in a single unbroken GPU command buffer).
- **Zero OS page-cache pollution** (`F_NOCACHE` on macOS, `POSIX_FADV_DONTNEED` on Linux, and no host-expert `mlock`/pinning).

---

## 2. Exact Algorithm & Data Structures

### 2.1 Per-Layer Contiguous Bank Slicing & Startup Pre-Fill

Given `--moe-cache-mib <M>` and `-cmoe`:

1. Host-resident MoE layers on each GPU device are grouped by identical expert tensor layout (shape, quantization type, scale layout). Budget is split across groups proportionally to each group's total host expert bytes, so every group caches the same fraction of its experts.
2. Unlike standard ClassLRU (which pools slots across all layers in a group and exposes all `g.n_slots` to `MUL_MAT_ID`), Sticky MoE partitions each group's bank into **equal, contiguous per-layer slices**:

   ```math
   \text{cap} = \min\!\left(E,\; \left\lfloor \frac{g.\text{n\_slots}}{|g.\text{layers}|} \right\rfloor\right)
   ```

   Layer $l$ at index $i$ in group $g$ owns physical slots $[\,i \cdot \text{cap},\; (i+1) \cdot \text{cap}\,)$, exposed via a compact `ggml_view_3d` with `ne[2] = cap`.
   - Eliminates cross-layer slot starvation.
   - Keeps `MUL_MAT_ID` `ne[2]` small ($\le E$), allowing sticky caching to run cleanly during large-batch prefill as well as decode.
   - Requires $\text{cap} \ge k$ (`n_expert_used`); if $\text{cap} = E$, the layer is 100% resident and masking/promotion are bypassed with zero overhead.
3. Two tiny per-layer tensors are allocated in the GPU cache buffer (alongside the banks):
   - `sticky_mask_dev`: `F32 [E, 1]` additive router mask (`0.0f` for cached experts, `-1e30f` for uncached experts).
   - `sticky_slot_map_dev`: `I32 [1, E]` mapping expert ID $e \in [0, E)$ to its local slot $s \in [0, \text{cap})$ (or `cap` if uncached).
4. **Startup pre-fill**: Experts $e \in [0, \text{cap})$ are loaded sequentially in 16 MiB chunks via `pread()` (`F_NOCACHE` on macOS / `POSIX_FADV_DONTNEED` on Linux) into each layer's bank slice (`~1.2 s` for `6.5 GiB` on NVMe). Initial state:

   ```math
   \begin{aligned}
   \text{slot\_map}[e] &= \begin{cases} e & e < \text{cap} \\ \text{cap} & e \ge \text{cap} \end{cases}, &
   \text{mask}[e] &= \begin{cases} 0.0 & e < \text{cap} \\ -10^{30} & e \ge \text{cap} \end{cases} \\
   \text{vote\_ema}[e] &= 0.0, &
   \text{use\_ema}[e] &= \begin{cases} 1/E & e < \text{cap} \\ 0.0 & e \ge \text{cap} \end{cases}
   \end{aligned}
   ```
5. **Host pinning & direct-IO reader disabled**: In sticky mode, `moe_cache_pins::pin()` and `moe_cache_reader` are skipped so host mmap'd experts are never page-locked into RAM and no 64 MiB direct-IO staging ring is allocated.
6. **GPU-mirrored Hadamard transforms**: For Hadamard-folded weights (`prism.hadamard`, e.g. `D4_INT8` / `E8_INT8`), any host-resident rotation matrix and sign vectors used by cached experts are deduplicated and mirrored once onto the cache GPU (`~266 KiB` total for Qwen4). This prevents `-cmoe` from bouncing every layer's Hadamard input transform GPU → CPU → GPU.

---

### 2.2 Masked Routing in the Compute Graph (`llm_graph_context::build_moe_ffn`)

For each cached MoE layer $l$ (when `cap < E` and either $n_{\text{tokens}} \le 32$ or `LLAMA_MOE_CACHE_STICKY_PREFILL=1`):

1. **Capture unmasked logits**: Immediately after computing router logits $z \in \mathbb{R}^{E \times T}$ (including `gate_inp_b` if present), `raw_logits = z` is saved and marked `ggml_set_output(raw_logits)` inside `llama_moe_cache::build_lookup()` so `ggml_gallocr` keeps it alive on device until `post_compute()`.
2. **Apply additive device mask**:
   - **Pure Softmax gating** (`SOFTMAX`, no `exp_probs_b`, no expert groups, non-Llama4/GroveMoE — e.g. Qwen3/Qwen4/Mixtral):

     ```math
     z_{\text{masked}} = z + \text{sticky\_mask\_dev}
     ```

     added **before** `ggml_soft_max`. Because `exp(-1e30) == 0`, uncached experts receive exact probability `0`, and cached experts' probabilities are automatically renormalized over the cached subset. Furthermore, `SOFT_MAX -> ARGSORT_TOP_K -> GET_ROWS` remains intact so backend `TOPK_MOE` kernel fusion still triggers.
   - **Biased / Sigmoid / Softmax-Weight / Grouped gating** (e.g. DeepSeek-V3, Llama4, GroveMoE):

     ```math
     \text{selection\_probs}_{\text{masked}} = \text{selection\_probs} + \text{sticky\_mask\_dev}
     ```

     added immediately **before** `ggml_argsort_top_k`. Uncached experts are excluded from top-$k$ selection while the selected cached experts keep their exact unbiased `probs` (followed by `norm_w` renormalization if enabled).
3. **Zero-split slot lookup**: `build_lookup()` emits `slots = ggml_get_rows(sticky_slot_map_dev, selected_experts)`. Because `sticky_slot_map_dev` resides in GPU weight memory (not host memory), `ggml_backend_sched` creates **zero graph splits** and **zero per-layer CPU synchronization points**.

---

### 2.3 Single Post-Step Update (`llama_moe_cache::post_compute`)

After `ggml_backend_sched_graph_compute_async(sched, gf)` completes a ubatch (in `llama_context::graph_compute()`), `moe_cache->post_compute(gf)` runs **once per step**:

1. **Batched readback & single sync**: Identifies all active sticky layers whose `raw_logits` tensor appears as an output node of `gf`, queues `ggml_backend_tensor_get_async()` for each layer's `raw_logits` (total $40 \times 256 \times 4\text{ B} = 40\text{ KiB}$ during decode), and calls `ggml_backend_synchronize(backend)` **once per GPU device**. At this point the GPU is completely idle between ubatches.
2. **Commit ready promotions (async mode)**: Drains any completed prefetches for layer $l$ from the background worker's `ready_by_layer[l]` queue. Because the GPU is idle between steps, **no slot is actively executing** — there is zero active-slot eviction conflict and zero deferred commits even after large prefill batches.
   - Victim slot selection:

     ```math
     s_{\text{out}} = \arg\min_{0 \le s < \text{cap}} \text{use\_ema}\!\left[\text{key\_of}[s]\right], \quad e_{\text{out}} = \text{key\_of}[s_{\text{out}}]
     ```

   - Asynchronous upload of the staged expert's weight projections (`gate`, `up`, `down` or `gate_up`) and per-expert scales into physical slot `sticky_slot_base + s_out`.
   - Atomic metadata swap:

     ```math
     \begin{aligned}
     \text{slot\_map}[e_{\text{out}}] &\leftarrow \text{cap}, \quad \text{slot\_map}[e_{\text{in}}] \leftarrow s_{\text{out}}, \quad \text{key\_of}[s_{\text{out}}] \leftarrow e_{\text{in}} \\
     \text{mask}[e_{\text{out}}] &\leftarrow -10^{30}, \quad \text{mask}[e_{\text{in}}] \leftarrow 0.0 \\
     \text{use\_ema}[e_{\text{in}}] &\leftarrow \max\!\left(\text{use\_ema}[e_{\text{in}}],\; \text{vote\_ema}[e_{\text{in}}]\right)
     \end{aligned}
     ```

     *(Seeding `use_ema[e_in]` with at least `vote_ema[e_in]` gives a newly promoted expert immediate protection against thrashing/ping-pong eviction.)*
3. **Vote-EMA & Usage-EMA update**: For each token $t \in [0, T)$ in the ubatch, compute the unmasked softmax distribution $p_t = \operatorname{softmax}(z[:, t])$ from `raw_logits` and update:

   ```math
   \begin{aligned}
   \text{vote\_ema}[e] &\leftarrow \beta_v \cdot \text{vote\_ema}[e] + (1 - \beta_v) \cdot p_t[e] && \forall e \in [0, E) \\
   \text{use\_ema}[e]  &\leftarrow \beta_u \cdot \text{use\_ema}[e]  + (1 - \beta_u) \cdot p_t[e] && \forall e \text{ currently cached}
   \end{aligned}
   ```

   Default decays:
   - $\beta_v = 0.95$ (half-life $\approx 13.5$ tokens): responsive to domain/topic shifts.
   - $\beta_u = 0.98$ (half-life $\approx 34.3$ tokens): slower decay for incumbents so useful cached experts are not evicted by brief noise.
4. **Hysteresis promotion rule**: Find the highest-voted uncached expert not already in flight, and the coldest currently cached expert:

   ```math
   e_{\text{in}} = \arg\max_{\substack{e \notin \mathcal{C} \\ e \notin \text{in\_flight}}} \text{vote\_ema}[e], \qquad u_{\min} = \min_{e \in \mathcal{C}} \text{use\_ema}[e]
   ```

   Enqueue $e_{\text{in}}$ to the background prefetcher **if and only if**:

   ```math
   \text{vote\_ema}[e_{\text{in}}] \ge \theta_{\min} \quad \text{AND} \quad \text{vote\_ema}[e_{\text{in}}] > r \cdot u_{\min}
   ```
   Defaults: $\theta_{\min} = 0.004$ (`LLAMA_MOE_CACHE_STICKY_MIN_VOTE`), hysteresis ratio $r = 1.50$ (`LLAMA_MOE_CACHE_STICKY_HYST`), rate-limited to `max_swaps = 1` per layer per decode step (up to `min(4, 2 * max_swaps)` at the end of a prefill ubatch with $T \ge 16$).
   - Layers are iterated in **round-robin order** (`(rr_offset + i) % n_layers`) each step so deeper layers can never starve on staging-pool capacity during cold warmup.
   - In deterministic benchmark mode (`LLAMA_MOE_CACHE_STICKY_SYNC=1`), `enqueue()` reads synchronously and `commit_ready()` runs immediately after the enqueue loop so token $t$'s promotions take effect deterministically on token $t + 1$.
5. **Upload dirty masks & release staging buffers**: For any layer whose resident set changed, asynchronously upload the updated 1 KiB `sticky_mask_dev` and 1 KiB `sticky_slot_map_dev`. If any staged expert buffers were uploaded, synchronize each device **once** before returning those buffers to `free_bufs`.

---

### 2.4 Background Async Prefetcher (`sticky_prefetcher`)

- Single dedicated background worker thread + **64 lazily-allocated staging buffers** (`~0.8–1.0 MiB` each only when touched; zero cost for unused slots).
- Opens read-only file descriptors directly to the mmap'd GGUF shards:
  - **macOS (`__APPLE__`)**: sets `fcntl(fd, F_NOCACHE, 1)` on open and uses `pread()`. Cold expert reads bypass the unified-memory buffer cache completely.
  - **Linux (`__linux__`)**: uses `pread()` followed immediately by `posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)` to evict cold expert pages from the OS page cache.
  - **Other platforms / non-mmap**: falls back transparently to `memcpy` from `w->data`.
- Because decode never waits on `pending_q`, slow SSD I/O only delays *when* a newly hot expert enters the cache by 1–2 tokens — **never** the latency of the current token.

---

### 2.5 Prefill Behavior (`LLAMA_MOE_CACHE_STICKY_PREFILL`)

- **`LLAMA_MOE_CACHE_STICKY_PREFILL=1` (default)**: Large prefill batches ($T > 32$) also execute through the sticky cache banks with zero temporary full-layer GPU upload buffers and zero synchronous SSD reads. The EMA tracks every prompt token and queues domain-relevant promotions at the end of each prefill ubatch so decode starts warmed up for the prompt's domain.
- **`LLAMA_MOE_CACHE_STICKY_PREFILL=0`**: Large prefill batches ($T > 32$) fall back to standard unmasked full-layer execution (copying cached experts device-to-device via `copy_experts()` and uploading uncached experts from host), while decode ($T \le 32$) runs in sticky mode. Useful if you have enough temporary memory headroom during prefill and want 100% exact unmasked prefill KV states.

---

## 3. CLI Flag & Environment Variables

### CLI Flag

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--moe-cache-sticky` | `LLAMA_ARG_MOE_CACHE_STICKY` | `false` | Enable Sticky MoE mode on top of `-cmoe --moe-cache-mib <N>`. Forces `moe_cache_cpu_share = 0`. |

> **Note:** `--moe-cache-sticky` requires `-cmoe` (or `-ot` placing MoE experts on CPU) and `--moe-cache-mib <N>` (with $N > 0$).

### Environment Tuning Knobs

| Environment Variable | Default | Range | Meaning |
|---|---|---|---|
| `LLAMA_MOE_CACHE_STICKY_DECAY` | `0.95` | `[0.50, 0.999]` | $\beta_v$: Vote-EMA decay on unmasked router probabilities (all experts). |
| `LLAMA_MOE_CACHE_STICKY_USE_DECAY` | `0.98` | `[0.50, 0.9995]` | $\beta_u$: Usage-EMA decay on cached incumbents (victim selection). |
| `LLAMA_MOE_CACHE_STICKY_HYST` | `1.50` | `[1.00, 10.0]` | $r$: Hysteresis multiplier (`vote_ema[e_in] > r * use_ema[e_out]`). Higher = fewer swaps, slower adaptation. |
| `LLAMA_MOE_CACHE_STICKY_MIN_VOTE` | `0.004` | `[0.0, 0.50]` | $\theta_{\min}$: Minimum `vote_ema` floor to ignore rare-expert noise. |
| `LLAMA_MOE_CACHE_STICKY_MAX_SWAPS` | `1` | `[0, 8]` | Max promotions enqueued per layer per decode step (`0` = static frozen cache). |
| `LLAMA_MOE_CACHE_STICKY_PREFILL` | `1` | `0 \| 1` | `1`: use sticky cache during large prefill batches (`n_tokens > 32`); `0`: unmasked prefill + sticky decode. |
| `LLAMA_MOE_CACHE_STICKY_SYNC` | `0` | `0 \| 1` | `0`: non-blocking background thread; `1`: deterministic synchronous staging (for reproducible PPL benchmarks). |

### Telemetry Log Line

On context teardown, Sticky MoE logs a summary line:

```text
llama_moe_cache (sticky): hits = 185072, fallback_misses = 0 (hit rate = 100.00%), swaps_committed = 2251 (enqueued = 2256, deferred = 0, 3.89 swaps/tok), avg_dropped_top_k_mass = 7.60%, async_read = 1797.75 MiB
```

- `hits` / `fallback_misses`: expert evaluations served from resident slots (`100.00%` hit rate).
- `swaps_committed` / `enqueued` / `deferred`: background promotions committed, enqueued, and deferred (`0` deferred in zero-split post-step mode).
- `avg_dropped_top_k_mass`: mean fraction of the unmasked router's top-$k$ probability mass that fell on uncached experts (starts higher during cold `0..cap-1` warmup and drops toward `~3–6%` once warmed into the active domain).
- `async_read`: total bytes read asynchronously from disk via `pread`.

---

## 4. Measured Benchmarks

Measured on **Qwen4-35B-A3B** (40 MoE layers, 256 experts/layer, top-8 active, Hadamard-folded `D4_INT8`/`E8_INT8` + `iq4_nl` KV cache, Vulkan0) starting **completely cold** from arbitrary experts `[0 .. cap-1]` with real `pread + POSIX_FADV_DONTNEED` I/O:

### 4.1 Quality (`llama-perplexity` on `review_12k.txt`, `-c 512 -b 512 -ub 32 --chunks 16`)

| Model | Mode | Resident Model RAM | PPL (`review_12k`) | Δ PPL vs 100% GPU | Hit Rate |
|---|---|---:|---:|---:|---:|
| `Qwen4-35B-A3B-E8-exp5.gguf` (`9.67 GiB`) | 100% GPU (unmasked) | `9.67 GiB` | `2.6374` | `—` | `100%` |
| `Qwen4-35B-A3B-E8-exp5.gguf` (`9.67 GiB`) | **Sticky 80% (`6650 MiB`, async)** | **`8.04 GiB`** | **`2.6869`** | **`+0.0495`** | **`100.00%`** |
| `Qwen4-35B-A3B-D4E8-balanced.gguf` (`10.96 GiB`) | 100% GPU (unmasked) | `10.96 GiB` | `2.5805` | `—` | `100%` |
| `Qwen4-35B-A3B-D4E8-balanced.gguf` (`10.96 GiB`) | **Sticky 70% (`6650 MiB`, async)** | **`8.13 GiB`** | **`2.6576`** | **`+0.0771`** | **`100.00%`** |
| `Qwen4-35B-A3B-D4E8-balanced.gguf` (`10.96 GiB`) | **Sticky 70% (`6650 MiB`, `SYNC=1`)** | **`8.13 GiB`** | **`2.6197`** | **`+0.0392`** | **`100.00%`** |

> Even at **70% cache capacity (`8.13 GiB` RAM)**, `D4E8-balanced` with Sticky MoE beats `E8-exp5` at 80% Sticky (`2.6576` vs `2.6869`) and nearly matches 100%-resident `E8-exp5` (`2.6374`) while saving `1.54 GiB` of RAM.

### 4.2 Speed (`llama-cli`, `n = 1`, cold start, `-ctk iq4_nl -ctv iq4_nl -fa on`)

**Short coding generation (`-n 128`) vs Non-Sticky ClassLRU:**

| Config (`E8-exp5`, `6650 MiB` = 81.2% cache) | Prompt | Decode TG | Hit Rate | I/O Uploaded / Read |
|---|---:|---:|---:|---:|
| 100% GPU (no `-cmoe`, `9.67 GiB` RAM) | `118.9 t/s` | `29.3 t/s` | `100%` | `0 MiB` |
| **Sticky MoE 80% (`8.04 GiB` RAM, real `pread`)** | **`91.0 t/s`** | **`25.2 t/s`** | **`100.00%`** | **`829.6 MiB` async** |
| Non-Sticky ClassLRU 80% (warm RAM page cache!) | `40.0 t/s` | `19.9 t/s` | `89.34%` | `4,525.5 MiB` sync |

**Sustained 512-token generation (`-n 512`):**

| Model & Mode | Resident Model RAM | Decode TG | % of 100% GPU |
|---|---:|---:|---:|
| `E8-exp5` 100% GPU | `9.67 GiB` | `25.0 t/s` | `100.0%` |
| **`E8-exp5` Sticky 80% (`6650 MiB`)** | **`8.04 GiB`** | **`24.3 t/s`** | **`97.2%`** |
| `D4E8-balanced` 100% GPU | `10.96 GiB` | `25.8 t/s` | `100.0%` |
| **`D4E8-balanced` Sticky 70% (`6650 MiB`)** | **`8.13 GiB`** | **`23.8 t/s`** | **`92.2%`** |

### 4.3 Domain-Shift Adaptivity (Cross-Domain Simulation)

Switching abruptly from C headers (`headers_c`) to C++ code review (`review_cpp`) at 80% cache capacity (`205/256` experts/layer):
- Static 80% (no promotion): `+0.4709` PPL degradation on the new domain.
- Sticky MoE Vote-EMA: **`+0.0466`** PPL degradation (**10× smaller loss**), adapting within ~30–50 tokens via background swaps.

---

## 5. Recommended 16 GB Apple M4 Mac Mini Configurations

For `Qwen4-35B-A3B` with `iq4_nl` KV cache (`7,200 B/tok` = `7.03 KiB/tok` + `~92 MiB` fixed GDN state → **`2.0 GiB` fits ~285K tokens**):

### Option A: `Qwen4-35B-A3B-D4E8-balanced.gguf` (`10.96 GiB` disk → `~8.13 GiB` resident @ 70% sticky) — Best Quality
```bash
llama-server \
  -m Qwen4-35B-A3B-D4E8-balanced.gguf \
  --ple Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
  --load-mode mmap -fit off -ngl 99 \
  -cmoe --moe-cache-mib 6650 --moe-cache-sticky \
  -c 262144 -np 1 -b 2048 -ub 2048 \
  -ctk iq4_nl -ctv iq4_nl -fa on
```

### Option B: `Qwen4-35B-A3B-E8-exp5.gguf` (`9.67 GiB` disk → `~8.04 GiB` resident @ 80% sticky) — Fastest / Lowest SSD I/O
```bash
llama-server \
  -m Qwen4-35B-A3B-E8-exp5.gguf \
  --ple Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
  --load-mode mmap -fit off -ngl 99 \
  -cmoe --moe-cache-mib 6650 --moe-cache-sticky \
  -c 262144 -np 1 -b 2048 -ub 2048 \
  -ctk iq4_nl -ctv iq4_nl -fa on
```

Both configurations leave `~5.5–6.0 GiB` of unified memory for macOS + compute scratch + `2.0 GiB` of `iq4_nl` KV cache (`256K` context), with zero synchronous SSD stalls and `F_NOCACHE` preventing page-cache bloat.
