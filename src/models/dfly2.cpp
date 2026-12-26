#include "models.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

// =============================================================================
// DFly2-KV v2 (shisuiki/Qwen4-35B-A3B-DFly2, R2-Lean-445M)
// Zero-KV block-parallel speculative drafter reading Qwen4's QSA KV cache
// directly from ctx_other (layers [23, 27, 31, 35] in Stage B + layer 39 in Stage C).
// =============================================================================

void llama_model_dfly2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key("dfly2.block_size",                         block_size,          false);
    ml.get_key("dfly2.hc_count",                           hc_count,            false);
    ml.get_key("dfly2.hc_lowrank",                         hc_lowrank,          false);
    ml.get_key("dfly2.input_hc_count",                     input_hc_count,      false);
    ml.get_key("dfly2.b3_adapter_rank",                    b3_adapter_rank,     false);
    ml.get_key("dfly2.correction_kv_layer",                correction_kv_layer, false);
    ml.get_key("dfly2.hidden_correction_intermediate_size", hc_inter_size,      false);
    ml.get_key("dfly2.attentive_correction_block_gated",   block_gated,         false);

    uint32_t n_kv_layers = 0;
    ml.get_arr_n("dfly2.target_kv_layers", n_kv_layers, false);
    if (n_kv_layers > 0) {
        target_kv_layers.resize(n_kv_layers);
        ml.get_arr("dfly2.target_kv_layers", target_kv_layers, true);
    } else {
        target_kv_layers = { 23, 27, 31, 35 };
    }

    hparams.causal_attn = false;
    LLAMA_LOG_INFO("%s: DFly2-KV v2: n_layer=%u, block_size=%u, hc=%u (in=%u, lr=%u), corr_layer=%u, inter_hc=%u\n",
            __func__, hparams.n_layer(), block_size, hc_count, input_hc_count, hc_lowrank,
            correction_kv_layer, hc_inter_size);
}

void llama_model_dfly2::load_arch_tensors(llama_model_loader & ml) {
    GGML_UNUSED(ml);
    LLAMA_LOAD_LOCALS;

    const int64_t H       = n_embd;
    const int64_t hc_dim  = H * hc_count;
    const int64_t in_hcd  = H * input_hc_count;
    const int64_t n_hd    = hparams.n_embd_head_k();
    const int64_t n_q     = hparams.n_head() * n_hd;
    const int64_t n_kv    = hparams.n_head_kv() * n_hd;
    const int64_t n_ff_l  = hparams.n_ff(0);
    const int64_t n_slots = block_size - 1;

    auto ct_out = [&](const std::string & name, const std::initializer_list<int64_t> & ne, int flags = 0) {
        return create_tensor(LLM_TN_IMPL(arch, LLM_TENSOR_OUTPUT, name, -1), ne, flags);
    };
    auto ct_blk = [&](const std::string & name, int bid, const std::initializer_list<int64_t> & ne, int flags = 0) {
        return create_tensor(LLM_TN_IMPL(arch, LLM_TENSOR_ATTN_Q, name, bid), ne, flags);
    };

    // Stage A
    stage_a.slot0_gate            = ct_out("stage_a.slot0_gate",                   { H, (int64_t) hc_count });
    stage_a.mask_emb              = ct_out("stage_a.mask_emb",                     { H, (int64_t) hc_count, n_slots });
    stage_a.slot_gate             = ct_out("stage_a.slot_gate",                    { H, (int64_t) hc_count, n_slots });
    stage_a.pre_fc_norm_embedding = ct_out("stage_a.pre_fc_norm_embedding.weight", { H });
    stage_a.pre_fc_norm_hidden    = ct_out("stage_a.pre_fc_norm_hidden.weight",    { in_hcd });
    stage_a.fc_embedding          = ct_out("stage_a.fc_embedding.weight",          { H, H });
    stage_a.fc_hidden             = ct_out("stage_a.fc_hidden.weight",             { H, H });
    stage_a.b3_down               = ct_out("stage_a.b3_down.weight",               { H, (int64_t) b3_adapter_rank });
    stage_a.b3_up                 = ct_out("stage_a.b3_up.weight",                 { (int64_t) b3_adapter_rank, hc_dim });

    // Stage B layers
    dfly_layers.resize(n_layer);
    for (int i = 0; i < n_layer; ++i) {
        auto & L = dfly_layers[i];
        const std::string p = "blk." + std::to_string(i) + ".";

        L.attn_hc.hc_norm      = ct_blk(p + "attn_hc.hc_norm.weight",              i, { hc_dim });
        L.attn_hc.mix_down     = ct_blk(p + "attn_hc.input_mix_weight_down.weight",i, { hc_dim, (int64_t) hc_lowrank });
        L.attn_hc.mix_up       = ct_blk(p + "attn_hc.input_mix_weight_up.weight",  i, { (int64_t) hc_lowrank, hc_dim });
        L.attn_hc.block_inject = ct_blk(p + "attn_hc.block_inject_weight.weight",  i, { hc_dim, (int64_t) hc_count });

        L.q_proj = ct_blk(p + "self_attn.q_proj.weight", i, { H, n_q * 2 });
        L.k_proj = ct_blk(p + "self_attn.k_proj.weight", i, { H, n_kv });
        L.v_proj = ct_blk(p + "self_attn.v_proj.weight", i, { H, n_kv });
        L.o_proj = ct_blk(p + "self_attn.o_proj.weight", i, { n_q, H });
        L.q_norm = ct_blk(p + "self_attn.q_norm.weight", i, { n_hd });
        L.k_norm = ct_blk(p + "self_attn.k_norm.weight", i, { n_hd });

        L.mlp_hc.hc_norm      = ct_blk(p + "mlp_hc.hc_norm.weight",               i, { hc_dim });
        L.mlp_hc.mix_down     = ct_blk(p + "mlp_hc.input_mix_weight_down.weight", i, { hc_dim, (int64_t) hc_lowrank });
        L.mlp_hc.mix_up       = ct_blk(p + "mlp_hc.input_mix_weight_up.weight",   i, { (int64_t) hc_lowrank, hc_dim });
        L.mlp_hc.block_inject = ct_blk(p + "mlp_hc.block_inject_weight.weight",   i, { hc_dim, (int64_t) hc_count });

        L.gate_proj = ct_blk(p + "mlp.gate_proj.weight", i, { H, n_ff_l });
        L.up_proj   = ct_blk(p + "mlp.up_proj.weight",   i, { H, n_ff_l });
        L.down_proj = ct_blk(p + "mlp.down_proj.weight", i, { n_ff_l, H });
    }

    // Final HC3 mixer
    final_hc_mixer.hc_norm  = ct_out("final_hc_mixer.hc_norm.weight",               { hc_dim });
    final_hc_mixer.mix_down = ct_out("final_hc_mixer.input_mix_weight_down.weight", { hc_dim, (int64_t) hc_lowrank });
    final_hc_mixer.mix_up   = ct_out("final_hc_mixer.input_mix_weight_up.weight",   { (int64_t) hc_lowrank, hc_dim });

    // Stage C (HiddenStatesCorrection + AttentiveCorrection)
    const int64_t inter = hc_inter_size;
    stage_c.hidden_hc_norm       = ct_out("hidden_correction.hidden_hc_norm.weight",       { hc_dim });
    stage_c.hidden_base_norm     = ct_out("hidden_correction.hidden_base_norm.weight",     { H });
    stage_c.embed_norm           = ct_out("hidden_correction.embed_norm.weight",           { H });
    stage_c.gate_proj_h          = ct_out("hidden_correction.gate_proj_h.weight",          { hc_dim, inter });
    stage_c.up_proj_h            = ct_out("hidden_correction.up_proj_h.weight",            { hc_dim, inter });
    stage_c.gate_proj_e          = ct_out("hidden_correction.gate_proj_e.weight",          { H, inter });
    stage_c.up_proj_e            = ct_out("hidden_correction.up_proj_e.weight",            { H, inter });
    stage_c.down_proj            = ct_out("hidden_correction.down_proj.weight",            { inter, H });

    stage_c.attn_q_in            = ct_out("hidden_correction.attention.q_in.weight",       { 2 * H, n_q });
    stage_c.attn_q_norm          = ct_out("hidden_correction.attention.q_norm.weight",     { n_hd });
    stage_c.attn_o_proj          = ct_out("hidden_correction.attention.o_proj.weight",     { n_q, H });
    if (block_gated) {
        stage_c.attn_k_blk_proj      = ct_out("hidden_correction.attention.k_blk_proj.weight",  { 2 * H, n_kv });
        stage_c.attn_v_blk_proj      = ct_out("hidden_correction.attention.v_blk_proj.weight",  { 2 * H, n_kv });
        stage_c.attn_k_blk_norm      = ct_out("hidden_correction.attention.k_blk_norm.weight",  { n_hd });
        stage_c.attn_block_sink      = ct_out("hidden_correction.attention.block_sink",         { (int64_t) hparams.n_head() });
        stage_c.attn_block_rel_bias  = ct_out("hidden_correction.attention.block_rel_bias",     { 16, (int64_t) hparams.n_head() });
        stage_c.attn_block_gate_bias = ct_out("hidden_correction.attention.block_gate_bias",    { 16, (int64_t) hparams.n_head() });
        stage_c.attn_block_gate      = ct_out("hidden_correction.attention.block_gate.weight",  { 2 * H, (int64_t) hparams.n_head() });
    }

    final_out_norm = ct_out("final_out_norm.weight", { H });
}

// Dummy graph for sched_reserve() during llama_init_from_model; actual drafting runs in llama_dfly2_draft_block().
std::unique_ptr<llm_graph_context> llama_model_dfly2::build_arch_graph(const llm_graph_params & params) const {
    auto g = std::make_unique<llm_graph_context>(params);
    ggml_tensor * dummy = ggml_new_tensor_1d(g->ctx0, GGML_TYPE_F32, 1);
    ggml_tensor * out   = ggml_scale(g->ctx0, dummy, 1.0f);
    ggml_build_forward_expand(g->gf, out);
    return g;
}

// =============================================================================
// Graph construction helpers for DFly2-KV v2
// =============================================================================
namespace {

static ggml_tensor * dfly2_rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, n, w);
}

// Grouped RMSNorm along dim 0 with group_size = H: x is [G*H, S], w is [G*H]
static ggml_tensor * dfly2_grouped_rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, int64_t H, int64_t G, float eps) {
    const int64_t S = x->ne[1];
    ggml_tensor * xr = ggml_reshape_3d(ctx, x, H, G, S);
    ggml_tensor * xn = ggml_rms_norm(ctx, xr, eps);
    xn = ggml_reshape_2d(ctx, xn, G * H, S);
    return ggml_mul(ctx, xn, w);
}

// Q4R2GatedResidual: returns {mixed [H, S], inj [hc_count, S] (or nullptr if !use_combine)}
static std::pair<ggml_tensor *, ggml_tensor *> dfly2_hc_mix(
        ggml_context * ctx,
        ggml_tensor  * hyper_h, // [hc_count * H, S]
        const llama_model_dfly2::hc_t & hc,
        int64_t H,
        int64_t hc_count,
        float   eps) {
    const int64_t S = hyper_h->ne[1];
    ggml_tensor * normed = dfly2_grouped_rms_norm(ctx, hyper_h, hc.hc_norm, H, hc_count, eps); // [hc*H, S]

    ggml_tensor * w = ggml_mul_mat(ctx, hc.mix_down, normed); // [lr, S]
    w = ggml_scale(ctx, w, 1.0f / (float) hc_count);
    w = ggml_silu(ctx, w);
    w = ggml_mul_mat(ctx, hc.mix_up, w);                      // [hc*H, S]
    w = ggml_sigmoid(ctx, w);

    // elementwise w * normed, then mean over hc_count streams
    ggml_tensor * prod = ggml_mul(ctx, w, normed);            // [hc*H, S]
    prod = ggml_reshape_3d(ctx, prod, H, hc_count, S);
    ggml_tensor * mixed = nullptr;
    for (int64_t c = 0; c < hc_count; ++c) {
        ggml_tensor * sl = ggml_view_2d(ctx, prod, H, S, prod->nb[2], c * prod->nb[1]);
        mixed = mixed ? ggml_add(ctx, mixed, sl) : ggml_cont(ctx, sl);
    }
    mixed = ggml_scale(ctx, mixed, 1.0f / (float) hc_count);  // [H, S]

    ggml_tensor * inj = nullptr;
    if (hc.block_inject) {
        inj = ggml_mul_mat(ctx, hc.block_inject, normed);     // [hc_count, S]
        inj = ggml_scale(ctx, inj, 1.0f / (float) hc_count);
        inj = ggml_sigmoid(ctx, inj);
        inj = ggml_scale(ctx, inj, 2.0f);                     // [hc_count, S]
    }
    return { mixed, inj };
}

// hyper_h + (out [H, S] * inj [hc_count, S]) -> [hc_count * H, S]
static ggml_tensor * dfly2_hc_combine(
        ggml_context * ctx,
        ggml_tensor  * hyper_h,
        ggml_tensor  * out,
        ggml_tensor  * inj,
        int64_t H,
        int64_t hc_count) {
    const int64_t S = hyper_h->ne[1];
    ggml_tensor * out3 = ggml_reshape_3d(ctx, out, H, 1, S);
    ggml_tensor * inj3 = ggml_reshape_3d(ctx, inj, 1, hc_count, S);
    ggml_tensor * scaled = ggml_mul(ctx, ggml_repeat_4d(ctx, out3, H, hc_count, S, 1),
                                         ggml_repeat_4d(ctx, inj3, H, hc_count, S, 1));
    return ggml_add(ctx, hyper_h, ggml_reshape_2d(ctx, scaled, hc_count * H, S));
}

// Gather selected post-RoPE (K, V) rows from ctx_other's KV cache for target layer tgt_il,
// un-rotating with self_k_rot / self_v_rot if quantized KV Hadamard rotation is active.
static std::pair<ggml_tensor *, ggml_tensor *> dfly2_gather_target_kv(
        ggml_context * ctx,
        const llama_kv_cache * kv,
        int32_t tgt_il,
        ggml_tensor * sel_cells, // [M] I32
        int64_t n_hd,
        int64_t n_head_kv,
        const std::vector<ggml_tensor *> & k_rots,
        const std::vector<ggml_tensor *> & v_rots) {
    const int64_t M = sel_cells->ne[0];
    ggml_tensor * k_raw = kv->get_k_storage(tgt_il); // [n_embd_k_gqa, kv_size, n_stream]
    ggml_tensor * v_raw = kv->get_v_storage(tgt_il);
    ggml_tensor * k_2d  = ggml_reshape_2d(ctx, k_raw, k_raw->ne[0], k_raw->ne[1] * k_raw->ne[2]);
    ggml_tensor * v_2d  = ggml_reshape_2d(ctx, v_raw, v_raw->ne[0], v_raw->ne[1] * v_raw->ne[2]);

    ggml_tensor * k_sel = ggml_get_rows(ctx, k_2d, sel_cells); // [n_hd*n_head_kv, M] F32
    ggml_tensor * v_sel = ggml_get_rows(ctx, v_2d, sel_cells); // [n_hd*n_head_kv, M] F32

    k_sel = ggml_reshape_3d(ctx, k_sel, n_hd, n_head_kv, M);
    v_sel = ggml_reshape_3d(ctx, v_sel, n_hd, n_head_kv, M);

    if ((size_t) tgt_il < k_rots.size() && k_rots[tgt_il]) {
        k_sel = llama_mul_mat_hadamard(ctx, k_sel, k_rots[tgt_il]);
    }
    if ((size_t) tgt_il < v_rots.size() && v_rots[tgt_il]) {
        v_sel = llama_mul_mat_hadamard(ctx, v_sel, v_rots[tgt_il]);
    }
    return { k_sel, v_sel };
}

// Collect active QSA cell indices (with stream offset) for target layer tgt_il
static std::vector<int32_t> dfly2_get_sel_cells(
        const llama_context  * ctx_tgt,
        const llama_kv_cache * kv,
        llama_seq_id           seq_id,
        int32_t                tgt_il) {
    const uint32_t kv_size = kv->get_size();
    const uint32_t stream  = kv->get_stream(seq_id);
    const int32_t  s_off   = (int32_t) (stream * kv_size);

    // Use saved QSA top-k indices if available and valid (sparse >2048 regime)
    if (const auto * saved = ctx_tgt->get_qsa_sel_rows(tgt_il)) {
        std::vector<int32_t> cells;
        cells.reserve(saved->size());
        for (int32_t c : *saved) {
            if (c >= 0 && (uint32_t) c < kv_size) {
                cells.push_back(c + s_off);
            }
        }
        if (!cells.empty()) {
            return cells;
        }
    }

    // Dense fallback: all cells belonging to seq_id
    const auto & kv_cells = kv->get_cells(seq_id);
    std::vector<int32_t> cells;
    const uint32_t n_used = kv_cells.size();
    cells.reserve(std::min<uint32_t>(n_used, 2056));
    for (uint32_t i = 0; i < n_used; ++i) {
        if (kv_cells.seq_has(i, seq_id)) {
            cells.push_back((int32_t) i + s_off);
        }
    }
    if (cells.empty()) {
        cells.push_back(s_off);
    }
    return cells;
}

// 2-stage or exact LM head argmax for [H, n_out] -> [n_out] I32
static ggml_tensor * dfly2_lm_head_argmax(ggml_context * ctx, ggml_tensor * w_out, ggml_tensor * cur) {
    static const int64_t k2stage = []() -> int64_t {
        const char * env = std::getenv("GGML_TARGET_2STAGE_HEAD");
        return env ? std::atoi(env) : 0;
    }();
    ggml_tensor * logits = nullptr;
    if (k2stage > 0 && cur->ne[1] <= 16) {
        if (ggml_tensor * w_coarse = llama_get_2stage_coarse_head(w_out, llama_dflash_2stage_head_type())) {
            const int64_t n_out   = cur->ne[1];
            const int64_t n_vocab = w_out->ne[1];
            const int64_t k_eff   = std::min<int64_t>(k2stage, n_vocab);
            ggml_tensor * coarse  = ggml_mul_mat(ctx, w_coarse, cur);          // [n_vocab, n_out]
            ggml_tensor * top_ids = ggml_top_k(ctx, coarse, (int) k_eff);      // [k_eff, n_out] I32
            ggml_tensor * w_sub   = ggml_get_rows(ctx, w_out, ggml_reshape_1d(ctx, top_ids, k_eff * n_out));
            w_sub = ggml_reshape_3d(ctx, w_sub, w_out->ne[0], k_eff, n_out);
            ggml_tensor * fine    = ggml_mul_mat(ctx, w_sub, ggml_reshape_3d(ctx, cur, cur->ne[0], 1, n_out));
            fine = ggml_reshape_2d(ctx, fine, k_eff, n_out);
            ggml_tensor * best_k  = ggml_argmax(ctx, fine);                    // [n_out] I32 (index into top_ids)
            // Gather winning token IDs: index = best_k + row * k_eff
            // For n_out == 1 (Stage C single-slot), just ggml_get_rows on top_ids[k_eff, 1]!
            if (n_out == 1) {
                ggml_tensor * tid_2d = ggml_reshape_2d(ctx, top_ids, 1, k_eff);
                return ggml_reshape_1d(ctx, ggml_get_rows(ctx, tid_2d, best_k), 1);
            }
            // For n_out > 1, fall through to exact matmul below (only used in Stage-B-only debug mode)
        }
    }
    logits = ggml_mul_mat(ctx, w_out, cur);
    return ggml_argmax(ctx, logits);
}

} // namespace

int32_t llama_dfly2_draft_block(
        struct llama_context * ctx_dft,
        llama_seq_id           seq_id,
        llama_token            anchor_token,
        llama_pos              anchor_pos,
        const float          * prev_h4,
        int32_t                n_draft_max,
        llama_token          * out_tokens) {
    if (!ctx_dft || !prev_h4 || !out_tokens || n_draft_max <= 0) {
        return 0;
    }

    const auto * model = dynamic_cast<const llama_model_dfly2 *>(llama_get_model(ctx_dft));
    llama_context * ctx_tgt = llama_get_ctx_other(ctx_dft);
    if (!model || !ctx_tgt) {
        return 0;
    }

    const llama_model * model_tgt = llama_get_model(ctx_tgt);
    auto * mem_hyb = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx_tgt));
    if (!mem_hyb || !model_tgt->tok_embd || !model_tgt->output) {
        return 0;
    }
    const llama_kv_cache * kv = mem_hyb->get_mem_attn();
    if (!kv || kv->get_v_trans()) {
        LLAMA_LOG_ERROR("%s: DFly2 requires Flash Attention (-fa on, v_trans=false) on target QSA KV cache\n", __func__);
        return 0;
    }

    const auto & hp      = model->hparams;
    const int64_t H      = hp.n_embd;
    const int64_t bs     = model->block_size;
    const int64_t hc     = model->hc_count;
    const int64_t in_hc  = model->input_hc_count;
    const int64_t n_head = hp.n_head();
    const int64_t n_hkv  = hp.n_head_kv();
    const int64_t n_hd   = hp.n_embd_head_k();
    const int64_t n_rot  = hp.n_rot(0);
    const float   eps    = hp.f_norm_rms_eps;
    const float   theta  = hp.rope_freq_base_train;
    const float   scale  = 1.0f / std::sqrt((float) n_hd);
    const int32_t n_draft = std::min<int32_t>(n_draft_max, (int32_t) bs - 1);

    std::vector<float> h4_host((size_t) (in_hc * H));
    std::memcpy(h4_host.data(), prev_h4, h4_host.size() * sizeof(float));

    // Gather QSA selected cell indices for Stage B layers [23, 27, 31, 35] + Stage C layer [39]
    const size_t n_layers = model->dfly_layers.size();
    std::vector<std::vector<int32_t>> sel_cells_b(n_layers);
    for (size_t i = 0; i < n_layers; ++i) {
        sel_cells_b[i] = dfly2_get_sel_cells(ctx_tgt, kv, seq_id, (int32_t) model->target_kv_layers[i]);
    }
    std::vector<int32_t> sel_cells_c = dfly2_get_sel_cells(ctx_tgt, kv, seq_id, (int32_t) model->correction_kv_layer);

    const auto k_rots = kv->get_k_rot();
    const auto v_rots = kv->get_v_rot();
    ggml_backend_sched_t sched = ctx_dft->get_sched();

    static const bool no_stage_c = []() {
        const char * env = std::getenv("GGML_DFLY2_NO_STAGE_C");
        return env && std::atoi(env) != 0;
    }();
    static const int64_t stage_c_shortlist = []() -> int64_t {
        const char * env = std::getenv("GGML_DFLY2_SHORTLIST");
        return env ? std::atoi(env) : 512;
    }();
    static const bool profile_dfly2 = []() {
        const char * env = std::getenv("GGML_DFLY2_PROFILE");
        return env && std::atoi(env) != 0;
    }();
    static const float dfly2_p_min = []() -> float {
        const char * env = std::getenv("GGML_DFLY2_P_MIN");
        return (env && env[0]) ? std::strtof(env, nullptr) : 0.0f;
    }();
    static const bool dfly2_p_per_tok = []() {
        const char * env = std::getenv("GGML_DFLY2_P_MODE");
        return env && std::strcmp(env, "per") == 0;
    }();
    static const int32_t dfly2_n_min = []() -> int32_t {
        const char * env = std::getenv("GGML_DFLY2_N_MIN");
        return (env && env[0]) ? std::atoi(env) : 0;
    }();
    static int profile_calls = 0;

    const int64_t t0_us = ggml_time_us();

    // =========================================================================
    // GRAPH 1: Stage A + Stage B (4 HC3 layers) + Final HC Mixer + Stage C Hoisted
    //          + L39 KV gather (hoisted!) + Batched Stage B Top-K shortlist (1x read!)
    // =========================================================================
    const int64_t inter_c = model->hc_inter_size;
    const int32_t corr_il = (int32_t) model->correction_kv_layer;
    const int64_t M_c     = (int64_t) sel_cells_c.size();
    ggml_tensor * w_coarse = (stage_c_shortlist > 0)
            ? llama_get_2stage_coarse_head(model_tgt->output, llama_dflash_2stage_head_type())
            : nullptr;
    const int64_t k_short = w_coarse ? std::min<int64_t>(stage_c_shortlist, model_tgt->output->ne[1]) : 0;

    std::vector<float> h_B_host((size_t) (H * bs));
    std::vector<float> gate_h_host((size_t) (inter_c * bs));
    std::vector<float> up_h_host((size_t) (inter_c * bs));
    std::vector<float> hb_n_host((size_t) (H * bs));
    std::vector<ggml_fp16_t> k_c_host;
    std::vector<ggml_fp16_t> v_c_host;
    std::vector<int32_t> shortlist_host;

    {
        std::vector<uint8_t> gbuf(ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false));
        ggml_init_params ip = { gbuf.size(), gbuf.data(), true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph  * gf   = ggml_new_graph_custom(ctx0, 4096, false);

        ggml_tensor * inp_anchor = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_tensor * inp_h4     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, in_hc * H, 1);
        ggml_tensor * inp_pos    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, bs);
        ggml_set_input(inp_anchor);
        ggml_set_input(inp_h4);
        ggml_set_input(inp_pos);

        std::vector<ggml_tensor *> inp_sel_b(n_layers);
        for (size_t i = 0; i < n_layers; ++i) {
            inp_sel_b[i] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) sel_cells_b[i].size());
            ggml_set_input(inp_sel_b[i]);
        }
        ggml_tensor * inp_sel_c_g1 = nullptr;
        if (!no_stage_c) {
            inp_sel_c_g1 = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, M_c);
            ggml_set_input(inp_sel_c_g1);
        }

        // --- Stage A ---
        ggml_tensor * anchor_emb = ggml_get_rows(ctx0, model_tgt->tok_embd, inp_anchor); // [H, 1]
        ggml_tensor * e_proj     = ggml_mul_mat(ctx0, model->stage_a.fc_embedding,
                dfly2_rms_norm(ctx0, anchor_emb, model->stage_a.pre_fc_norm_embedding, eps)); // [H, 1]

        ggml_tensor * h4_norm = dfly2_grouped_rms_norm(ctx0, inp_h4, model->stage_a.pre_fc_norm_hidden, H, in_hc, eps);
        h4_norm = ggml_reshape_2d(ctx0, h4_norm, H, in_hc); // [H, 4]
        ggml_tensor * h4_proj = ggml_mul_mat(ctx0, model->stage_a.fc_hidden, h4_norm); // [H, 4]

        ggml_tensor * h3_proj = ggml_cont(ctx0, ggml_view_2d(ctx0, h4_proj, H, hc, h4_proj->nb[1], 0)); // [H, 3]
        if (model->stage_a.b3_down && model->stage_a.b3_up) {
            ggml_tensor * b3 = ggml_cont(ctx0, ggml_view_2d(ctx0, h4_proj, H, 1, h4_proj->nb[1], 3 * h4_proj->nb[1]));
            ggml_tensor * b3_d = ggml_mul_mat(ctx0, model->stage_a.b3_up,
                    ggml_silu(ctx0, ggml_mul_mat(ctx0, model->stage_a.b3_down, b3))); // [3*H, 1]
            h3_proj = ggml_add(ctx0, h3_proj, ggml_reshape_2d(ctx0, b3_d, H, hc));
        }

        // Slot 0: anchor_emb_rep + slot0_gate * (e_proj_rep + h3_proj)
        ggml_tensor * a_rep = ggml_repeat_4d(ctx0, anchor_emb, H, hc, 1, 1);
        ggml_tensor * e_rep = ggml_repeat_4d(ctx0, e_proj,     H, hc, 1, 1);
        ggml_tensor * s0 = ggml_add(ctx0, a_rep, ggml_mul(ctx0, model->stage_a.slot0_gate, ggml_add(ctx0, e_rep, h3_proj)));
        s0 = ggml_reshape_2d(ctx0, s0, hc * H, 1);

        // Slots 1..bs-1: mask_emb + slot_gate * h3_proj_rep
        ggml_tensor * h3_rep = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, h3_proj, H, hc, 1), H, hc, bs - 1, 1);
        ggml_tensor * s_rest = ggml_add(ctx0, model->stage_a.mask_emb, ggml_mul(ctx0, model->stage_a.slot_gate, h3_rep));
        s_rest = ggml_reshape_2d(ctx0, s_rest, hc * H, bs - 1);

        ggml_tensor * hyper_h = ggml_concat(ctx0, s0, s_rest, 1); // [3*H, bs]

        // --- Stage B (4 HC3 layers) ---
        for (size_t i = 0; i < n_layers; ++i) {
            const auto & L = model->dfly_layers[i];
            const int32_t tgt_il = (int32_t) model->target_kv_layers[i];

            auto [mixed_a, inj_a] = dfly2_hc_mix(ctx0, hyper_h, L.attn_hc, H, hc, eps);

            ggml_tensor * q_full = ggml_mul_mat(ctx0, L.q_proj, mixed_a); // [2*n_head*n_hd, bs]
            ggml_tensor * q = ggml_view_3d(ctx0, q_full, n_hd, n_head, bs,
                    ggml_element_size(q_full) * n_hd * 2,
                    ggml_element_size(q_full) * n_hd * 2 * n_head, 0);
            q = dfly2_rms_norm(ctx0, ggml_cont(ctx0, q), L.q_norm, eps);
            q = ggml_rope_ext(ctx0, q, inp_pos, nullptr, (int) n_rot, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * gate = ggml_view_3d(ctx0, q_full, n_hd, n_head, bs,
                    ggml_element_size(q_full) * n_hd * 2,
                    ggml_element_size(q_full) * n_hd * 2 * n_head,
                    ggml_element_size(q_full) * n_hd);
            gate = ggml_cont_2d(ctx0, gate, n_head * n_hd, bs);

            ggml_tensor * k_d = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, L.k_proj, mixed_a), n_hd, n_hkv, bs);
            k_d = dfly2_rms_norm(ctx0, k_d, L.k_norm, eps);
            k_d = ggml_rope_ext(ctx0, k_d, inp_pos, nullptr, (int) n_rot, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * v_d = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, L.v_proj, mixed_a), n_hd, n_hkv, bs);

            auto [k_ctx, v_ctx] = dfly2_gather_target_kv(ctx0, kv, tgt_il, inp_sel_b[i], n_hd, n_hkv, k_rots, v_rots);
            ggml_tensor * k_all = ggml_cast(ctx0, ggml_concat(ctx0, k_ctx, k_d, 2), GGML_TYPE_F16); // [n_hd, n_hkv, M+bs]
            ggml_tensor * v_all = ggml_cast(ctx0, ggml_concat(ctx0, v_ctx, v_d, 2), GGML_TYPE_F16);

            // Permute to FlashAttention layout: [n_hd, seq, heads]
            ggml_tensor * qp = ggml_permute(ctx0, q,     0, 2, 1, 3);
            ggml_tensor * kp = ggml_permute(ctx0, k_all, 0, 2, 1, 3);
            ggml_tensor * vp = ggml_permute(ctx0, v_all, 0, 2, 1, 3);

            ggml_tensor * attn = ggml_flash_attn_ext(ctx0, qp, kp, vp, nullptr, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            attn = ggml_reshape_2d(ctx0, attn, n_head * n_hd, bs);

            ggml_tensor * attn_out = ggml_mul_mat(ctx0, L.o_proj, ggml_mul(ctx0, attn, ggml_sigmoid(ctx0, gate)));
            hyper_h = dfly2_hc_combine(ctx0, hyper_h, attn_out, inj_a, H, hc);

            // MLP
            auto [mixed_m, inj_m] = dfly2_hc_mix(ctx0, hyper_h, L.mlp_hc, H, hc, eps);
            ggml_tensor * mlp_out = ggml_mul_mat(ctx0, L.down_proj,
                    ggml_mul(ctx0, ggml_silu(ctx0, ggml_mul_mat(ctx0, L.gate_proj, mixed_m)),
                                   ggml_mul_mat(ctx0, L.up_proj,   mixed_m)));
            hyper_h = dfly2_hc_combine(ctx0, hyper_h, mlp_out, inj_m, H, hc);
        }

        // --- Final HC3 Mixer ---
        auto [h_B, _unused] = dfly2_hc_mix(ctx0, hyper_h, model->final_hc_mixer, H, hc, eps); // [H, bs]

        ggml_tensor * out_stageb_ids = nullptr;
        ggml_tensor * out_gate_h     = nullptr;
        ggml_tensor * out_up_h       = nullptr;
        ggml_tensor * out_hb_n       = nullptr;
        ggml_tensor * out_kc_f16     = nullptr;
        ggml_tensor * out_vc_f16     = nullptr;
        ggml_tensor * out_shortlist  = nullptr;

        if (no_stage_c) {
            ggml_tensor * z_B = dfly2_rms_norm(ctx0, h_B, model->final_out_norm, eps);
            ggml_tensor * z_draft = ggml_cont(ctx0, ggml_view_2d(ctx0, z_B, H, n_draft, z_B->nb[1], z_B->nb[1]));
            if (w_coarse && k_short > 0) {
                ggml_tensor * coarse  = ggml_mul_mat(ctx0, w_coarse, z_draft);             // [n_vocab, n_draft]
                ggml_tensor * top_ids = ggml_top_k(ctx0, coarse, (int) k_short);           // [k_short, n_draft] I32
                ggml_tensor * w_sub   = ggml_get_rows(ctx0, model_tgt->output, ggml_reshape_1d(ctx0, top_ids, k_short * n_draft));
                w_sub = ggml_reshape_3d(ctx0, w_sub, H, k_short, n_draft);
                ggml_tensor * fine    = ggml_mul_mat(ctx0, w_sub, ggml_reshape_3d(ctx0, z_draft, H, 1, n_draft));
                fine = ggml_reshape_2d(ctx0, fine, k_short, n_draft);
                out_shortlist  = top_ids;
                out_stageb_ids = ggml_argmax(ctx0, fine); // [n_draft] index in 0..k_short-1
                ggml_set_output(out_shortlist);
                ggml_build_forward_expand(gf, out_shortlist);
            } else {
                out_stageb_ids = dfly2_lm_head_argmax(ctx0, model_tgt->output, z_draft);
            }
            ggml_set_output(out_stageb_ids);
            ggml_build_forward_expand(gf, out_stageb_ids);
        } else {
            // Stage C hoisted projections (executed ONCE for all 8 slots!)
            ggml_tensor * hh_n = dfly2_grouped_rms_norm(ctx0, hyper_h, model->stage_c.hidden_hc_norm, H, hc, eps);
            out_gate_h = ggml_mul_mat(ctx0, model->stage_c.gate_proj_h, hh_n); // [inter_c, bs]
            out_up_h   = ggml_mul_mat(ctx0, model->stage_c.up_proj_h,   hh_n); // [inter_c, bs]
            out_hb_n   = dfly2_rms_norm(ctx0, h_B, model->stage_c.hidden_base_norm, eps); // [H, bs]

            // Hoist L39 QSA KV gather + Hadamard un-rotation ONCE instead of 7x in Stage C!
            auto [k_c, v_c] = dfly2_gather_target_kv(ctx0, kv, corr_il, inp_sel_c_g1, n_hd, n_hkv, k_rots, v_rots);
            out_kc_f16 = ggml_cont(ctx0, ggml_cast(ctx0, k_c, GGML_TYPE_F16)); // [n_hd, n_hkv, M_c]
            out_vc_f16 = ggml_cont(ctx0, ggml_cast(ctx0, v_c, GGML_TYPE_F16));

            // Batched Stage B coarse shortlist (1x w_coarse read for all 7 slots instead of 7x!)
            if (w_coarse && k_short > 0) {
                ggml_tensor * z_B = dfly2_rms_norm(ctx0, h_B, model->final_out_norm, eps);
                ggml_tensor * z_draft = ggml_cont(ctx0, ggml_view_2d(ctx0, z_B, H, n_draft, z_B->nb[1], z_B->nb[1]));
                ggml_tensor * coarse  = ggml_mul_mat(ctx0, w_coarse, z_draft); // [n_vocab, n_draft]
                out_shortlist = ggml_top_k(ctx0, coarse, (int) k_short);       // [k_short, n_draft] I32
                ggml_set_output(out_shortlist);
                ggml_build_forward_expand(gf, out_shortlist);
            }

            ggml_set_output(h_B);
            ggml_set_output(out_gate_h);
            ggml_set_output(out_up_h);
            ggml_set_output(out_hb_n);
            ggml_set_output(out_kc_f16);
            ggml_set_output(out_vc_f16);
            ggml_build_forward_expand(gf, h_B);
            ggml_build_forward_expand(gf, out_gate_h);
            ggml_build_forward_expand(gf, out_up_h);
            ggml_build_forward_expand(gf, out_hb_n);
            ggml_build_forward_expand(gf, out_kc_f16);
            ggml_build_forward_expand(gf, out_vc_f16);
        }

        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            ggml_free(ctx0);
            return 0;
        }

        // Set inputs
        ggml_backend_tensor_set(inp_anchor, &anchor_token, 0, sizeof(int32_t));
        ggml_backend_tensor_set(inp_h4, h4_host.data(), 0, h4_host.size() * sizeof(float));
        std::vector<int32_t> pos_vec((size_t) bs);
        for (int64_t s = 0; s < bs; ++s) {
            pos_vec[s] = (int32_t) (anchor_pos + s);
        }
        ggml_backend_tensor_set(inp_pos, pos_vec.data(), 0, pos_vec.size() * sizeof(int32_t));
        for (size_t i = 0; i < n_layers; ++i) {
            ggml_backend_tensor_set(inp_sel_b[i], sel_cells_b[i].data(), 0, sel_cells_b[i].size() * sizeof(int32_t));
        }
        if (inp_sel_c_g1) {
            ggml_backend_tensor_set(inp_sel_c_g1, sel_cells_c.data(), 0, sel_cells_c.size() * sizeof(int32_t));
        }

        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx0);
            return 0;
        }

        if (no_stage_c) {
            if (out_shortlist) {
                std::vector<int32_t> sl((size_t) (k_short * n_draft));
                std::vector<int32_t> idx((size_t) n_draft);
                ggml_backend_tensor_get(out_shortlist,  sl.data(),  0, sl.size() * sizeof(int32_t));
                ggml_backend_tensor_get(out_stageb_ids, idx.data(), 0, idx.size() * sizeof(int32_t));
                for (int32_t s = 0; s < n_draft; ++s) {
                    out_tokens[s] = sl[(size_t) (s * k_short + idx[s])];
                }
            } else {
                ggml_backend_tensor_get(out_stageb_ids, out_tokens, 0, (size_t) n_draft * sizeof(int32_t));
            }
            if (profile_dfly2 && profile_calls < 5) {
                ++profile_calls;
                LLAMA_LOG_INFO("dfly2 profile (no_stage_c): M_b=%zu M_c=%zu g1=%.2f ms\n",
                        sel_cells_b[0].size(), sel_cells_c.size(), (ggml_time_us() - t0_us) / 1000.0);
            }
            ggml_free(ctx0);
            return n_draft;
        }

        ggml_backend_tensor_get(h_B,        h_B_host.data(),    0, h_B_host.size() * sizeof(float));
        ggml_backend_tensor_get(out_gate_h, gate_h_host.data(), 0, gate_h_host.size() * sizeof(float));
        ggml_backend_tensor_get(out_up_h,   up_h_host.data(),   0, up_h_host.size() * sizeof(float));
        ggml_backend_tensor_get(out_hb_n,   hb_n_host.data(),   0, hb_n_host.size() * sizeof(float));
        k_c_host.resize((size_t) (n_hd * n_hkv * M_c));
        v_c_host.resize((size_t) (n_hd * n_hkv * M_c));
        ggml_backend_tensor_get(out_kc_f16, k_c_host.data(), 0, k_c_host.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_get(out_vc_f16, v_c_host.data(), 0, v_c_host.size() * sizeof(ggml_fp16_t));
        if (out_shortlist) {
            shortlist_host.resize((size_t) (k_short * n_draft));
            ggml_backend_tensor_get(out_shortlist, shortlist_host.data(), 0, shortlist_host.size() * sizeof(int32_t));
        }
        ggml_free(ctx0);
    }

    const int64_t t1_us = ggml_time_us();

    // =========================================================================
    // GRAPH 2: Stage C Sequential AttentiveCorrection (slot = 0 prime, 1..n_draft)
    // =========================================================================
    // Tiny causal intra-block KV cache [n_hd * n_hkv, bs] in host memory (only 16 KB!)
    std::vector<float> blk_k_host((size_t) (n_hd * n_hkv * bs), 0.0f);
    std::vector<float> blk_v_host((size_t) (n_hd * n_hkv * bs), 0.0f);

    // Pre-read block_sink [n_head], block_rel_bias [16, n_head], block_gate_bias [16, n_head] once
    std::vector<float> sink_host((size_t) n_head, 0.0f);
    std::vector<float> rel_bias_host((size_t) (16 * n_head), 0.0f);
    std::vector<float> gate_bias_host((size_t) (16 * n_head), 0.0f);
    if (model->block_gated) {
        ggml_backend_tensor_get(model->stage_c.attn_block_sink,      sink_host.data(),      0, sink_host.size() * sizeof(float));
        ggml_backend_tensor_get(model->stage_c.attn_block_rel_bias,  rel_bias_host.data(),  0, rel_bias_host.size() * sizeof(float));
        ggml_backend_tensor_get(model->stage_c.attn_block_gate_bias, gate_bias_host.data(), 0, gate_bias_host.size() * sizeof(float));
    }

    llama_token prev_tok = anchor_token;
    float cum_p = 1.0f;
    int32_t n_emitted = 0;
    std::vector<float> fine_host;
    for (int32_t slot = 0; slot <= n_draft; ++slot) {
        std::vector<uint8_t> gbuf(ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(512, false));
        ggml_init_params ip = { gbuf.size(), gbuf.data(), true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph  * gf   = ggml_new_graph_custom(ctx0, 512, false);

        ggml_tensor * inp_tok    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_tensor * inp_pos    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_tensor * inp_h_k    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 1);
        ggml_tensor * inp_hb_n   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 1);
        ggml_tensor * inp_gate_h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, inter_c, 1);
        ggml_tensor * inp_up_h   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, inter_c, 1);
        ggml_tensor * inp_kc_f16 = (slot > 0) ? ggml_new_tensor_3d(ctx0, GGML_TYPE_F16, n_hd, n_hkv, M_c) : nullptr;
        ggml_tensor * inp_vc_f16 = (slot > 0) ? ggml_new_tensor_3d(ctx0, GGML_TYPE_F16, n_hd, n_hkv, M_c) : nullptr;
        ggml_tensor * inp_cands  = (slot > 0 && !shortlist_host.empty())
                ? ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, k_short) : nullptr;
        ggml_set_input(inp_tok);
        ggml_set_input(inp_pos);
        ggml_set_input(inp_h_k);
        ggml_set_input(inp_hb_n);
        ggml_set_input(inp_gate_h);
        ggml_set_input(inp_up_h);
        if (inp_kc_f16) { ggml_set_input(inp_kc_f16); }
        if (inp_vc_f16) { ggml_set_input(inp_vc_f16); }
        if (inp_cands)  { ggml_set_input(inp_cands);  }

        ggml_tensor * e_prev = ggml_get_rows(ctx0, model_tgt->tok_embd, inp_tok); // [H, 1]
        ggml_tensor * e_n    = dfly2_rms_norm(ctx0, e_prev, model->stage_c.embed_norm, eps); // [H, 1]
        ggml_tensor * cat_in = ggml_concat(ctx0, inp_hb_n, e_n, 0); // [2*H, 1]

        // Block-gated intra-block K/V for this slot (computed for slot=0 too to prime cache!)
        ggml_tensor * kb_new = nullptr;
        ggml_tensor * vb_new = nullptr;
        ggml_tensor * q_c    = nullptr;
        ggml_tensor * blk_g  = nullptr;

        if (model->block_gated) {
            kb_new = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, model->stage_c.attn_k_blk_proj, cat_in), n_hd, n_hkv, 1);
            kb_new = dfly2_rms_norm(ctx0, kb_new, model->stage_c.attn_k_blk_norm, eps);
            kb_new = ggml_rope_ext(ctx0, kb_new, inp_pos, nullptr, (int) n_rot, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            vb_new = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, model->stage_c.attn_v_blk_proj, cat_in), n_hd, n_hkv, 1);
            ggml_set_output(kb_new);
            ggml_set_output(vb_new);
            ggml_build_forward_expand(gf, kb_new);
            ggml_build_forward_expand(gf, vb_new);
        }

        if (slot == 0) {
            // Only prime slot-0 intra-block K/V
            if (!model->block_gated) {
                ggml_free(ctx0);
                continue;
            }
            ggml_backend_sched_reset(sched);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                ggml_free(ctx0);
                return 0;
            }
            int32_t pos0 = (int32_t) anchor_pos;
            ggml_backend_tensor_set(inp_tok,  &prev_tok, 0, sizeof(int32_t));
            ggml_backend_tensor_set(inp_pos,  &pos0,     0, sizeof(int32_t));
            ggml_backend_tensor_set(inp_hb_n, hb_n_host.data(), 0, (size_t) H * sizeof(float));
            if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
                ggml_free(ctx0);
                return 0;
            }
            ggml_backend_tensor_get(kb_new, blk_k_host.data(), 0, (size_t) (n_hd * n_hkv) * sizeof(float));
            ggml_backend_tensor_get(vb_new, blk_v_host.data(), 0, (size_t) (n_hd * n_hkv) * sizeof(float));
            ggml_free(ctx0);
            continue;
        }

        // FFN delta: down_proj(silu(gate_h + gate_proj_e(e_n)) * (up_h + up_proj_e(e_n)))
        ggml_tensor * g_act = ggml_silu(ctx0, ggml_add(ctx0, inp_gate_h, ggml_mul_mat(ctx0, model->stage_c.gate_proj_e, e_n)));
        ggml_tensor * u_act = ggml_add(ctx0, inp_up_h, ggml_mul_mat(ctx0, model->stage_c.up_proj_e, e_n));
        ggml_tensor * delta = ggml_mul_mat(ctx0, model->stage_c.down_proj, ggml_mul(ctx0, g_act, u_act)); // [H, 1]

        // L39 QSA cross-attention (using hoisted F16 K/V from Graph 1!)
        q_c = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, model->stage_c.attn_q_in, cat_in), n_hd, n_head, 1);
        q_c = dfly2_rms_norm(ctx0, q_c, model->stage_c.attn_q_norm, eps);
        q_c = ggml_rope_ext(ctx0, q_c, inp_pos, nullptr, (int) n_rot, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        ggml_tensor * qp = ggml_permute(ctx0, q_c,        0, 2, 1, 3);
        ggml_tensor * kp = ggml_permute(ctx0, inp_kc_f16, 0, 2, 1, 3);
        ggml_tensor * vp = ggml_permute(ctx0, inp_vc_f16, 0, 2, 1, 3);
        ggml_tensor * ctx_out = ggml_flash_attn_ext(ctx0, qp, kp, vp, nullptr, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(ctx_out, GGML_PREC_F32);
        ctx_out = ggml_reshape_2d(ctx0, ctx_out, n_hd, n_head); // [n_hd, n_head]

        // Causal intra-block gated attention over slots [0..slot] (tiny <= 8 tokens, done directly in graph!)
        ggml_tensor * inp_prev_bk = nullptr;
        ggml_tensor * inp_prev_bv = nullptr;
        ggml_tensor * inp_rel_b   = nullptr;
        ggml_tensor * inp_gb      = nullptr;
        ggml_tensor * inp_sink    = nullptr;
        ggml_tensor * attn_comb   = ctx_out;

        if (model->block_gated) {
            inp_prev_bk = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_hd, n_hkv, slot);
            inp_prev_bv = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_hd, n_hkv, slot);
            inp_rel_b   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, slot + 1, n_head);
            inp_gb      = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head);
            inp_sink    = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head);
            ggml_set_input(inp_prev_bk);
            ggml_set_input(inp_prev_bv);
            ggml_set_input(inp_rel_b);
            ggml_set_input(inp_gb);
            ggml_set_input(inp_sink);

            ggml_tensor * bk_all = ggml_concat(ctx0, inp_prev_bk, kb_new, 2); // [n_hd, n_hkv, slot+1]
            ggml_tensor * bv_all = ggml_concat(ctx0, inp_prev_bv, vb_new, 2); // [n_hd, n_hkv, slot+1]

            // Repeat KV heads to match n_head (GQA 16/2 = 8x)
            const int64_t gqa = n_head / n_hkv;
            ggml_tensor * bk_r = ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, bk_all, n_hd, 1, n_hkv, slot + 1), n_hd, gqa, n_hkv, slot + 1), n_hd, n_head, slot + 1, 1);
            ggml_tensor * bv_r = ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, bv_all, n_hd, 1, n_hkv, slot + 1), n_hd, gqa, n_hkv, slot + 1), n_hd, n_head, slot + 1, 1);

            // Permute for matmul: K [n_hd, slot+1, n_head], Q [n_hd, 1, n_head] -> logits [slot+1, 1, n_head]
            ggml_tensor * bk_p = ggml_cont(ctx0, ggml_permute(ctx0, bk_r, 0, 2, 1, 3));
            ggml_tensor * q_p  = ggml_reshape_3d(ctx0, q_c, n_hd, 1, n_head);
            ggml_tensor * kq   = ggml_scale(ctx0, ggml_mul_mat(ctx0, bk_p, q_p), scale); // [slot+1, 1, n_head]
            kq = ggml_add(ctx0, ggml_reshape_2d(ctx0, kq, slot + 1, n_head), inp_rel_b); // [slot+1, n_head]

            // Softmax with learned sink: append sink logit -> soft_max -> drop sink column!
            ggml_tensor * sink_col = ggml_reshape_2d(ctx0, inp_sink, 1, n_head);
            ggml_tensor * kq_ext   = ggml_concat(ctx0, kq, sink_col, 0);                 // [slot+2, n_head]
            ggml_tensor * probs_ex = ggml_soft_max(ctx0, kq_ext);                        // [slot+2, n_head]
            ggml_tensor * probs    = ggml_cont(ctx0, ggml_view_2d(ctx0, probs_ex, slot + 1, n_head, probs_ex->nb[1], 0)); // [slot+1, n_head]

            // Weighted sum of V: bv_t [slot+1, n_hd, n_head] @ probs [slot+1, 1, n_head] -> [n_hd, 1, n_head]
            ggml_tensor * bv_p  = ggml_cont(ctx0, ggml_permute(ctx0, bv_r, 1, 2, 0, 3)); // [slot+1, n_hd, n_head]? wait: bv_r is [n_hd(0), n_head(1), slot+1(2)]
            // permute(2, 0, 1, 3): new dim0 = old dim2 (slot+1), new dim1 = old dim0 (n_hd), new dim2 = old dim1 (n_head)!
            bv_p = ggml_cont(ctx0, ggml_permute(ctx0, bv_r, 1, 2, 0, 3));
            // Wait: ggml_permute(a, axis0, axis1, axis2, axis3) maps old axis i -> new axis axis_i!
            // Old: 0=n_hd, 1=n_head, 2=slot+1. We want new0=slot+1, new1=n_hd, new2=n_head => old0->1, old1->2, old2->0 => (1, 2, 0, 3)! Exact!
            ggml_tensor * read_v = ggml_mul_mat(ctx0, bv_p, ggml_reshape_3d(ctx0, probs, slot + 1, 1, n_head)); // [n_hd, 1, n_head]
            read_v = ggml_reshape_2d(ctx0, read_v, n_hd, n_head);

            blk_g = ggml_tanh(ctx0, ggml_add(ctx0, ggml_reshape_1d(ctx0, ggml_mul_mat(ctx0, model->stage_c.attn_block_gate, cat_in), n_head), inp_gb));
            ggml_tensor * gated_v = ggml_mul(ctx0, read_v, ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, blk_g, 1, n_head), n_hd, n_head, 1, 1));
            attn_comb = ggml_add(ctx0, ctx_out, gated_v);
        }

        ggml_tensor * attn_delta = ggml_mul_mat(ctx0, model->stage_c.attn_o_proj, ggml_reshape_2d(ctx0, attn_comb, n_head * n_hd, 1));
        ggml_tensor * z_k = dfly2_rms_norm(ctx0, ggml_add(ctx0, inp_h_k, ggml_add(ctx0, delta, attn_delta)), model->final_out_norm, eps);
        ggml_tensor * out_tok = nullptr;
        ggml_tensor * out_fine = nullptr;
        if (inp_cands && dfly2_p_min > 0.0f) {
            ggml_tensor * w_sub = ggml_get_rows(ctx0, model_tgt->output, inp_cands); // [H, k_short]
            out_fine = ggml_mul_mat(ctx0, w_sub, z_k);                               // [k_short, 1]
            ggml_set_output(out_fine);
            ggml_build_forward_expand(gf, out_fine);
        } else if (inp_cands) {
            ggml_tensor * w_sub  = ggml_get_rows(ctx0, model_tgt->output, inp_cands); // [H, k_short]
            ggml_tensor * fine   = ggml_mul_mat(ctx0, w_sub, z_k);                    // [k_short, 1]
            ggml_tensor * best_k = ggml_argmax(ctx0, fine);                           // [1] I32
            out_tok = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, inp_cands, 1, k_short), best_k), 1);
            ggml_set_output(out_tok);
            ggml_build_forward_expand(gf, out_tok);
        } else {
            out_tok = dfly2_lm_head_argmax(ctx0, model_tgt->output, z_k);
            ggml_set_output(out_tok);
            ggml_build_forward_expand(gf, out_tok);
        }

        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            ggml_free(ctx0);
            return slot - 1;
        }

        int32_t pos_k = (int32_t) (anchor_pos + slot);
        ggml_backend_tensor_set(inp_tok,    &prev_tok, 0, sizeof(int32_t));
        ggml_backend_tensor_set(inp_pos,    &pos_k,    0, sizeof(int32_t));
        ggml_backend_tensor_set(inp_h_k,    h_B_host.data()    + (size_t) slot * H,       0, (size_t) H * sizeof(float));
        ggml_backend_tensor_set(inp_hb_n,   hb_n_host.data()   + (size_t) slot * H,       0, (size_t) H * sizeof(float));
        ggml_backend_tensor_set(inp_gate_h, gate_h_host.data() + (size_t) slot * inter_c, 0, (size_t) inter_c * sizeof(float));
        ggml_backend_tensor_set(inp_up_h,   up_h_host.data()   + (size_t) slot * inter_c, 0, (size_t) inter_c * sizeof(float));
        ggml_backend_tensor_set(inp_kc_f16, k_c_host.data(), 0, k_c_host.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(inp_vc_f16, v_c_host.data(), 0, v_c_host.size() * sizeof(ggml_fp16_t));
        if (inp_cands) {
            ggml_backend_tensor_set(inp_cands, shortlist_host.data() + (size_t) (slot - 1) * k_short, 0, (size_t) k_short * sizeof(int32_t));
        }

        if (model->block_gated) {
            ggml_backend_tensor_set(inp_prev_bk, blk_k_host.data(), 0, (size_t) (slot * n_hd * n_hkv) * sizeof(float));
            ggml_backend_tensor_set(inp_prev_bv, blk_v_host.data(), 0, (size_t) (slot * n_hd * n_hkv) * sizeof(float));
            // rel_bias_host has shape [16, n_head] (dim0=16, dim1=n_head). For slot, back = slot - j for j=0..slot.
            std::vector<float> rb_slot((size_t) ((slot + 1) * n_head));
            std::vector<float> gb_slot((size_t) n_head);
            for (int64_t h = 0; h < n_head; ++h) {
                for (int32_t j = 0; j <= slot; ++j) {
                    rb_slot[(size_t) (h * (slot + 1) + j)] = rel_bias_host[(size_t) (h * 16 + (slot - j))];
                }
                gb_slot[(size_t) h] = gate_bias_host[(size_t) (h * 16 + slot)];
            }
            ggml_backend_tensor_set(inp_rel_b, rb_slot.data(), 0, rb_slot.size() * sizeof(float));
            ggml_backend_tensor_set(inp_gb,    gb_slot.data(), 0, gb_slot.size() * sizeof(float));
            ggml_backend_tensor_set(inp_sink,  sink_host.data(), 0, sink_host.size() * sizeof(float));
        }

        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx0);
            return slot - 1;
        }

        if (model->block_gated) {
            ggml_backend_tensor_get(kb_new, blk_k_host.data() + (size_t) (slot * n_hd * n_hkv), 0, (size_t) (n_hd * n_hkv) * sizeof(float));
            ggml_backend_tensor_get(vb_new, blk_v_host.data() + (size_t) (slot * n_hd * n_hkv), 0, (size_t) (n_hd * n_hkv) * sizeof(float));
        }

        int32_t tok_id = 0;
        bool stop_early = false;
        if (out_fine) {
            fine_host.resize((size_t) k_short);
            ggml_backend_tensor_get(out_fine, fine_host.data(), 0, (size_t) k_short * sizeof(float));
            int64_t best_i = 0;
            float max_l = fine_host[0];
            for (int64_t j = 1; j < k_short; ++j) {
                if (fine_host[j] > max_l) {
                    max_l = fine_host[j];
                    best_i = j;
                }
            }
            double sum_e = 0.0;
            for (int64_t j = 0; j < k_short; ++j) {
                sum_e += std::exp((double) (fine_host[j] - max_l));
            }
            const float p_slot = (float) (1.0 / sum_e);
            cum_p *= p_slot;
            const float p_chk = dfly2_p_per_tok ? p_slot : cum_p;
            tok_id = shortlist_host[(size_t) (slot - 1) * (size_t) k_short + (size_t) best_i];
            if (p_chk < dfly2_p_min && n_emitted >= dfly2_n_min) {
                stop_early = true;
            }
        } else {
            ggml_backend_tensor_get(out_tok, &tok_id, 0, sizeof(int32_t));
        }
        ggml_free(ctx0);
        if (stop_early) {
            break;
        }
        out_tokens[slot - 1] = tok_id;
        n_emitted = slot;
        prev_tok = tok_id;
    }

    if (profile_dfly2 && profile_calls < 5) {
        ++profile_calls;
        const int64_t t2_us = ggml_time_us();
        LLAMA_LOG_INFO("dfly2 profile: M_b=%zu M_c=%zu k_short=%lld n_emitted=%d/%d g1=%.2f ms g2=%.2f ms tot=%.2f ms\n",
                sel_cells_b[0].size(), sel_cells_c.size(), (long long) k_short, n_emitted, n_draft,
                (t1_us - t0_us) / 1000.0, (t2_us - t1_us) / 1000.0, (t2_us - t0_us) / 1000.0);
    }

    return n_emitted;
}
