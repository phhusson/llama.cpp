// v2: 16-core XDNA1 (AIE2) INT8 GEMM with 512 KiB MemTile A-cache + 1-to-4 B multicast!
//   C[M, N] = A[M, K] * B[K, N]
//
// Tile geometry per core:
//   TM_CORE = 64 (K<=2048), 32 (K==4096), 16 (K==8192) -> 4*TM_CORE*K <= 512 KiB MemTile!
//   TN = 64, TK = 128
//
// Memory layouts (zero transpose inside AIE2 cores):
//   A (int8_t):  strips of M_STRIP = 4 * TM_CORE rows, each strip contiguous in DDR:
//                [n_strips, 4 (cores in col), K/128, (TM_CORE/4) (m4), 16 (k8), 4, 8]
//                -> Wait: EVEN SIMPLER! Pack A as [M/TM_CORE, K/128, (TM_CORE/4), 16, 4, 8]:
//                Each 4 consecutive TM_CORE-row blocks (4 * TM_CORE * K bytes <= 512 KiB) are
//                100% CONTIGUOUS in DDR -> loaded into MemTile in 1-2 linear DMAs!
//   B (int8_t):  [N/64, K/128, 16 (k8), 8 (n8), 8, 8] -> 8192 bytes per (128 x 64) tile
//   C (int32_t): [M/TM_CORE, N/64, (TM_CORE/4), 8 (n8), 4, 8] -> TM_CORE*64*4 bytes per tile
//   params (uint32_t[16]): { M, N, K, flags, ... }

#include <aie_api/aie.hpp>
#include <aiev2intrin.h>

extern "C" void device_fence();

#ifndef CORE_INDEX
#define CORE_INDEX 0
#endif
#ifndef CORE_IN_COLUMN
#define CORE_IN_COLUMN 0
#endif
#define SHIM_CHANNEL (CORE_IN_COLUMN / 2)
#define UPLOAD_LOCK  (CORE_IN_COLUMN % 2 == 0 ? 50 : 2)

static constexpr unsigned MAX_TM = 64;
static constexpr unsigned TN = 64;
static constexpr unsigned TK = 128;
static constexpr unsigned R_M = 4;
static constexpr unsigned S_K = 8;
static constexpr unsigned T_N = 8;
static constexpr unsigned COL_A = TK / S_K; // 16
static constexpr unsigned COL_B = TN / T_N; // 8

static constexpr unsigned MAX_A_TILE_BYTES = MAX_TM * TK;       // 8192 B
static constexpr unsigned B_TILE_BYTES     = TK * TN;           // 8192 B
static constexpr unsigned MAX_C_TILE_ELEMS = MAX_TM * TN;       // 4096 int32

// completion_flag MUST be first global at 0x71000
alignas(32) volatile unsigned completion_flag;
alignas(64) unsigned params[16];
alignas(64) int8_t  buf_a[2][MAX_A_TILE_BYTES];
alignas(64) int8_t  buf_b[2][B_TILE_BYTES];
alignas(64) int32_t buf_c[MAX_C_TILE_ELEMS];

// --- Low-level control & DMA helpers (Shim pkt=0, MemTile pkt=1) ---

[[noreturn]] static void stream_failure() {
    completion_flag = 2;
    device_fence();
    done();
    for (;;) {}
}

static __attribute__((noinline)) unsigned response_word(bool expected_last) {
    for (unsigned attempt = 0; attempt < 2000000; ++attempt) {
        bool ready, last;
        unsigned word = get_ss_nb_uint(ready, last);
        if (!ready) continue;
        if (last != expected_last) stream_failure();
        return word;
    }
    stream_failure();
}

struct Address { unsigned lo, hi; };
static Address add_addr(Address a, unsigned offset) {
    unsigned lo = a.lo + offset;
    return { lo, a.hi + unsigned(lo < a.lo) };
}

static void ctrl_write(unsigned pkt_id, unsigned address, unsigned value) {
    put_ms_packet_header(pkt_id, 0u);
    __builtin_aiev2_put_ms_ctrl_packet_header(0, address, 1, 0, 0);
    put_ms(value, 1);
}

static unsigned ctrl_read(unsigned pkt_id, unsigned address) {
    put_ms_packet_header(pkt_id, 0u);
    __builtin_aiev2_put_ms_ctrl_packet_header(1, address, 1, 1, CORE_IN_COLUMN);
    (void) response_word(false);
    return response_word(true);
}

static Address base_address(unsigned bd) {
    put_ms_packet_header(0u, 0u);
    __builtin_aiev2_put_ms_ctrl_packet_header(1, 0x1d000 + 32 * bd, 4, 1, CORE_IN_COLUMN);
    (void) response_word(false);
    (void) response_word(false);
    unsigned lo = response_word(false);
    unsigned hi = response_word(false) & 0xffff;
    (void) response_word(true);
    return { lo, hi };
}

static void shim_transfer(Address a, unsigned bytes, unsigned bd, unsigned queue, unsigned packet = 0) {
    put_ms_packet_header(0u, 0u);
    __builtin_aiev2_put_ms_ctrl_packet_header(0, 0x1d000 + 32 * bd, 4, 0, 0);
    put_ms(bytes / 4);
    put_ms(a.lo);
    put_ms(a.hi | packet);
    put_ms(0u, 1);
    ctrl_write(0u, queue, bd);
}

// Core S2MM ch0 (BD 0, lock 0 -> 48): receives multicast B (and params)
static __attribute__((noinline)) void arm_b(void * local, unsigned bytes) {
    unsigned offset = (unsigned) local - 0x70000;
    write_tm((offset / 4 << 14) | (bytes / 4), 0x1d000);
    write_tm(0u, 0x1de04);
}
static inline void wait_b() {
    acquire_greater_equal(48, 1);
    device_fence();
}

// Core S2MM ch1 (BD 2, lock 3 -> 51): receives MemTile A tiles
static __attribute__((noinline)) void arm_a(void * local, unsigned bytes) {
    unsigned offset = (unsigned) local - 0x70000;
    write_tm((offset / 4 << 14) | (bytes / 4), 0x1d040);
    write_tm(2u, 0x1de0c);
}
static inline void wait_a() {
    acquire_greater_equal(51, 1);
    device_fence();
}

// Core MM2S ch0 (BD 1, lock 1 -> 49): uploads C tile to DDR
static __attribute__((noinline)) void upload_c(Address a, const void * local, unsigned bytes) {
    acquire_greater_equal(UPLOAD_LOCK, 1);
    device_fence();
    unsigned offset = (unsigned) local - 0x70000;
    write_tm((offset / 4 << 14) | (bytes / 4), 0x1d020);
    shim_transfer(a, bytes, 5 + 2 * CORE_IN_COLUMN, 0x1d204 + 8 * SHIM_CHANNEL);
    write_tm(1u, 0x1de14);
    acquire_greater_equal(49, 1);
    device_fence();
    for (unsigned poll = 0; poll < 65536; ++poll) {
        if (!(ctrl_read(0u, 0x1d220 + 4 * SHIM_CHANNEL) & 0x00780003u)) {
            release(UPLOAD_LOCK, 1);
            return;
        }
    }
    stream_failure();
}

// Leader-only: load up to 512 KiB of A from DDR into MemTile SRAM (addr 0x80000) in <= 256 KiB chunks
static __attribute__((noinline)) void leader_load_memtile_a(Address addr_a, unsigned total_bytes) {
    // Wait until all 4 MemTile MM2S channels are idle so we don't overwrite in-flight A tiles
    for (unsigned j = 0; j < 4; ++j) {
        for (unsigned poll = 0; poll < 2000000; ++poll) {
            if (!(ctrl_read(1u, 0xA0680u + 4u * j) & 0x00780003u)) break;
        }
    }
    unsigned off = 0;
    while (off < total_bytes) {
        unsigned chunk = total_bytes - off;
        if (chunk > 262144u) chunk = 262144u; // <= 256 KiB fits 17-bit MemTile word length
        // Program MemTile S2MM ch0 BD 0 (pkt_en=0, len=chunk/4, own-SRAM addr=(0x80000+off)/4)
        ctrl_write(1u, 0xA0000, chunk / 4);
        ctrl_write(1u, 0xA0004, (0x80000u + off) / 4);
        ctrl_write(1u, 0xA0604, 0u); // S2MM_0_START_QUEUE = BD 0
        // Kick Shim MM2S ch1 (BD 12, queue 0x1d21c) -> MemTile S2MM ch0
        shim_transfer(add_addr(addr_a, off), chunk, 12u, 0x1d21c, 0u);
        // Wait for MemTile S2MM ch0 idle
        for (unsigned poll = 0; poll < 2000000; ++poll) {
            if (!(ctrl_read(1u, 0xA0660) & 0x00780003u)) break;
        }
        off += chunk;
    }
}

static inline unsigned mt_mm2s_bd(unsigned j, unsigned bank) {
    return ((j & 1u) ? 24u : 2u) + (j & ~1u) + bank;
}

// Leader-only: initialize constant BDWord[0] (pkt_en=0, len=a_tile_bytes/4) for all 4 parallel MemTile MM2S channels
static __attribute__((noinline)) void leader_init_memtile_mm2s_bds(unsigned a_tile_bytes) {
    const unsigned words = a_tile_bytes / 4u;
    for (unsigned j = 0; j < 4; ++j) {
        for (unsigned bank = 0; bank < 2; ++bank) {
            ctrl_write(1u, 0xA0000u + 32u * mt_mm2s_bd(j, bank), words);
        }
    }
}

// Leader-only: kick Shim MM2S ch0 (B multicast) AND all 4 parallel MemTile MM2S channels (A -> cores 0..3)
static __attribute__((noinline)) void leader_kick_step(
        Address addr_b_tile,
        unsigned bank,
        unsigned tk,
        unsigned core_strip_bytes,
        unsigned a_tile_bytes) {
    // 1. Kick Shim MM2S ch0 (BD 10 + bank, queue 0x1d214) -> 1-to-4 multicast B tile
    shim_transfer(addr_b_tile, B_TILE_BYTES, 10u + bank, 0x1d214, 0u);

    // 2. Kick all 4 MemTile MM2S channels in parallel -> cores 0..3 DMA1 (circuit-switched, 4x bandwidth!)
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned bd = mt_mm2s_bd(j, bank);
        const unsigned mt_byte_off = 0x80000u + j * core_strip_bytes + tk * a_tile_bytes;
        ctrl_write(1u, 0xA0004u + 32u * bd, mt_byte_off / 4u);
        ctrl_write(1u, 0xA0634u + 8u * j, bd);
    }
}

// --- AIE2 INT8 4x8x8 Microkernel ---

using MMUL = aie::mmul<R_M, S_K, T_N, int8_t, int8_t, acc32>;

static __attribute__((noinline)) void gemm_i8_i32(
        const int8_t * __restrict pA,
        const int8_t * __restrict pB,
        int32_t      * __restrict pC,
        unsigned row_a,
        bool first_k) {
    for (unsigned z = 0; z < row_a; z += 4) {
        int32_t * __restrict pC1 = pC + ((z + 0) * COL_B) * MMUL::size_C;
        int32_t * __restrict pC2 = pC + ((z + 1) * COL_B) * MMUL::size_C;
        int32_t * __restrict pC3 = pC + ((z + 2) * COL_B) * MMUL::size_C;
        int32_t * __restrict pC4 = pC + ((z + 3) * COL_B) * MMUL::size_C;

        for (unsigned j = 0; j < COL_B; j += 2) {
            const int8_t * __restrict pA1 = pA + ((z + 0) * COL_A) * MMUL::size_A;
            const int8_t * __restrict pA2 = pA + ((z + 1) * COL_A) * MMUL::size_A;
            const int8_t * __restrict pA3 = pA + ((z + 2) * COL_A) * MMUL::size_A;
            const int8_t * __restrict pA4 = pA + ((z + 3) * COL_A) * MMUL::size_A;

            const int8_t * __restrict pB1 = pB + (j + 0) * MMUL::size_B;
            const int8_t * __restrict pB2 = pB + (j + 1) * MMUL::size_B;

            MMUL C00, C01, C10, C11, C20, C21, C30, C31;
            if (first_k) {
                auto z0 = aie::zeros<int32_t, MMUL::size_C>();
                C00 = MMUL(z0); C01 = MMUL(z0);
                C10 = MMUL(z0); C11 = MMUL(z0);
                C20 = MMUL(z0); C21 = MMUL(z0);
                C30 = MMUL(z0); C31 = MMUL(z0);
            } else {
                C00 = MMUL(aie::load_v<MMUL::size_C>(pC1));
                C01 = MMUL(aie::load_v<MMUL::size_C>(pC1 + MMUL::size_C));
                C10 = MMUL(aie::load_v<MMUL::size_C>(pC2));
                C11 = MMUL(aie::load_v<MMUL::size_C>(pC2 + MMUL::size_C));
                C20 = MMUL(aie::load_v<MMUL::size_C>(pC3));
                C21 = MMUL(aie::load_v<MMUL::size_C>(pC3 + MMUL::size_C));
                C30 = MMUL(aie::load_v<MMUL::size_C>(pC4));
                C31 = MMUL(aie::load_v<MMUL::size_C>(pC4 + MMUL::size_C));
            }

            for (unsigned i = 0; i < COL_A; ++i)
                chess_prepare_for_pipelining
                chess_loop_range(16, 16)
            {
                auto A0 = aie::load_v<MMUL::size_A>(pA1); pA1 += MMUL::size_A;
                auto A1 = aie::load_v<MMUL::size_A>(pA2); pA2 += MMUL::size_A;
                auto A2 = aie::load_v<MMUL::size_A>(pA3); pA3 += MMUL::size_A;
                auto A3 = aie::load_v<MMUL::size_A>(pA4); pA4 += MMUL::size_A;

                auto B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * COL_B;
                auto B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * COL_B;

                C00.mac(A0, B0);
                C01.mac(A0, B1);
                C10.mac(A1, B0);
                C11.mac(A1, B1);
                C20.mac(A2, B0);
                C21.mac(A2, B1);
                C30.mac(A3, B0);
                C31.mac(A3, B1);
            }

            aie::store_v(pC1, C00.template to_vector<int32_t>()); pC1 += MMUL::size_C;
            aie::store_v(pC1, C01.template to_vector<int32_t>()); pC1 += MMUL::size_C;
            aie::store_v(pC2, C10.template to_vector<int32_t>()); pC2 += MMUL::size_C;
            aie::store_v(pC2, C11.template to_vector<int32_t>()); pC2 += MMUL::size_C;
            aie::store_v(pC3, C20.template to_vector<int32_t>()); pC3 += MMUL::size_C;
            aie::store_v(pC3, C21.template to_vector<int32_t>()); pC3 += MMUL::size_C;
            aie::store_v(pC4, C30.template to_vector<int32_t>()); pC4 += MMUL::size_C;
            aie::store_v(pC4, C31.template to_vector<int32_t>()); pC4 += MMUL::size_C;
        }
    }
}

int main() {
    constexpr unsigned col = CORE_INDEX / 4;
    constexpr unsigned row = CORE_IN_COLUMN;
    constexpr bool is_leader = (row == 0);

    for (;;) {
        acquire_greater_equal(63, 1);
        device_fence();

        Address addr_c = base_address(2);
        Address addr_a = {0, 0}, addr_b = {0, 0};

        // Multicast params (64 B) from Shim MM2S ch0 to all 4 cores in this column
        arm_b(params, 64);
        if constexpr (is_leader) {
            addr_a = base_address(0);
            addr_b = base_address(1);
            Address addr_p = base_address(3);
            shim_transfer(addr_p, 64, 10u, 0x1d214, 0u);
        }
        wait_b();

        const unsigned M       = params[0];
        const unsigned N       = params[1];
        const unsigned K       = params[2];
        const unsigned flags   = params[3];
        const unsigned tm_core = params[4]; // 64 (K<=2048), 32 (K==4096), 16 (K==8192)

        const unsigned m_strip = 4u * tm_core;
        const unsigned n_strips = M / m_strip;
        const unsigned n_tn     = N / TN;
        const unsigned n_tk     = K / TK;
        const unsigned row_a    = tm_core / R_M;
        const unsigned a_tile_bytes     = tm_core * TK;
        const unsigned core_strip_bytes = tm_core * K;
        const unsigned strip_bytes      = m_strip * K;
        const unsigned c_tile_bytes     = tm_core * TN * 4u;
        const bool pure_compute         = (flags & 1u) != 0;

        // Partition strips & N across 4 columns so all 4 columns stay balanced even when n_strips < 4
        unsigned col_strip_start, col_strip_step, col_tn_start, col_tn_step;
        if (n_strips >= 4u) {
            col_strip_start = col;
            col_strip_step  = 4u;
            col_tn_start    = 0u;
            col_tn_step     = 1u;
        } else if (n_strips == 2u) {
            col_strip_start = col / 2u;
            col_strip_step  = 2u;
            col_tn_start    = col % 2u;
            col_tn_step     = 2u;
        } else {
            col_strip_start = 0u;
            col_strip_step  = 1u;
            col_tn_start    = col;
            col_tn_step     = 4u;
        }

        if constexpr (is_leader) {
            leader_init_memtile_mm2s_bds(a_tile_bytes);
        }

        for (unsigned s = col_strip_start; s < n_strips; s += col_strip_step) {
            if constexpr (is_leader) {
                leader_load_memtile_a(add_addr(addr_a, s * strip_bytes), strip_bytes);
            }

            for (unsigned tn = col_tn_start; tn < n_tn; tn += col_tn_step) {
                unsigned cur = 0;

                // Kick tk = 0 (B multicast from DDR + A from MemTile SRAM)
                arm_b(buf_b[cur], B_TILE_BYTES);
                arm_a(buf_a[cur], a_tile_bytes);
                if constexpr (is_leader) {
                    leader_kick_step(add_addr(addr_b, (tn * n_tk + 0u) * B_TILE_BYTES),
                                     cur, 0u, core_strip_bytes, a_tile_bytes);
                }
                wait_b();
                wait_a();

                for (unsigned tk = 0; tk < n_tk; ++tk) {
                    const unsigned nxt = cur ^ 1u;
                    if (!pure_compute && tk + 1u < n_tk) {
                        arm_b(buf_b[nxt], B_TILE_BYTES);
                        arm_a(buf_a[nxt], a_tile_bytes);
                        if constexpr (is_leader) {
                            leader_kick_step(add_addr(addr_b, (tn * n_tk + (tk + 1u)) * B_TILE_BYTES),
                                             nxt, tk + 1u, core_strip_bytes, a_tile_bytes);
                        }
                    }

                    gemm_i8_i32(buf_a[cur], buf_b[cur], buf_c, row_a, tk == 0u);

                    if (!pure_compute && tk + 1u < n_tk) {
                        wait_b();
                        wait_a();
                        cur = nxt;
                    }
                }

                if (!pure_compute) {
                    const unsigned tm_idx = s * 4u + row;
                    const unsigned c_off  = (tm_idx * n_tn + tn) * c_tile_bytes;
                    upload_c(add_addr(addr_c, c_off), buf_c, c_tile_bytes);
                }
            }
        }

        completion_flag = 1;
        device_fence();
    }
}
