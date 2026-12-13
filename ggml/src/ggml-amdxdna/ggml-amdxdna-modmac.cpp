#include "ggml-amdxdna.h"
#include "ggml-amdxdna-modmac-async.h"
#include "ggml-impl.h"

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int    ZC_N_COLS        = 4;
constexpr int    ZC_N_STRIPS      = 16;
constexpr int    ZC_W_STRIP_BYTES = 3072;
constexpr int    ZC_X_STRIP_BYTES = 1056; // 4 rows x 256 B (M=2 interleaved x_tilde) + 32 B ctrl
constexpr size_t ZC_EXPERT_BYTES  = size_t(2) * ZC_N_STRIPS * 4 * ZC_W_STRIP_BYTES; // 393,216 B

#pragma pack(push, 1)
struct modmac_header {
    char     magic[4];
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t gu_M;
    uint32_t gu_K;
    uint32_t dn_M;
    float    cb_std;
    uint8_t  pad[32];
};

struct modmac_layer_entry {
    uint32_t gu_codec;
    uint32_t dn_codec;
    uint64_t gu_offset;
    uint64_t gu_exp_stride;
    uint64_t dn_offset;
    uint64_t dn_exp_stride;
    uint8_t  pad[24];
};
#pragma pack(pop)

static_assert(sizeof(modmac_header) == 64, "modmac_header must be 64 bytes");
static_assert(sizeof(modmac_layer_entry) == 64, "modmac_layer_entry must be 64 bytes");

inline float fp16_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while (!(m & 0x0400u)) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

inline void fwht_inplace(float * x, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + h];
                x[i + j]     = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(float(n));
    for (int i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

std::vector<uint32_t> load_insts(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open MOD-MAC insts: " + path);
    }
    std::vector<uint32_t> v;
    uint32_t w = 0;
    while (f.read(reinterpret_cast<char *>(&w), sizeof(w))) {
        v.push_back(w);
    }
    return v;
}

struct layer_meta {
    uint32_t gu_codec = 1;
    uint32_t dn_codec = 2;
    size_t   dn_bo_offset = 0;
    std::vector<uint16_t> gu_scales;
    std::vector<int8_t>   gu_sL;
    std::vector<int8_t>   gu_sR;
    std::vector<uint16_t> dn_scales;
    std::vector<int8_t>   dn_sL;
    std::vector<int8_t>   dn_sR;
};

// One deduplicated M=2 slot: computes expert `exp_id` for tok0 (and optionally tok1 >= 0 in the same NPU pass!)
struct expert_job_m2 {
    int   exp_id = 0;
    int   tok0   = -1;
    int   tok1   = -1;
    float w0     = 0.0f;
    float w1     = 0.0f;
};

struct modmac_zerocopy_engine {
    bool ready = false;
    int  npu_experts = 8; // 8 (full MoE on NPU) or 4 (parallel split: 4 on Vulkan0 + 4 on AMDXDNA0)
    int  exps_per_col = 2;
    int  slots_per_col = 4;
    int  batch_exps = 8;

    modmac_header hdr{};
    std::vector<layer_meta> layers;
    std::vector<xrt::bo> w_layer_bos;

    xrt::device dev;
    xrt::hw_context ctx;
    xrt::kernel kernel;
    xrt::bo bo_instr, bo_x, bo_y;
    xrt::run run;
    uint32_t * instr_ptr = nullptr;
    uint8_t  * x_bo_ptr  = nullptr;
    int32_t  * y_ptr     = nullptr;
    std::vector<uint8_t> x_stage;
    std::vector<std::vector<size_t>> bd_patch_words;
    std::mutex mtx;

    modmac_zerocopy_engine() {
        const char * bin_path = std::getenv("GGML_AMDXDNA_MODMAC");
        if (!bin_path || !*bin_path) {
            return;
        }
        const char * n_exp_env = std::getenv("GGML_AMDXDNA_MODMAC_NPU_EXPERTS");
        if (n_exp_env && *n_exp_env) {
            const int v = std::atoi(n_exp_env);
            if (v == 4 || v == 8) {
                npu_experts = v;
            }
        }
        exps_per_col  = (npu_experts == 4) ? 1 : 2;
        slots_per_col = exps_per_col * 2;
        batch_exps    = ZC_N_COLS * exps_per_col; // 4 or 8

        const char * xcl_prefix_env = std::getenv("GGML_AMDXDNA_MODMAC_XCLBIN");
        const std::string default_xcl = (npu_experts == 4)
            ? "/tmp/opencode/xdna1_modmac_vert/artifacts/qwen4_modmac_zc_4exp_m2"
            : "/tmp/opencode/xdna1_modmac_vert/artifacts/qwen4_modmac_zc_8exp_m2";
        const std::string xcl_prefix = (xcl_prefix_env && *xcl_prefix_env) ? std::string(xcl_prefix_env) : default_xcl;

        try {
            const auto t_load0 = std::chrono::high_resolution_clock::now();
            const int fd = open(bin_path, O_RDONLY);
            if (fd < 0) {
                throw std::runtime_error(std::string("cannot open ") + bin_path);
            }
            struct stat st{};
            if (fstat(fd, &st) != 0) {
                close(fd);
                throw std::runtime_error("fstat failed");
            }
            const size_t file_len = size_t(st.st_size);
            void * p = mmap(nullptr, file_len, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (p == MAP_FAILED) {
                throw std::runtime_error("mmap failed");
            }
            const uint8_t * base = static_cast<const uint8_t *>(p);
            std::memcpy(&hdr, base, sizeof(hdr));
            if (std::memcmp(hdr.magic, "MMAC", 4) != 0 || hdr.version != 1) {
                munmap(p, file_len);
                throw std::runtime_error("invalid MMAC binary header");
            }
            std::vector<modmac_layer_entry> ldir(hdr.n_layers);
            std::memcpy(ldir.data(), base + 64, hdr.n_layers * sizeof(modmac_layer_entry));

            dev = xrt::device(0);
            auto xcl = xrt::xclbin(xcl_prefix + ".xclbin");
            dev.register_xclbin(xcl);
            ctx = xrt::hw_context(dev, xcl.get_uuid());
            kernel = xrt::kernel(ctx, "MLIR_AIE");

            auto instr = load_insts(xcl_prefix + "_insts.bin");
            bd_patch_words.resize(batch_exps);
            for (int ei = 0; ei < batch_exps; ++ei) {
                const uint32_t sent = uint32_t(ei + 1) * 0x00100000u;
                for (size_t wi = 0; wi < instr.size(); ++wi) {
                    if (instr[wi] == sent) {
                        bd_patch_words[ei].push_back(wi);
                    }
                }
                if (bd_patch_words[ei].size() != 2) {
                    munmap(p, file_len);
                    throw std::runtime_error("unexpected sentinel count for expert BD " + std::to_string(ei));
                }
            }

            const size_t x_bytes = size_t(ZC_N_COLS) * slots_per_col * ZC_N_STRIPS * ZC_X_STRIP_BYTES;
            // M=2 output: 512 int32s per slot (256 tok0 + 256 tok1)
            const size_t y_bytes = size_t(ZC_N_COLS) * slots_per_col * 4 * 512 * sizeof(int32_t);

            bo_instr = xrt::bo(dev, instr.size() * sizeof(uint32_t), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
            bo_x     = xrt::bo(dev, x_bytes, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
            bo_y     = xrt::bo(dev, y_bytes, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));

            instr_ptr = bo_instr.map<uint32_t *>();
            std::memcpy(instr_ptr, instr.data(), instr.size() * sizeof(uint32_t));
            x_bo_ptr = bo_x.map<uint8_t *>();
            x_stage.assign(x_bytes, 0);
            y_ptr = bo_y.map<int32_t *>();

            layers.resize(hdr.n_layers);
            w_layer_bos.reserve(hdr.n_layers);
            size_t total_bo_bytes = 0;

            for (uint32_t li = 0; li < hdr.n_layers; ++li) {
                const auto & ent = ldir[li];
                auto & lm = layers[li];
                lm.gu_codec = ent.gu_codec;
                lm.dn_codec = ent.dn_codec;
                const uint32_t n_exp = hdr.n_experts;

                const size_t gu_blocks_per_exp = (ent.gu_codec == 2) ? 2 : 1;
                const size_t gu_bo_bytes = size_t(n_exp) * gu_blocks_per_exp * ZC_EXPERT_BYTES;
                const size_t dn_bo_bytes = size_t(n_exp) * ZC_EXPERT_BYTES;
                lm.dn_bo_offset = gu_bo_bytes;

                xrt::bo wbo(dev, gu_bo_bytes + dn_bo_bytes, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
                uint8_t * wdst = wbo.map<uint8_t *>();
                total_bo_bytes += gu_bo_bytes + dn_bo_bytes;

                lm.gu_scales.resize(size_t(n_exp) * 4 * 2048);
                lm.gu_sL.resize(size_t(n_exp) * 1024);
                lm.gu_sR.resize(size_t(n_exp) * 2048);
                lm.dn_scales.resize(size_t(n_exp) * 8 * 512);
                lm.dn_sL.resize(size_t(n_exp) * 2048);
                lm.dn_sR.resize(size_t(n_exp) * 512);

                #pragma omp parallel for schedule(static)
                for (uint32_t e = 0; e < n_exp; ++e) {
                    const uint8_t * gsrc = base + ent.gu_offset + size_t(e) * ent.gu_exp_stride;
                    std::memcpy(lm.gu_scales.data() + size_t(e) * 4 * 2048, gsrc, 4 * 2048 * 2);
                    std::memcpy(lm.gu_sL.data() + size_t(e) * 1024, gsrc + 4 * 2048 * 2, 1024);
                    std::memcpy(lm.gu_sR.data() + size_t(e) * 2048, gsrc + 4 * 2048 * 2 + 1024, 2048);
                    const uint8_t * gw = gsrc + 4 * 2048 * 2 + 1024 + 2048;

                    if (ent.gu_codec == 1) {
                        uint8_t * edst = wdst + size_t(e) * ZC_EXPERT_BYTES;
                        for (int half = 0; half < 2; ++half) {
                            for (int s = 0; s < 16; ++s) {
                                for (int r = 0; r < 4; ++r) {
                                    const uint8_t * sp = gw + (size_t(r) * 32 + half * 16 + s) * 3072;
                                    uint8_t * dp = edst + ((size_t(half) * 16 + s) * 4 + r) * 3072;
                                    std::memcpy(dp, sp, 3072);
                                }
                            }
                        }
                    } else {
                        uint8_t * edst = wdst + size_t(e) * 2 * ZC_EXPERT_BYTES;
                        for (int blk = 0; blk < 2; ++blk) {
                            uint8_t * bdst = edst + size_t(blk) * ZC_EXPERT_BYTES;
                            for (int si_loc = 0; si_loc < 2; ++si_loc) {
                                const int q = blk * 2 + si_loc;
                                for (int s = 0; s < 16; ++s) {
                                    for (int r = 0; r < 4; ++r) {
                                        const uint8_t * sp = gw + (size_t(r) * 64 + q * 16 + s) * 2048;
                                        uint8_t * dp = bdst + ((size_t(si_loc) * 16 + s) * 4 + r) * 3072;
                                        std::memcpy(dp, sp, 2048);
                                    }
                                }
                            }
                        }
                    }

                    const uint8_t * dsrc = base + ent.dn_offset + size_t(e) * ent.dn_exp_stride;
                    std::memcpy(lm.dn_scales.data() + size_t(e) * 8 * 512, dsrc, 8 * 512 * 2);
                    std::memcpy(lm.dn_sL.data() + size_t(e) * 2048, dsrc + 8 * 512 * 2, 2048);
                    std::memcpy(lm.dn_sR.data() + size_t(e) * 512, dsrc + 8 * 512 * 2 + 2048, 512);
                    const uint8_t * dw = dsrc + 8 * 512 * 2 + 2048 + 512;

                    uint8_t * ddst = wdst + lm.dn_bo_offset + size_t(e) * ZC_EXPERT_BYTES;
                    for (int vg = 0; vg < 2; ++vg) {
                        for (int s = 0; s < 16; ++s) {
                            for (int r = 0; r < 4; ++r) {
                                const int vc = vg * 4 + r;
                                const uint8_t * sp = dw + (size_t(vc) * 16 + s) * 2048;
                                uint8_t * dp = ddst + ((size_t(vg) * 16 + s) * 4 + r) * 3072;
                                std::memcpy(dp, sp, 2048);
                            }
                        }
                    }
                }
                wbo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                w_layer_bos.push_back(std::move(wbo));
            }

            munmap(p, file_len);

            run = xrt::run(kernel);
            run.set_arg(0, 3);
            run.set_arg(1, bo_instr);
            run.set_arg(2, uint32_t(instr.size()));
            run.set_arg(3, w_layer_bos[0]);
            run.set_arg(4, bo_x);
            run.set_arg(5, bo_y);

            ready = true;
            const double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_load0).count();
            GGML_LOG_INFO("AMDXDNA MOD-MAC ZC-M2: loaded %u layers (%.2f GB BOs, npu_experts=%d, xclbin=%s.xclbin) in %.2fs\n",
                          hdr.n_layers, double(total_bo_bytes) / 1e9, npu_experts, xcl_prefix.c_str(), load_s);
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("AMDXDNA MOD-MAC ZC-M2 init failed: %s\n", e.what());
            ready = false;
        }
    }

    void exec_npu_zerocopy(int il, const std::vector<uint32_t> & expert_bo_offsets) {
        for (int ei = 0; ei < batch_exps; ++ei) {
            const uint32_t off = expert_bo_offsets[ei];
            instr_ptr[bd_patch_words[ei][0]] = off;
            instr_ptr[bd_patch_words[ei][1]] = off;
        }
        bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        std::memcpy(x_bo_ptr, x_stage.data(), x_stage.size());
        bo_x.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        run.set_arg(3, w_layer_bos[il]);
        run.start();
        const auto st = run.wait();
        if (st != ERT_CMD_STATE_COMPLETED) {
            GGML_ABORT("AMDXDNA MOD-MAC ZC-M2 NPU failed (state=%d)", int(st));
        }
        bo_y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    }

    // Pack BOTH tok0 (`x_in0`) and tok1 (`x_in1`, nullable) into one M=2 expert slot!
    inline void pack_x_for_expert_m2(
            int ei, uint32_t codec, int n_vc, int K,
            const uint16_t * scales_fp16, const int8_t * sR,
            const float * x_in0, const float * x_in1,
            int k_base_si0, int k_base_si1, int vc_base_si0, int vc_base_si1,
            float * out_sx0, float * out_sx1) {
        auto prep_tok = [&](const float * xin, int16_t dst_i16[8][2048], float * sx_out) {
            if (!xin) {
                for (int vc = 0; vc < n_vc; ++vc) {
                    sx_out[vc] = 1.0f;
                    std::memset(dst_i16[vc], 0, size_t(K) * sizeof(int16_t));
                }
                return;
            }
            alignas(64) float x_rot[2048];
            for (int k = 0; k < K; ++k) {
                x_rot[k] = xin[k] * float(sR[k]);
            }
            fwht_inplace(x_rot, K);
            alignas(64) float x_sc[2048];
            for (int vc = 0; vc < n_vc; ++vc) {
                const uint16_t * sc_row = scales_fp16 + size_t(vc) * K;
                float amax = 1e-12f;
                for (int k = 0; k < K; ++k) {
                    const float v = fp16_to_f32(sc_row[k]) * x_rot[k];
                    x_sc[k] = v;
                    const float av = std::fabs(v);
                    if (av > amax) {
                        amax = av;
                    }
                }
                const float sx = 512.0f / amax;
                sx_out[vc] = sx;
                for (int k = 0; k < K; ++k) {
                    dst_i16[vc][k] = int16_t(std::lrint(x_sc[k] * sx));
                }
            }
        };

        alignas(64) int16_t x0_i16[8][2048];
        alignas(64) int16_t x1_i16[8][2048];
        prep_tok(x_in0, x0_i16, out_sx0);
        prep_tok(x_in1, x1_i16, out_sx1);

        const int k_strip_cols = (codec == 1) ? 64 : 32;
        const int n_x4 = k_strip_cols / 4;
        const int col = ei / exps_per_col;
        const int eh  = ei % exps_per_col;
        const int k_bases[2]  = { k_base_si0, k_base_si1 };
        const int vc_bases[2] = { vc_base_si0, vc_base_si1 };

        for (int si_loc = 0; si_loc < 2; ++si_loc) {
            const int si = eh * 2 + si_loc;
            const int kb = k_bases[si_loc];
            const int vb = vc_bases[si_loc];
            uint8_t * slot_base = x_stage.data() + (size_t(col) * slots_per_col + si) * ZC_N_STRIPS * ZC_X_STRIP_BYTES;
            for (int s = 0; s < ZC_N_STRIPS; ++s) {
                uint8_t * dst = slot_base + size_t(s) * ZC_X_STRIP_BYTES;
                for (int r = 0; r < 4; ++r) {
                    int16_t * xd = reinterpret_cast<int16_t *>(dst + r * 256);
                    const int16_t * xs0 = x0_i16[vb + r] + kb + s * k_strip_cols;
                    const int16_t * xs1 = x1_i16[vb + r] + kb + s * k_strip_cols;
                    for (int b = 0; b < n_x4; ++b) {
                        std::memcpy(xd + b * 8 + 0, xs0 + b * 4, 8);
                        std::memcpy(xd + b * 8 + 4, xs1 + b * 4, 8);
                    }
                }
                uint32_t * ctrl = reinterpret_cast<uint32_t *>(dst + 1024);
                ctrl[0] = codec;
                ctrl[1] = (s == 0) ? 1u : 0u;
            }
        }
    }

    // Execute a batch of up to `batch_exps` (4 or 8) dual-token expert jobs on layer `il`
    void run_job_batch(
            int il, const std::vector<expert_job_m2> & jobs, int n_jobs,
            const std::vector<const float *> & x_toks,
            std::vector<float *> & y_toks) {
        const auto & lm = layers[il];
        std::vector<uint32_t> bo_offs(batch_exps, 0);
        float sx_gu0[8][4], sx_gu1[8][4];
        float sx_dn0[8][8], sx_dn1[8][8];
        alignas(64) float h_swiglu0[8 * 512];
        alignas(64) float h_swiglu1[8 * 512];

        auto y_slot_ptr = [&](int ei, int si_loc, int row, int tok_slot) -> const int32_t * {
            const int col = ei / exps_per_col;
            const int eh  = ei % exps_per_col;
            const int si  = eh * 2 + si_loc;
            const size_t tile_idx = size_t(col) * (slots_per_col * 4) + size_t(si) * 4 + row;
            return y_ptr + tile_idx * 512 + tok_slot * 256;
        };

        if (lm.gu_codec == 1) {
            #pragma omp parallel for num_threads(4) schedule(static)
            for (int ei = 0; ei < batch_exps; ++ei) {
                if (ei < n_jobs) {
                    const auto & jb = jobs[ei];
                    bo_offs[ei] = uint32_t(size_t(jb.exp_id) * ZC_EXPERT_BYTES);
                    pack_x_for_expert_m2(
                        ei, 1, 4, 2048,
                        lm.gu_scales.data() + size_t(jb.exp_id) * 4 * 2048,
                        lm.gu_sR.data() + size_t(jb.exp_id) * 2048,
                        x_toks[jb.tok0], jb.tok1 >= 0 ? x_toks[jb.tok1] : nullptr,
                        0, 1024, 0, 0, sx_gu0[ei], sx_gu1[ei]);
                } else {
                    bo_offs[ei] = 0;
                    // Mark noop
                    const int col = ei / exps_per_col, eh = ei % exps_per_col;
                    for (int si_loc = 0; si_loc < 2; ++si_loc) {
                        uint8_t * sb = x_stage.data() + (size_t(col) * slots_per_col + eh * 2 + si_loc) * ZC_N_STRIPS * ZC_X_STRIP_BYTES;
                        for (int s = 0; s < ZC_N_STRIPS; ++s) {
                            uint32_t * ctrl = reinterpret_cast<uint32_t *>(sb + size_t(s) * ZC_X_STRIP_BYTES + 1024);
                            ctrl[0] = 0; ctrl[1] = 0;
                        }
                    }
                }
            }
            exec_npu_zerocopy(il, bo_offs);

            #pragma omp parallel for num_threads(4) schedule(static)
            for (int ei = 0; ei < n_jobs; ++ei) {
                const auto & jb = jobs[ei];
                const int8_t * sL = lm.gu_sL.data() + size_t(jb.exp_id) * 1024;
                auto finish_gu = [&](int tok_slot, const float * sx_arr, float * ho) {
                    alignas(64) float gu_f[1024];
                    for (int vc = 0; vc < 4; ++vc) {
                        const float inv = 1.0f / (sx_arr[vc] * hdr.cb_std);
                        const int32_t * y0 = y_slot_ptr(ei, 0, vc, tok_slot);
                        const int32_t * y1 = y_slot_ptr(ei, 1, vc, tok_slot);
                        for (int m = 0; m < 256; ++m) {
                            gu_f[vc * 256 + m] = float(y0[m] + y1[m]) * inv;
                        }
                    }
                    fwht_inplace(gu_f, 1024);
                    for (int m = 0; m < 512; ++m) {
                        const float g = gu_f[m] * float(sL[m]);
                        const float u = gu_f[512 + m] * float(sL[512 + m]);
                        ho[m] = (g / (1.0f + std::exp(-g))) * u;
                    }
                };
                finish_gu(0, sx_gu0[ei], h_swiglu0 + ei * 512);
                if (jb.tok1 >= 0) {
                    finish_gu(1, sx_gu1[ei], h_swiglu1 + ei * 512);
                }
            }
        } else {
            // 2.00 bpw gate_up (Layers 0 & 39): 2 calls
            std::vector<int32_t> gu_acc0(size_t(n_jobs) * 1024, 0);
            std::vector<int32_t> gu_acc1(size_t(n_jobs) * 1024, 0);
            for (int blk = 0; blk < 2; ++blk) {
                #pragma omp parallel for num_threads(4) schedule(static)
                for (int ei = 0; ei < batch_exps; ++ei) {
                    if (ei < n_jobs) {
                        const auto & jb = jobs[ei];
                        bo_offs[ei] = uint32_t((size_t(jb.exp_id) * 2 + blk) * ZC_EXPERT_BYTES);
                        pack_x_for_expert_m2(
                            ei, 2, 4, 2048,
                            lm.gu_scales.data() + size_t(jb.exp_id) * 4 * 2048,
                            lm.gu_sR.data() + size_t(jb.exp_id) * 2048,
                            x_toks[jb.tok0], jb.tok1 >= 0 ? x_toks[jb.tok1] : nullptr,
                            blk * 1024 + 0, blk * 1024 + 512, 0, 0, sx_gu0[ei], sx_gu1[ei]);
                    } else {
                        bo_offs[ei] = 0;
                        const int col = ei / exps_per_col, eh = ei % exps_per_col;
                        for (int si_loc = 0; si_loc < 2; ++si_loc) {
                            uint8_t * sb = x_stage.data() + (size_t(col) * slots_per_col + eh * 2 + si_loc) * ZC_N_STRIPS * ZC_X_STRIP_BYTES;
                            for (int s = 0; s < ZC_N_STRIPS; ++s) {
                                uint32_t * ctrl = reinterpret_cast<uint32_t *>(sb + size_t(s) * ZC_X_STRIP_BYTES + 1024);
                                ctrl[0] = 0; ctrl[1] = 0;
                            }
                        }
                    }
                }
                exec_npu_zerocopy(il, bo_offs);
                for (int ei = 0; ei < n_jobs; ++ei) {
                    for (int vc = 0; vc < 4; ++vc) {
                        const int32_t * y0 = y_slot_ptr(ei, 0, vc, 0);
                        const int32_t * y1 = y_slot_ptr(ei, 1, vc, 0);
                        int32_t * d0 = gu_acc0.data() + (ei * 4 + vc) * 256;
                        for (int m = 0; m < 256; ++m) d0[m] += y0[m] + y1[m];
                        if (jobs[ei].tok1 >= 0) {
                            const int32_t * z0 = y_slot_ptr(ei, 0, vc, 1);
                            const int32_t * z1 = y_slot_ptr(ei, 1, vc, 1);
                            int32_t * d1 = gu_acc1.data() + (ei * 4 + vc) * 256;
                            for (int m = 0; m < 256; ++m) d1[m] += z0[m] + z1[m];
                        }
                    }
                }
            }
            #pragma omp parallel for num_threads(4) schedule(static)
            for (int ei = 0; ei < n_jobs; ++ei) {
                const auto & jb = jobs[ei];
                const int8_t * sL = lm.gu_sL.data() + size_t(jb.exp_id) * 1024;
                auto finish_gu = [&](const int32_t * acc_base, const float * sx_arr, float * ho) {
                    alignas(64) float gu_f[1024];
                    for (int vc = 0; vc < 4; ++vc) {
                        const float inv = 1.0f / (sx_arr[vc] * hdr.cb_std);
                        const int32_t * yp = acc_base + vc * 256;
                        for (int m = 0; m < 256; ++m) gu_f[vc * 256 + m] = float(yp[m]) * inv;
                    }
                    fwht_inplace(gu_f, 1024);
                    for (int m = 0; m < 512; ++m) {
                        const float g = gu_f[m] * float(sL[m]);
                        const float u = gu_f[512 + m] * float(sL[512 + m]);
                        ho[m] = (g / (1.0f + std::exp(-g))) * u;
                    }
                };
                finish_gu(gu_acc0.data() + ei * 1024, sx_gu0[ei], h_swiglu0 + ei * 512);
                if (jb.tok1 >= 0) {
                    finish_gu(gu_acc1.data() + ei * 1024, sx_gu1[ei], h_swiglu1 + ei * 512);
                }
            }
        }

        // 2.00 bpw down (1 single zero-copy M=2 NPU call!)
        #pragma omp parallel for num_threads(4) schedule(static)
        for (int ei = 0; ei < batch_exps; ++ei) {
            if (ei < n_jobs) {
                const auto & jb = jobs[ei];
                bo_offs[ei] = uint32_t(lm.dn_bo_offset + size_t(jb.exp_id) * ZC_EXPERT_BYTES);
                pack_x_for_expert_m2(
                    ei, 2, 8, 512,
                    lm.dn_scales.data() + size_t(jb.exp_id) * 8 * 512,
                    lm.dn_sR.data() + size_t(jb.exp_id) * 512,
                    h_swiglu0 + ei * 512, jb.tok1 >= 0 ? (h_swiglu1 + ei * 512) : nullptr,
                    0, 0, 0, 4, sx_dn0[ei], sx_dn1[ei]);
            } else {
                bo_offs[ei] = 0;
                const int col = ei / exps_per_col, eh = ei % exps_per_col;
                for (int si_loc = 0; si_loc < 2; ++si_loc) {
                    uint8_t * sb = x_stage.data() + (size_t(col) * slots_per_col + eh * 2 + si_loc) * ZC_N_STRIPS * ZC_X_STRIP_BYTES;
                    for (int s = 0; s < ZC_N_STRIPS; ++s) {
                        uint32_t * ctrl = reinterpret_cast<uint32_t *>(sb + size_t(s) * ZC_X_STRIP_BYTES + 1024);
                        ctrl[0] = 0; ctrl[1] = 0;
                    }
                }
            }
        }
        exec_npu_zerocopy(il, bo_offs);

        // Inverse FWHT_2048 + accumulate weighted expert outputs into y_toks[tok0] & y_toks[tok1]
        alignas(64) float dn_out0[8][2048];
        alignas(64) float dn_out1[8][2048];
        #pragma omp parallel for num_threads(4) schedule(static)
        for (int ei = 0; ei < n_jobs; ++ei) {
            const auto & jb = jobs[ei];
            const int8_t * sL = lm.dn_sL.data() + size_t(jb.exp_id) * 2048;
            auto finish_dn = [&](int tok_slot, const float * sx_arr, float w, float * dst) {
                for (int vc = 0; vc < 8; ++vc) {
                    const float inv = 1.0f / (sx_arr[vc] * hdr.cb_std);
                    const int32_t * yp = y_slot_ptr(ei, vc / 4, vc % 4, tok_slot);
                    for (int m = 0; m < 256; ++m) dst[vc * 256 + m] = float(yp[m]) * inv;
                }
                fwht_inplace(dst, 2048);
                for (int m = 0; m < 2048; ++m) dst[m] *= w * float(sL[m]);
            };
            finish_dn(0, sx_dn0[ei], jb.w0, dn_out0[ei]);
            if (jb.tok1 >= 0) {
                finish_dn(1, sx_dn1[ei], jb.w1, dn_out1[ei]);
            }
        }
        for (int ei = 0; ei < n_jobs; ++ei) {
            const auto & jb = jobs[ei];
            float * y0 = y_toks[jb.tok0];
            for (int m = 0; m < 2048; ++m) y0[m] += dn_out0[ei][m];
            if (jb.tok1 >= 0) {
                float * y1 = y_toks[jb.tok1];
                for (int m = 0; m < 2048; ++m) y1[m] += dn_out1[ei][m];
            }
        }
    }

    // Main multi-token entry point (M = 1..4): deduplicates shared experts across MTP tokens into M=2 slots!
    void run_tokens(int il, int n_tokens, int n_exps_per_tok,
                    const std::vector<const float *> & x_toks,
                    const std::vector<const int32_t *> & ids_toks,
                    const std::vector<const float *> & w_toks,
                    std::vector<float *> & y_toks) {
        std::lock_guard<std::mutex> lock(mtx);
        for (int t = 0; t < n_tokens; ++t) {
            std::memset(y_toks[t], 0, 2048 * sizeof(float));
        }

        // Deduplicate by expert_id across all tokens -> pair up 2 tokens sharing an expert into 1 M=2 job!
        std::map<int, std::vector<std::pair<int, float>>> by_exp;
        for (int t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < n_exps_per_tok; ++k) {
                by_exp[ids_toks[t][k]].push_back({t, w_toks[t][k]});
            }
        }
        std::vector<expert_job_m2> all_jobs;
        all_jobs.reserve(size_t(n_tokens) * n_exps_per_tok);
        for (const auto & kv : by_exp) {
            const int eid = kv.first;
            const auto & uses = kv.second;
            for (size_t i = 0; i < uses.size(); i += 2) {
                expert_job_m2 jb;
                jb.exp_id = eid;
                jb.tok0   = uses[i].first;
                jb.w0     = uses[i].second;
                if (i + 1 < uses.size()) {
                    jb.tok1 = uses[i + 1].first;
                    jb.w1   = uses[i + 1].second;
                }
                all_jobs.push_back(jb);
            }
        }

        // Execute in chunks of `batch_exps` (4 or 8)
        for (size_t b0 = 0; b0 < all_jobs.size(); b0 += size_t(batch_exps)) {
            const int n_chunk = int(std::min<size_t>(size_t(batch_exps), all_jobs.size() - b0));
            std::vector<expert_job_m2> sub(all_jobs.begin() + b0, all_jobs.begin() + b0 + n_chunk);
            run_job_batch(il, sub, n_chunk, x_toks, y_toks);
        }
    }
};

modmac_zerocopy_engine & get_engine() {
    static modmac_zerocopy_engine inst;
    return inst;
}

} // namespace

bool ggml_amdxdna_modmac_available(void) {
    const char * a = std::getenv("GGML_AMDXDNA_MODMAC_ASYNC");
    if (a && std::strcmp(a, "1") == 0) {
        return amdxdna_modmac_async_available();
    }
    return get_engine().ready;
}

int ggml_amdxdna_modmac_npu_experts(void) {
    const char * a = std::getenv("GGML_AMDXDNA_MODMAC_ASYNC");
    if (a && std::strcmp(a, "1") == 0) {
        return 8;
    }
    return get_engine().npu_experts;
}

bool ggml_amdxdna_modmac_enabled(int il, int64_t n_embd, int64_t n_expert, int64_t n_expert_used) {
    const char * a = std::getenv("GGML_AMDXDNA_MODMAC_ASYNC");
    if (a && std::strcmp(a, "1") == 0) {
        return amdxdna_modmac_async_available() && il >= 0 && il < 40 && n_embd == 2048 && n_expert == 256 && n_expert_used == 8;
    }
    auto & eng = get_engine();
    return eng.ready &&
           il >= 0 && uint32_t(il) < eng.hdr.n_layers &&
           n_embd == int64_t(eng.hdr.gu_K) &&
           n_expert == int64_t(eng.hdr.n_experts) &&
           n_expert_used == 8;
}

void ggml_amdxdna_modmac_moe_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        const struct ggml_tensor * c,
        int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    const int il = int(reinterpret_cast<intptr_t>(userdata));
    const int n_tokens = int(a->ne[1]);
    const int n_exps_per_tok = int(b->ne[0]);
    auto & eng = get_engine();

    std::vector<const float *>   x_toks(n_tokens);
    std::vector<const int32_t *> ids_toks(n_tokens);
    std::vector<const float *>   w_toks(n_tokens);
    std::vector<float *>         y_toks(n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        x_toks[t]   = reinterpret_cast<const float *>(static_cast<const char *>(a->data) + t * a->nb[1]);
        ids_toks[t] = reinterpret_cast<const int32_t *>(static_cast<const char *>(b->data) + t * b->nb[1]);
        w_toks[t]   = reinterpret_cast<const float *>(static_cast<const char *>(c->data) + t * c->nb[1]);
        y_toks[t]   = reinterpret_cast<float *>(static_cast<char *>(dst->data) + t * dst->nb[1]);
    }
    eng.run_tokens(il, n_tokens, n_exps_per_tok, x_toks, ids_toks, w_toks, y_toks);
}
