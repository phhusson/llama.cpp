#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<uint8_t> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    size_t sz = (size_t) f.tellg();
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read(reinterpret_cast<char *>(buf.data()), sz);
    return buf;
}

static uint32_t choose_tm_core(uint32_t K) {
    if (K <= 2048) return 64;
    if (K <= 4096) return 32;
    return 16;
}

// Pack A[M, K] row-major -> [M/tm_core, K/128, (tm_core/4), 16(k8), 4, 8]
static void pack_A(const int8_t * src, int8_t * dst, uint32_t M, uint32_t K, uint32_t tm_core) {
    const uint32_t n_tm = M / tm_core, n_tk = K / 128, row_a = tm_core / 4;
    const size_t tile_bytes = (size_t) tm_core * 128;
    for (uint32_t tm = 0; tm < n_tm; ++tm)
      for (uint32_t tk = 0; tk < n_tk; ++tk) {
        int8_t * tile = dst + ((size_t)tm * n_tk + tk) * tile_bytes;
        for (uint32_t r = 0; r < row_a; ++r)
          for (uint32_t k = 0; k < 16; ++k) {
            int8_t * blk = tile + (r * 16 + k) * 32;
            for (uint32_t ii = 0; ii < 4; ++ii) {
              const int8_t * row = src + (size_t)(tm * tm_core + r * 4 + ii) * K + (tk * 128 + k * 8);
              std::memcpy(blk + ii * 8, row, 8);
            }
          }
      }
}

// Pack B[K, N] row-major -> [N/64, K/128, 16(k8), 8(n8), 8, 8]
static void pack_B(const int8_t * src, int8_t * dst, uint32_t K, uint32_t N) {
    const uint32_t n_tn = N / 64, n_tk = K / 128;
    for (uint32_t tn = 0; tn < n_tn; ++tn)
      for (uint32_t tk = 0; tk < n_tk; ++tk) {
        int8_t * tile = dst + ((size_t)tn * n_tk + tk) * 8192;
        for (uint32_t k = 0; k < 16; ++k)
          for (uint32_t c = 0; c < 8; ++c) {
            int8_t * blk = tile + (k * 8 + c) * 64;
            for (uint32_t kk = 0; kk < 8; ++kk) {
              const int8_t * row = src + (size_t)(tk * 128 + k * 8 + kk) * N + (tn * 64 + c * 8);
              std::memcpy(blk + kk * 8, row, 8);
            }
          }
      }
}

// Unpack C[M/tm_core, N/64, (tm_core/4), 8(n8), 4, 8] -> C[M, N] row-major
static void unpack_C(const int32_t * src, int32_t * dst, uint32_t M, uint32_t N, uint32_t tm_core) {
    const uint32_t n_tm = M / tm_core, n_tn = N / 64, row_a = tm_core / 4;
    const size_t tile_elems = (size_t) tm_core * 64;
    for (uint32_t tm = 0; tm < n_tm; ++tm)
      for (uint32_t tn = 0; tn < n_tn; ++tn) {
        const int32_t * tile = src + ((size_t)tm * n_tn + tn) * tile_elems;
        for (uint32_t r = 0; r < row_a; ++r)
          for (uint32_t c = 0; c < 8; ++c) {
            const int32_t * blk = tile + (r * 8 + c) * 32;
            for (uint32_t ii = 0; ii < 4; ++ii) {
              int32_t * row = dst + (size_t)(tm * tm_core + r * 4 + ii) * N + (tn * 64 + c * 8);
              std::memcpy(row, blk + ii * 8, 8 * sizeof(int32_t));
            }
          }
      }
}

static bool test_exact(xrt::device & device, xrt::kernel & kernel, xrt::bo & bo_inst,
                       uint32_t inst_sz, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t tm_core = choose_tm_core(K);
    std::mt19937 rng(42 + M + K);
    std::uniform_int_distribution<int> dist(-40, 40);
    std::vector<int8_t> A_rm((size_t)M * K), B_rm((size_t)K * N);
    for (auto & v : A_rm) v = (int8_t) dist(rng);
    for (auto & v : B_rm) v = (int8_t) dist(rng);

    xrt::bo bo_a(device, (size_t)M * K, xrt::bo::flags::host_only, kernel.group_id(3));
    xrt::bo bo_b(device, (size_t)K * N, xrt::bo::flags::host_only, kernel.group_id(4));
    xrt::bo bo_c(device, (size_t)M * N * 4, xrt::bo::flags::host_only, kernel.group_id(5));
    xrt::bo bo_p(device, 64, xrt::bo::flags::host_only, kernel.group_id(6));

    pack_A(A_rm.data(), bo_a.map<int8_t *>(), M, K, tm_core);
    pack_B(B_rm.data(), bo_b.map<int8_t *>(), K, N);
    std::memset(bo_c.map<void *>(), 0, (size_t)M * N * 4);
    uint32_t * p = bo_p.map<uint32_t *>();
    std::memset(p, 0, 64);
    p[0] = M; p[1] = N; p[2] = K; p[3] = 0; p[4] = tm_core;

    bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_p.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto run = kernel(3u, bo_inst, inst_sz, bo_a, bo_b, bo_c, bo_p);
    auto st = run.wait(std::chrono::seconds(5));
    if (st != ERT_CMD_STATE_COMPLETED) {
        std::fprintf(stderr, "FAIL (%ux%ux%u): kernel state = %d\n", M, N, K, (int)st);
        return false;
    }
    bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    std::vector<int32_t> C_npu((size_t)M * N);
    unpack_C(bo_c.map<const int32_t *>(), C_npu.data(), M, N, tm_core);

    int mismatches = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            int32_t ref = 0;
            for (uint32_t k = 0; k < K; ++k) ref += int32_t(A_rm[(size_t)m * K + k]) * int32_t(B_rm[(size_t)k * N + n]);
            if (C_npu[(size_t)m * N + n] != ref) {
                if (mismatches < 5)
                    std::fprintf(stderr, "MISMATCH (%u,%u): npu=%d ref=%d\n", m, n, C_npu[(size_t)m * N + n], ref);
                ++mismatches;
            }
        }
    }
    if (mismatches > 0) {
        std::fprintf(stderr, "EXACTNESS FAILED (%ux%ux%u): %d / %u mismatches!\n", M, N, K, mismatches, M * N);
        return false;
    }
    std::printf("EXACTNESS PASSED: %ux%ux%u (tm_core=%u) bit-exact (0 / %u mismatches)!\n", M, N, K, tm_core, M * N);
    return true;
}

int main(int argc, char ** argv) {
    std::string dir = argc > 1 ? argv[1] : ".";
    xrt::device device(0);
    xrt::xclbin xclbin(dir + "/npu_int8_gemm.xclbin");
    auto uuid = device.register_xclbin(xclbin);
    xrt::hw_context ctx(device, uuid);
    xrt::kernel kernel(ctx, "int8_gemm");

    auto inst_bytes = read_file(dir + "/npu_int8_gemm.bin");
    xrt::bo bo_inst(device, inst_bytes.size(), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
    std::memcpy(bo_inst.map<void *>(), inst_bytes.data(), inst_bytes.size());
    bo_inst.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    // Test n_strips=1 (256x256x256), n_strips=2 (512x256x256), n_strips=4 (1024x256x256), and K=4096 (tm_core=32)!
    if (!test_exact(device, kernel, bo_inst, (uint32_t)inst_bytes.size(),  256, 256,  256)) return 1;
    if (!test_exact(device, kernel, bo_inst, (uint32_t)inst_bytes.size(),  512, 256,  256)) return 1;
    if (!test_exact(device, kernel, bo_inst, (uint32_t)inst_bytes.size(), 1024, 256,  256)) return 1;
    if (!test_exact(device, kernel, bo_inst, (uint32_t)inst_bytes.size(),  512, 256, 4096)) return 1;

    struct Shape { const char * name; uint32_t M, N, K; };
    std::vector<Shape> shapes = {
        { "GDN z-gate  (4096x4096x2048)", 4096, 4096, 2048 },
        { "Full wqkv   (8192x4096x2048)", 8192, 4096, 2048 },
        { "Attn out    (2048x4096x4096)", 2048, 4096, 4096 },
        { "hc_down     (256x4096x8192) ",  256, 4096, 8192 },
        { "hc_up       (8192x4096x256) ", 8192, 4096,  256 },
        { "shexp gu    (512x4096x2048) ",  512, 4096, 2048 },
        { "shexp down  (2048x4096x512) ", 2048, 4096,  512 },
    };

    xrt::bo bo_a(device, 32ull * 1024 * 1024, xrt::bo::flags::host_only, kernel.group_id(3));
    xrt::bo bo_b(device, 32ull * 1024 * 1024, xrt::bo::flags::host_only, kernel.group_id(4));
    xrt::bo bo_c(device, 136ull * 1024 * 1024, xrt::bo::flags::host_only, kernel.group_id(5));
    xrt::bo bo_p(device, 64, xrt::bo::flags::host_only, kernel.group_id(6));
    std::memset(bo_a.map<void *>(), 1, 32ull * 1024 * 1024);
    std::memset(bo_b.map<void *>(), 1, 32ull * 1024 * 1024);
    bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    std::printf("\n%-32s | %9s | %8s | %9s | %8s\n", "Shape (M x N x K)", "DDR ms", "DDR TOPS", "Core ms", "Core TOPS");
    std::printf("-------------------------------------------------------------------------------\n");
    for (const auto & s : shapes) {
        double ops = 2.0 * s.M * s.N * s.K;
        uint32_t tm_core = choose_tm_core(s.K);
        double ddr_ms = 0, core_ms = 0;
        for (int mode = 0; mode < 2; ++mode) {
            uint32_t * p = bo_p.map<uint32_t *>();
            std::memset(p, 0, 64);
            p[0] = s.M; p[1] = s.N; p[2] = s.K; p[3] = (uint32_t)mode; p[4] = tm_core;
            bo_p.sync(XCL_BO_SYNC_BO_TO_DEVICE);

            auto r0 = kernel(3u, bo_inst, (uint32_t)inst_bytes.size(), bo_a, bo_b, bo_c, bo_p);
            if (r0.wait(std::chrono::seconds(10)) != ERT_CMD_STATE_COMPLETED) {
                std::fprintf(stderr, "TIMEOUT on %s mode=%d\n", s.name, mode);
                return 1;
            }

            const int reps = 5;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                auto run = kernel(3u, bo_inst, (uint32_t)inst_bytes.size(), bo_a, bo_b, bo_c, bo_p);
                run.wait(std::chrono::seconds(10));
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
            if (mode == 0) ddr_ms = ms; else core_ms = ms;
        }
        std::printf("%-32s | %7.2f ms | %6.2f T | %7.2f ms | %6.2f T\n",
            s.name, ddr_ms, ops / (ddr_ms * 1e9), core_ms, ops / (core_ms * 1e9));
    }
    return 0;
}
