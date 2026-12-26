#include "ggml-vulkan-npu-int8.h"

#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(GGML_VULKAN_NPU_INT8) && defined(__linux__)

#include <drm/drm.h>
#include <drm/amdgpu_drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#ifndef AMDGPU_GEM_CREATE_BOOKKEEP_SYNC
#define AMDGPU_GEM_CREATE_BOOKKEEP_SYNC (1ULL << 17)
#endif
#ifndef MPOL_DEFAULT
#define MPOL_DEFAULT 0
#endif
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

constexpr int kNumSlots = 2;
constexpr size_t kSizeA = 32ull * 1024 * 1024;
constexpr size_t kSizeB = 32ull * 1024 * 1024;
constexpr size_t kSizeC = 96ull * 1024 * 1024;
constexpr size_t kSizeP = 4096;
constexpr size_t kPoolABytes = 1536ull * 1024 * 1024; // 1.5 GiB pre-allocated XRT A_i8 weight cache pool (fits all 40L big dense + K/V + shexp!)

static void parallel_memcpy(void * dst, const void * src, size_t nbytes) {
#ifdef _OPENMP
    if (nbytes >= 1024 * 1024) {
        constexpr size_t kChunk = 256 * 1024;
        const size_t n_chunks = (nbytes + kChunk - 1) / kChunk;
        uint8_t * d = static_cast<uint8_t *>(dst);
        const uint8_t * s = static_cast<const uint8_t *>(src);
        #pragma omp parallel for num_threads(8) schedule(static)
        for (size_t c = 0; c < n_chunks; ++c) {
            const size_t off = c * kChunk;
            const size_t len = std::min(kChunk, nbytes - off);
            std::memcpy(d + off, s + off, len);
        }
        return;
    }
#endif
    std::memcpy(dst, src, nbytes);
}

// Fast 8-thread Zen4 AVX2 unpack: tiled int32 C[M/tm, N/64, tm/4, 8(c), 4(ii), 8(nn)]
// -> row-major FP32 dst[N, M] = float(C[m, n]) * scale_a[m] * scale_b[n]
// Iterates (tm, tn) sequentially over src (100% linear read of each 16KB tile in L1D!),
// stages 8x64 transposed floats in L1D, and writes 64-byte-aligned rows with non-temporal
// _mm256_stream_ps (zero RFO traffic, zero cache pollution for GPU vkCmdCopyBuffer!).
static void parallel_unpack_c_f32(
    const int32_t * __restrict src,
    float * __restrict dst,
    const float * __restrict scale_a,
    const float * __restrict scale_b,
    uint32_t M,
    uint32_t N,
    uint32_t tm_core) {
    const uint32_t n_tm = M / tm_core;
    const uint32_t n_tn = N / 64u;
    const uint32_t row_a = tm_core / 4u;
    const size_t tile_elems = (size_t) tm_core * 64u;
    const size_t total_tiles = (size_t) n_tm * n_tn;
#if defined(__AVX2__)
    const bool use_nt = (((uintptr_t) dst & 31u) == 0) && ((M & 7u) == 0) && ((tm_core & 7u) == 0);
#endif

    #pragma omp parallel for num_threads(8) schedule(static)
    for (size_t tid = 0; tid < total_tiles; ++tid) {
        const uint32_t tm = (uint32_t) (tid / n_tn);
        const uint32_t tn = (uint32_t) (tid % n_tn);
        const int32_t * tile = src + tid * tile_elems;
        const uint32_t m_base = tm * tm_core;
        const float * sa_tile = scale_a + m_base;

        alignas(32) float buf[64][64]; // max tm_core = 64; 16 KiB fits in L1D!
        for (uint32_t r = 0; r < row_a; ++r) {
            const uint32_t mr = r * 4u;
            const float sa0 = sa_tile[mr + 0u];
            const float sa1 = sa_tile[mr + 1u];
            const float sa2 = sa_tile[mr + 2u];
            const float sa3 = sa_tile[mr + 3u];
#if defined(__AVX2__)
            const __m256 vsa0 = _mm256_set1_ps(sa0);
            const __m256 vsa1 = _mm256_set1_ps(sa1);
            const __m256 vsa2 = _mm256_set1_ps(sa2);
            const __m256 vsa3 = _mm256_set1_ps(sa3);
#endif
            for (uint32_t c = 0; c < 8u; ++c) {
                const uint32_t cn = c * 8u;
                const int32_t * blk = tile + (r * 8u + c) * 32u;
                const float * sb = scale_b + tn * 64u + cn;
#if defined(__AVX2__)
                const __m256 v_sb = _mm256_loadu_ps(sb);
                const __m256 r0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk +  0))), _mm256_mul_ps(vsa0, v_sb));
                const __m256 r1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk +  8))), _mm256_mul_ps(vsa1, v_sb));
                const __m256 r2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk + 16))), _mm256_mul_ps(vsa2, v_sb));
                const __m256 r3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk + 24))), _mm256_mul_ps(vsa3, v_sb));
                const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
                const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
                const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
                const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
                const __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
                const __m256 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
                _mm_store_ps(buf[cn + 0u] + mr, _mm256_castps256_ps128(u0));
                _mm_store_ps(buf[cn + 1u] + mr, _mm256_castps256_ps128(u1));
                _mm_store_ps(buf[cn + 2u] + mr, _mm256_castps256_ps128(u2));
                _mm_store_ps(buf[cn + 3u] + mr, _mm256_castps256_ps128(u3));
                _mm_store_ps(buf[cn + 4u] + mr, _mm256_extractf128_ps(u0, 1));
                _mm_store_ps(buf[cn + 5u] + mr, _mm256_extractf128_ps(u1, 1));
                _mm_store_ps(buf[cn + 6u] + mr, _mm256_extractf128_ps(u2, 1));
                _mm_store_ps(buf[cn + 7u] + mr, _mm256_extractf128_ps(u3, 1));
#else
                for (uint32_t nn = 0; nn < 8u; ++nn) {
                    const float sbn = sb[nn];
                    float * out = buf[cn + nn] + mr;
                    out[0] = float(blk[0  + nn]) * (sa0 * sbn);
                    out[1] = float(blk[8  + nn]) * (sa1 * sbn);
                    out[2] = float(blk[16 + nn]) * (sa2 * sbn);
                    out[3] = float(blk[24 + nn]) * (sa3 * sbn);
                }
#endif
            }
        }

        const uint32_t n_base = tn * 64u;
        for (uint32_t nl = 0; nl < 64u; ++nl) {
            float * dptr = dst + (size_t)(n_base + nl) * M + m_base;
#if defined(__AVX2__)
            if (use_nt) {
                for (uint32_t k = 0; k < tm_core; k += 8u) {
                    _mm256_stream_ps(dptr + k, _mm256_load_ps(buf[nl] + k));
                }
            } else {
                std::memcpy(dptr, buf[nl], (size_t) tm_core * sizeof(float));
            }
#else
            std::memcpy(dptr, buf[nl], (size_t) tm_core * sizeof(float));
#endif
        }
    }
#if defined(__AVX2__)
    if (use_nt) {
        _mm_sfence();
    }
#endif
}

struct npu_job {
    uint64_t job_id  = 0;
    uint64_t prep_wait_id = 0;
    int      slot    = 0;
    int      b_slot  = 0;
    uint32_t M_npu   = 0;
    uint32_t N_npu   = 0;
    uint32_t K       = 0;
    uint32_t tm_core = 64;
    uint64_t weight_key = 0;
    bool     a_cached = false;
    bool     cpu_unpack = false;
    void *   vk_a    = nullptr;
    void *   vk_b    = nullptr;
    void *   vk_c    = nullptr;
    const float * scale_a = nullptr;
    const float * scale_b = nullptr;
    std::string name;
};

struct npu_cached_a {
    xrt::bo  bo;
    size_t   offset = 0;
    uint32_t M = 0;
    uint32_t K = 0;
};

static int alloc_amdgpu_bookkeep_dmabuf(size_t size, bool uswc) {
    const char * dev_path = std::getenv("GGML_DMABUF_AMDGPU_DEVICE");
    if (!dev_path || !*dev_path) dev_path = "/dev/dri/renderD128";
    const int drm_fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (drm_fd < 0) return -1;

    const char * numa_env = std::getenv("GGML_VK_NUMA_NODE");
    const int numa_node = (numa_env && *numa_env) ? std::atoi(numa_env) : -1;
    bool numa_bound = false;
    if (numa_node >= 0 && numa_node < 64) {
        unsigned long mask = 1UL << numa_node;
        numa_bound = (syscall(SYS_set_mempolicy, MPOL_BIND, &mask, sizeof(mask) * 8) == 0);
    }

    union drm_amdgpu_gem_create p = {};
    p.in.bo_size      = (size + 4095ull) & ~4095ull;
    p.in.alignment    = 4096;
    p.in.domains      = AMDGPU_GEM_DOMAIN_GTT;
    p.in.domain_flags = AMDGPU_GEM_CREATE_EXPLICIT_SYNC | AMDGPU_GEM_CREATE_BOOKKEEP_SYNC |
                        (uswc ? AMDGPU_GEM_CREATE_CPU_GTT_USWC : 0ULL);
    const int gem_rc = ioctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &p);
    if (numa_bound) {
        syscall(SYS_set_mempolicy, MPOL_DEFAULT, nullptr, 0);
    }
    if (gem_rc < 0) {
        close(drm_fd);
        return -1;
    }

    struct drm_prime_handle pr = {};
    pr.handle = p.out.handle;
    pr.flags  = DRM_CLOEXEC | DRM_RDWR;
    if (ioctl(drm_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &pr) < 0) {
        close(drm_fd);
        return -1;
    }
    close(drm_fd);
    return pr.fd;
}

static bool probe_bookkeep_iova_support() {
    const int fd = alloc_amdgpu_bookkeep_dmabuf(4096, true);
    if (fd < 0) return false;

    struct xdna_get_bo_info {
        uint64_t ext;
        uint64_t ext_flags;
        uint32_t handle;
        uint32_t pad;
        uint64_t map_offset;
        uint64_t vaddr;
        uint64_t xdna_addr;
    };
    constexpr unsigned long kIoctlGetBoInfo = _IOWR(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 4, struct xdna_get_bo_info);

    bool ok = false;
    const int xfd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC);
    if (xfd >= 0) {
        struct drm_prime_handle imp = {};
        imp.fd = fd;
        if (ioctl(xfd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &imp) == 0) {
            struct xdna_get_bo_info bi = {};
            bi.handle = imp.handle;
            if (ioctl(xfd, kIoctlGetBoInfo, &bi) == 0 && bi.xdna_addr != ~0ULL) {
                ok = true;
            }
        }
        close(xfd);
    }
    close(fd);
    return ok;
}

struct npu_int8_engine {
    bool initialized = false;
    bool ok = false;
    bool debug = false;
    bool profile = false;
    bool enable_q8 = true;
    bool enable_kquant = true;
    bool zerocopy = false;
    bool a_pool_subbo_ok = true;
    uint32_t min_n = 1024;
    uint32_t min_m = 1024;
    uint32_t min_k = 1024;
    uint64_t min_flops = 24'000'000'000ULL;
    bool enable_m_tail = false;
    int override_ratio = 0;

    std::mutex init_mutex;
    std::mutex a_cache_mutex;
    xrt::device device;
    xrt::hw_context hw_ctx;
    xrt::kernel kernel;
    xrt::bo bo_inst;
    uint32_t inst_bytes = 0;
    xrt::bo bo_a;
    xrt::bo bo_b;
    xrt::bo bo_c;
    xrt::bo bo_p;
    xrt::bo a_pool_bo;
    uint8_t * a_pool_map = nullptr;
    size_t    a_pool_used = 0;
    void * map_a = nullptr;
    void * map_b = nullptr;
    void * map_c = nullptr;
    uint32_t * map_p = nullptr;
    std::unordered_map<uint64_t, npu_cached_a> a_cache;

    // Zero-copy shared AMDGPU BOOKKEEP_SYNC|USWC DMA-BUF state
    int fd_a_pool = -1;
    int fd_a_slot[kNumSlots] = { -1, -1 };
    int fd_b_slot[kNumSlots] = { -1, -1 };
    int fd_c_slot[kNumSlots] = { -1, -1 };
    xrt::bo bo_a_slot[kNumSlots];
    xrt::bo bo_b_slot[kNumSlots];
    xrt::bo bo_c_slot[kNumSlots];
    xrt::bo bo_p_slot[kNumSlots];
    uint32_t * map_p_slot[kNumSlots] = { nullptr, nullptr };

    // Vulkan timeline semaphore bridge
    VkDevice vk_dev = VK_NULL_HANDLE;
    VkSemaphore prep_sem = VK_NULL_HANDLE;
    VkSemaphore done_sem = VK_NULL_HANDLE;
    PFN_vkWaitSemaphores   pfn_wait_sem   = nullptr;
    PFN_vkSignalSemaphore  pfn_signal_sem = nullptr;

    // Background worker thread
    std::mutex q_mutex;
    std::condition_variable q_cv;
    std::condition_variable q_done_cv;
    std::deque<npu_job> queue;
    bool stop_worker = false;
    bool worker_busy = false;
    std::thread worker;
    int prof_count = 0;

    static std::vector<uint8_t> read_file(const std::string & path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return {};
        const size_t sz = (size_t) f.tellg();
        f.seekg(0);
        std::vector<uint8_t> data(sz);
        if (!f.read(reinterpret_cast<char *>(data.data()), (std::streamsize) sz)) return {};
        return data;
    }

    void worker_loop() {
        for (;;) {
            npu_job job;
            {
                std::unique_lock<std::mutex> lock(q_mutex);
                q_cv.wait(lock, [&] { return stop_worker || !queue.empty(); });
                if (stop_worker && queue.empty()) {
                    return;
                }
                job = std::move(queue.front());
                queue.pop_front();
                worker_busy = true;
            }

            const int idx_now = prof_count++;
            const bool do_prof = profile && (idx_now < 8 || (idx_now >= 80 && idx_now < 86));
            // 1. Wait for GPU Cmdbuf 1 (pack_a + pack_b) to finish writing vk_a & vk_b
            const uint64_t wait_val = job.prep_wait_id ? job.prep_wait_id : job.job_id;
            VkSemaphoreWaitInfo wi{};
            wi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores    = &prep_sem;
            wi.pValues        = &wait_val;
            const VkResult wr = pfn_wait_sem(vk_dev, &wi, 10'000'000'000ULL);
            const int64_t t_woke = do_prof ? ggml_time_us() : 0;

            if (wr == VK_SUCCESS) {
                if (zerocopy) {
                    const int s = job.slot;
                    const int bs = job.b_slot;
                    xrt::bo * run_bo_a = &bo_a_slot[s];
                    if (job.weight_key != 0) {
                        std::lock_guard<std::mutex> alock(a_cache_mutex);
                        auto it = a_cache.find(job.weight_key);
                        if (it != a_cache.end() && it->second.M == job.M_npu && it->second.K == job.K) {
                            run_bo_a = &it->second.bo;
                        }
                    }

                    uint32_t * mp = map_p_slot[s];
                    std::memset(mp, 0, 64);
                    mp[0] = job.M_npu;
                    mp[1] = job.N_npu;
                    mp[2] = job.K;
                    mp[3] = 0u;
                    mp[4] = job.tm_core;
                    bo_p_slot[s].sync(XCL_BO_SYNC_BO_TO_DEVICE, 64, 0);
                    const int64_t t_cpin = do_prof ? ggml_time_us() : 0;

                    try {
                        auto run = kernel(3u, bo_inst, inst_bytes, *run_bo_a, bo_b_slot[bs], bo_c_slot[s], bo_p_slot[s]);
                        auto st = run.wait(std::chrono::seconds(10));
                        if (st != ERT_CMD_STATE_COMPLETED) {
                            GGML_LOG_ERROR("VK_NPU_INT8(ZC): job %llu NPU state=%d\n",
                                           (unsigned long long) job.job_id, (int) st);
                        }
                    } catch (const std::exception & e) {
                        GGML_LOG_ERROR("VK_NPU_INT8(ZC): job %llu exception: %s\n",
                                       (unsigned long long) job.job_id, e.what());
                    }
                    const int64_t t_npu = do_prof ? ggml_time_us() : 0;

                    if (do_prof) {
                        GGML_LOG_INFO("VK_NPU_WORKER_ZC[%d] %s (%ux%ux%u cached=%d): prep=%.2fms | npu=%.2fms | tot=%.2fms\n",
                                      idx_now, job.name.c_str(), job.M_npu, job.N_npu, job.K, (int) job.a_cached,
                                      (t_cpin - t_woke) / 1000.0,
                                      (t_npu - t_cpin) / 1000.0,
                                      (t_npu - t_woke) / 1000.0);
                    }
                } else {
                const size_t a_bytes = (size_t) job.M_npu * job.K;
                const size_t b_bytes = (size_t) job.N_npu * job.K;
                const size_t c_bytes = (size_t) job.M_npu * job.N_npu * sizeof(int32_t);

                // 2. Prepare A_i8 (cached in pre-allocated XRT pool or standalone BO!) and copy B_i8 + params
                xrt::bo * run_bo_a = &bo_a;
                if (job.weight_key != 0) {
                    auto it = a_cache.find(job.weight_key);
                    if (it != a_cache.end() && it->second.M == job.M_npu && it->second.K == job.K) {
                        run_bo_a = &it->second.bo;
                    } else {
                        npu_cached_a ca;
                        ca.M = job.M_npu;
                        ca.K = job.K;
                        bool cached_ok = false;
                        if (a_pool_subbo_ok && a_pool_map && a_pool_used + a_bytes <= kPoolABytes) {
                            try {
                                const size_t off = a_pool_used;
                                ca.bo = xrt::bo(a_pool_bo, a_bytes, off);
                                parallel_memcpy(a_pool_map + off, job.vk_a, a_bytes);
                                ca.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, a_bytes, 0);
                                a_pool_used += (a_bytes + 4095ull) & ~4095ull;
                                cached_ok = true;
                            } catch (const std::exception & e) {
                                GGML_LOG_INFO("VK_NPU_INT8: sub-BO unsupported (%s), falling back to per-weight BOs\n", e.what());
                                a_pool_subbo_ok = false;
                            }
                        }
                        if (!cached_ok) {
                            ca.bo = xrt::bo(device, a_bytes, xrt::bo::flags::host_only, kernel.group_id(3));
                            parallel_memcpy(ca.bo.map<void *>(), job.vk_a, a_bytes);
                            ca.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, a_bytes, 0);
                        }
                        auto res = a_cache.emplace(job.weight_key, std::move(ca));
                        if (!res.second) res.first->second = std::move(ca);
                        run_bo_a = &res.first->second.bo;
                    }
                } else {
                    parallel_memcpy(map_a, job.vk_a, a_bytes);
                    bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE, a_bytes, 0);
                }

                parallel_memcpy(map_b, job.vk_b, b_bytes);
                std::memset(map_p, 0, 64);
                map_p[0] = job.M_npu;
                map_p[1] = job.N_npu;
                map_p[2] = job.K;
                map_p[3] = 0u;
                map_p[4] = job.tm_core;
                bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE, b_bytes, 0);
                bo_p.sync(XCL_BO_SYNC_BO_TO_DEVICE, 64, 0);
                const int64_t t_cpin = do_prof ? ggml_time_us() : 0;

                // 3. Execute 16-core XDNA1 INT8 GEMM (concurrently with GPU Cmdbuf 2!)
                try {
                    auto run = kernel(3u, bo_inst, inst_bytes, *run_bo_a, bo_b, bo_c, bo_p);
                    auto st = run.wait(std::chrono::seconds(10));
                    if (st != ERT_CMD_STATE_COMPLETED) {
                        GGML_LOG_ERROR("VK_NPU_INT8: job %llu NPU state=%d\n",
                                       (unsigned long long) job.job_id, (int) st);
                    }
                } catch (const std::exception & e) {
                    GGML_LOG_ERROR("VK_NPU_INT8: job %llu exception: %s\n",
                                   (unsigned long long) job.job_id, e.what());
                }
                const int64_t t_npu = do_prof ? ggml_time_us() : 0;

                // 4. Sync C_i32 and either unpack directly to row-major FP32 (while GPU finishes Cmdbuf 2!)
                //    or copy raw C_i32 for GPU shader unpack
                bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_bytes, 0);
                const int64_t t_syncout = do_prof ? ggml_time_us() : 0;
                if (job.cpu_unpack && job.scale_a && job.scale_b) {
                    parallel_unpack_c_f32(
                        static_cast<const int32_t *>(map_c),
                        static_cast<float *>(job.vk_c),
                        job.scale_a, job.scale_b,
                        job.M_npu, job.N_npu, job.tm_core);
                } else {
                    parallel_memcpy(job.vk_c, map_c, c_bytes);
                }
                const int64_t t_cpout = do_prof ? ggml_time_us() : 0;

                if (do_prof) {
                    GGML_LOG_INFO("VK_NPU_WORKER[%d] %s (%ux%ux%u cached=%d cpu_unp=%d): cpin=%.2fms | npu=%.2fms | syncout=%.2fms | out=%.2fms | tot=%.2fms\n",
                                  idx_now, job.name.c_str(), job.M_npu, job.N_npu, job.K, (int) job.a_cached, (int) job.cpu_unpack,
                                  (t_cpin - t_woke) / 1000.0,
                                  (t_npu - t_cpin) / 1000.0,
                                  (t_syncout - t_npu) / 1000.0,
                                  (t_cpout - t_syncout) / 1000.0,
                                  (t_cpout - t_woke) / 1000.0);
                }
                }
            } else {
                GGML_LOG_ERROR("VK_NPU_INT8: vkWaitSemaphores failed (%d) for job %llu\n",
                               (int) wr, (unsigned long long) job.job_id);
            }

            // 5. Signal Vulkan timeline semaphore so GPU Cmdbuf 3 (unpack_c) can proceed!
            VkSemaphoreSignalInfo si{};
            si.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            si.semaphore = done_sem;
            si.value     = job.job_id;
            pfn_signal_sem(vk_dev, &si);

            {
                std::lock_guard<std::mutex> lock(q_mutex);
                worker_busy = false;
                if (queue.empty()) {
                    q_done_cv.notify_all();
                }
            }
        }
    }

    bool init_locked() {
        if (initialized) {
            return ok;
        }
        initialized = true;

        const char * env = std::getenv("GGML_VK_NPU_INT8");
        if (!env || !*env || std::strcmp(env, "0") == 0) {
            return false;
        }
        if (const char * dbg = std::getenv("GGML_VK_NPU_INT8_DEBUG")) {
            debug = *dbg && std::strcmp(dbg, "0") != 0;
        }
        if (const char * prf = std::getenv("GGML_VK_NPU_INT8_PROFILE")) {
            profile = *prf && std::strcmp(prf, "0") != 0;
        }
        if (const char * q8 = std::getenv("GGML_VK_NPU_INT8_Q8")) {
            enable_q8 = (*q8 && std::strcmp(q8, "0") != 0);
        }
        if (const char * kq = std::getenv("GGML_VK_NPU_INT8_KQUANT")) {
            enable_kquant = (*kq && std::strcmp(kq, "0") != 0);
        }
        if (const char * mn = std::getenv("GGML_VK_NPU_INT8_MIN_N")) {
            const int v = std::atoi(mn);
            if (v >= 256) min_n = (uint32_t) v;
        }
        if (const char * mm = std::getenv("GGML_VK_NPU_INT8_MIN_M")) {
            const int v = std::atoi(mm);
            if (v >= 256) min_m = (uint32_t) v;
        }
        if (const char * mk = std::getenv("GGML_VK_NPU_INT8_MIN_K")) {
            const int v = std::atoi(mk);
            if (v >= 256) min_k = (uint32_t) v;
        }
        if (const char * mf = std::getenv("GGML_VK_NPU_INT8_MIN_GFLOP")) {
            const int v = std::atoi(mf);
            if (v >= 1) min_flops = (uint64_t) v * 1'000'000'000ULL;
        }
        if (const char * mt = std::getenv("GGML_VK_NPU_INT8_M_TAIL")) {
            enable_m_tail = (*mt && std::strcmp(mt, "0") != 0);
        }
        if (const char * r = std::getenv("GGML_VK_NPU_INT8_RATIO")) {
            const int v = std::atoi(r);
            if (v >= 1 && v <= 95) override_ratio = v;
        }

        const char * dir_env = std::getenv("GGML_VK_NPU_INT8_DIR");
        std::string dir = (dir_env && *dir_env)
            ? std::string(dir_env)
            : std::string("/home/phh/ML/llama.cpp-npu/npu-int8");

        auto inst = read_file(dir + "/npu_int8_gemm.bin");
        if (inst.empty()) {
            GGML_LOG_ERROR("VK_NPU_INT8: cannot read %s/npu_int8_gemm.bin\n", dir.c_str());
            return false;
        }

        try {
            device = xrt::device(0);
            xrt::xclbin xclbin(dir + "/npu_int8_gemm.xclbin");
            auto uuid = device.register_xclbin(xclbin);
            hw_ctx = xrt::hw_context(device, uuid);
            kernel = xrt::kernel(hw_ctx, "int8_gemm");

            inst_bytes = (uint32_t) inst.size();
            bo_inst = xrt::bo(device, inst_bytes, XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
            std::memcpy(bo_inst.map<void *>(), inst.data(), inst_bytes);
            bo_inst.sync(XCL_BO_SYNC_BO_TO_DEVICE);

            const char * zc_env = std::getenv("GGML_VK_NPU_INT8_ZC");
            const bool want_zc = (!zc_env || !*zc_env || std::strcmp(zc_env, "0") != 0);
            if (want_zc && probe_bookkeep_iova_support()) {
                bool zc_ok = true;
                fd_a_pool = alloc_amdgpu_bookkeep_dmabuf(kPoolABytes, true);
                if (fd_a_pool < 0) zc_ok = false;
                for (int s = 0; s < kNumSlots && zc_ok; ++s) {
                    fd_a_slot[s] = alloc_amdgpu_bookkeep_dmabuf(kSizeA, true);
                    fd_b_slot[s] = alloc_amdgpu_bookkeep_dmabuf(kSizeB, true);
                    fd_c_slot[s] = alloc_amdgpu_bookkeep_dmabuf(kSizeC, true);
                    if (fd_a_slot[s] < 0 || fd_b_slot[s] < 0 || fd_c_slot[s] < 0) zc_ok = false;
                }
                if (zc_ok) {
                    try {
                        a_pool_bo = xrt::bo(device, fd_a_pool);
                        a_pool_used = 0;
                        for (int s = 0; s < kNumSlots; ++s) {
                            bo_a_slot[s] = xrt::bo(device, fd_a_slot[s]);
                            bo_b_slot[s] = xrt::bo(device, fd_b_slot[s]);
                            bo_c_slot[s] = xrt::bo(device, fd_c_slot[s]);
                            bo_p_slot[s] = xrt::bo(device, kSizeP, xrt::bo::flags::host_only, kernel.group_id(6));
                            map_p_slot[s] = bo_p_slot[s].map<uint32_t *>();
                            std::memset(map_p_slot[s], 0, kSizeP);
                        }
                        zerocopy = true;
                    } catch (const std::exception & e) {
                        GGML_LOG_WARN("VK_NPU_INT8: zero-copy XRT import failed (%s), falling back to host_only\n", e.what());
                        a_pool_bo = {};
                        for (int s = 0; s < kNumSlots; ++s) {
                            bo_a_slot[s] = {}; bo_b_slot[s] = {}; bo_c_slot[s] = {}; bo_p_slot[s] = {};
                            map_p_slot[s] = nullptr;
                        }
                        zc_ok = false;
                    }
                }
                if (!zc_ok) {
                    if (fd_a_pool >= 0) { close(fd_a_pool); fd_a_pool = -1; }
                    for (int s = 0; s < kNumSlots; ++s) {
                        if (fd_a_slot[s] >= 0) { close(fd_a_slot[s]); fd_a_slot[s] = -1; }
                        if (fd_b_slot[s] >= 0) { close(fd_b_slot[s]); fd_b_slot[s] = -1; }
                        if (fd_c_slot[s] >= 0) { close(fd_c_slot[s]); fd_c_slot[s] = -1; }
                    }
                }
            }

            if (!zerocopy) {
                bo_a = xrt::bo(device, kSizeA, xrt::bo::flags::host_only, kernel.group_id(3));
                bo_b = xrt::bo(device, kSizeB, xrt::bo::flags::host_only, kernel.group_id(4));
                bo_c = xrt::bo(device, kSizeC, xrt::bo::flags::host_only, kernel.group_id(5));
                bo_p = xrt::bo(device, kSizeP, xrt::bo::flags::host_only, kernel.group_id(6));
                map_a = bo_a.map<void *>();
                map_b = bo_b.map<void *>();
                map_c = bo_c.map<void *>();
                map_p = bo_p.map<uint32_t *>();
                // Pre-fault pages once at init to avoid ~75ms page-fault stall on layer 0
                std::memset(map_a, 0, kSizeA);
                std::memset(map_b, 0, kSizeB);
                std::memset(map_c, 0, kSizeC);
                std::memset(map_p, 0, kSizeP);

                // Pre-allocate A_i8 weight cache pool (eliminates per-layer BO create + page-fault stall!)
                const char * ca_env = std::getenv("GGML_VK_NPU_INT8_CACHE_A");
                if (!ca_env || !*ca_env || std::strcmp(ca_env, "0") != 0) {
                    a_pool_bo = xrt::bo(device, kPoolABytes, xrt::bo::flags::host_only, kernel.group_id(3));
                    a_pool_map = a_pool_bo.map<uint8_t *>();
                    a_pool_used = 0;
                    // Touch 1 byte per 4KB page in parallel to pre-fault fast (~30ms once at init)
                    #pragma omp parallel for num_threads(8) schedule(static)
                    for (size_t off = 0; off < kPoolABytes; off += 4096) {
                        a_pool_map[off] = 0;
                    }
                }
            }

            ok = true;
            GGML_LOG_INFO("VK_NPU_INT8: initialized 16-core XDNA1 %s worker from %s (min_n=%u, q8=%d, kquant=%d, ratio=%d)\n",
                          zerocopy ? "ZERO-COPY BOOKKEEP_SYNC|USWC (IOVA)" : "host_only timeline-sem",
                          dir.c_str(), min_n, (int) enable_q8, (int) enable_kquant, override_ratio);
            return true;
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("VK_NPU_INT8: init failed: %s\n", e.what());
            ok = false;
            return false;
        }
    }

    void stop_worker_locked() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(q_mutex);
                stop_worker = true;
            }
            q_cv.notify_all();
            worker.join();
            stop_worker = false;
        }
        vk_dev = VK_NULL_HANDLE;
        prep_sem = VK_NULL_HANDLE;
        done_sem = VK_NULL_HANDLE;
    }

    ~npu_int8_engine() {
        std::lock_guard<std::mutex> lock(init_mutex);
        stop_worker_locked();
        a_cache.clear();
        a_pool_bo = {};
        for (int s = 0; s < kNumSlots; ++s) {
            bo_a_slot[s] = {}; bo_b_slot[s] = {}; bo_c_slot[s] = {}; bo_p_slot[s] = {};
            if (fd_a_slot[s] >= 0) { close(fd_a_slot[s]); fd_a_slot[s] = -1; }
            if (fd_b_slot[s] >= 0) { close(fd_b_slot[s]); fd_b_slot[s] = -1; }
            if (fd_c_slot[s] >= 0) { close(fd_c_slot[s]); fd_c_slot[s] = -1; }
        }
        if (fd_a_pool >= 0) { close(fd_a_pool); fd_a_pool = -1; }
        bo_a = {}; bo_b = {}; bo_c = {}; bo_p = {}; bo_inst = {};
        kernel = {}; hw_ctx = {}; device = {};
    }
};

static npu_int8_engine & get_engine() {
    static npu_int8_engine eng;
    return eng;
}

static uint32_t choose_tm_core(uint32_t K) {
    if (K <= 2048) return 64;
    if (K <= 4096) return 32;
    return 16;
}

} // namespace

bool ggml_vk_npu_int8_enabled() {
    auto & eng = get_engine();
    if (eng.initialized) return eng.ok;
    std::lock_guard<std::mutex> lock(eng.init_mutex);
    return eng.init_locked();
}

void ggml_vk_npu_int8_get_caps(ggml_vk_npu_int8_caps * out) {
    if (!out) return;
    auto & eng = get_engine();
    out->num_slots   = kNumSlots;
    out->size_a      = kSizeA;
    out->size_b      = kSizeB;
    out->size_c      = kSizeC;
    out->zerocopy    = eng.zerocopy;
    out->fd_a_pool   = eng.fd_a_pool;
    out->size_a_pool = eng.zerocopy ? kPoolABytes : 0;
    for (int s = 0; s < kNumSlots; ++s) {
        out->fd_a[s] = eng.fd_a_slot[s];
        out->fd_b[s] = eng.fd_b_slot[s];
        out->fd_c[s] = eng.fd_c_slot[s];
    }
}

bool ggml_vk_npu_int8_alloc_a_slot(
    uint64_t weight_key,
    uint32_t M_npu,
    uint32_t K,
    size_t * out_offset,
    bool   * out_hit) {
    auto & eng = get_engine();
    if (!eng.zerocopy || weight_key == 0) return false;
    const size_t a_bytes = (size_t) M_npu * K;
    std::lock_guard<std::mutex> alock(eng.a_cache_mutex);
    auto it = eng.a_cache.find(weight_key);
    if (it != eng.a_cache.end() && it->second.M == M_npu && it->second.K == K) {
        if (out_offset) *out_offset = it->second.offset;
        if (out_hit)    *out_hit    = true;
        return true;
    }
    if (eng.a_pool_used + a_bytes > kPoolABytes) {
        return false;
    }
    try {
        const size_t off = eng.a_pool_used;
        npu_cached_a ca;
        ca.bo     = xrt::bo(eng.a_pool_bo, a_bytes, off);
        ca.offset = off;
        ca.M      = M_npu;
        ca.K      = K;
        eng.a_pool_used += (a_bytes + 4095ull) & ~4095ull;
        auto res = eng.a_cache.emplace(weight_key, std::move(ca));
        if (!res.second) res.first->second = std::move(ca);
        if (out_offset) *out_offset = off;
        if (out_hit)    *out_hit    = false;
        return true;
    } catch (const std::exception & e) {
        GGML_LOG_WARN("VK_NPU_INT8(ZC): a_pool sub-BO failed (%s)\n", e.what());
        return false;
    }
}

bool ggml_vk_npu_int8_attach_vulkan(VkDevice device, VkSemaphore prep_tl_sem, VkSemaphore done_tl_sem) {
    auto & eng = get_engine();
    std::lock_guard<std::mutex> lock(eng.init_mutex);
    if (!eng.init_locked()) return false;
    if (eng.vk_dev == device && eng.worker.joinable()) return true;
    eng.stop_worker_locked();

    eng.pfn_wait_sem   = reinterpret_cast<PFN_vkWaitSemaphores>(vkGetDeviceProcAddr(device, "vkWaitSemaphores"));
    eng.pfn_signal_sem = reinterpret_cast<PFN_vkSignalSemaphore>(vkGetDeviceProcAddr(device, "vkSignalSemaphore"));
    if (!eng.pfn_wait_sem || !eng.pfn_signal_sem) {
        eng.pfn_wait_sem   = reinterpret_cast<PFN_vkWaitSemaphores>(vkGetDeviceProcAddr(device, "vkWaitSemaphoresKHR"));
        eng.pfn_signal_sem = reinterpret_cast<PFN_vkSignalSemaphore>(vkGetDeviceProcAddr(device, "vkSignalSemaphoreKHR"));
    }
    if (!eng.pfn_wait_sem || !eng.pfn_signal_sem) {
        GGML_LOG_ERROR("VK_NPU_INT8: vkWaitSemaphores/vkSignalSemaphore unavailable\n");
        return false;
    }
    eng.vk_dev   = device;
    eng.prep_sem = prep_tl_sem;
    eng.done_sem = done_tl_sem;
    eng.stop_worker = false;
    eng.worker = std::thread([&eng] { eng.worker_loop(); });
    return true;
}

void ggml_vk_npu_int8_detach_vulkan() {
    auto & eng = get_engine();
    if (!eng.initialized) return;
    std::lock_guard<std::mutex> lock(eng.init_mutex);
    eng.stop_worker_locked();
}

bool ggml_vk_npu_int8_plan(
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * dst,
    uint32_t * out_m_npu,
    uint32_t * out_n_npu,
    uint32_t * out_tm_core) {
    if (!ggml_vk_npu_int8_enabled()) return false;
    auto & eng = get_engine();

    const bool is_kquant = (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
                            src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_IQ4_XS);
    if (src0->type != GGML_TYPE_D4_INT8 &&
        !(eng.enable_q8 && src0->type == GGML_TYPE_Q8_0) &&
        !(eng.enable_kquant && is_kquant)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;

    const uint64_t K = (uint64_t) src0->ne[0];
    const uint64_t M = (uint64_t) src0->ne[1];
    const uint64_t N = (uint64_t) src1->ne[1];

    if (N < eng.min_n || K < eng.min_k || K > 8192 || M < eng.min_m) return false;
    if ((src0->type == GGML_TYPE_D4_INT8 || is_kquant) && (K % 256) != 0) return false;
    if (src0->type == GGML_TYPE_Q8_0 && (K % 128) != 0) return false;

    const uint32_t tm_core = choose_tm_core((uint32_t) K);
    const uint32_t m_strip = 4u * tm_core;
    const uint32_t M_npu   = (uint32_t) ((M / m_strip) * m_strip);
    if (M_npu < m_strip || M_npu > 16384) return false;
    if (M_npu != M && (!eng.enable_m_tail || (M - M_npu) > 16u)) return false;

    const uint64_t flops = 2ull * M_npu * N * K;
    if (flops < eng.min_flops) return false;

    int ratio_pct = eng.override_ratio;
    if (ratio_pct <= 0) {
        if (eng.zerocopy) {
            if (src0->type == GGML_TYPE_D4_INT8) {
                if (K == 2048) {
                    ratio_pct = 30; // linear_attn_qkvz & Qcur_full (warm D4 GPU ~6.5-7 TFLOPS vs NPU 5 TOPS)
                } else if (K == 4096) {
                    ratio_pct = 28; // attn_out / ssm_out
                } else {
                    ratio_pct = 28;
                }
            } else if (is_kquant) {
                if (K == 2048) {
                    ratio_pct = 48; // attn_qkv_gate Q4_K/Q5_K/Q6_K/IQ4_XS (GPU ~5.3 TFLOPS vs NPU 5.1 TOPS)
                } else if (K == 4096) {
                    ratio_pct = 36; // ssm_out Q4_K/Q5_K/Q6_K/IQ4_XS (GPU ~5.8 TFLOPS vs NPU 3.5 TOPS)
                } else {
                    ratio_pct = 40;
                }
            } else {
                if (K == 2048 && M == 8192) {
                    ratio_pct = 58; // Qcur_full Q8_0: GPU 2.76 TFLOPS vs NPU 5.1 TOPS!
                } else if (K == 2048) {
                    ratio_pct = 46; // linear_attn_qkvz Q8_0: GPU 5.04 TFLOPS vs NPU 5.1 TOPS
                } else if (K == 4096) {
                    ratio_pct = 34; // attn_out / ssm_out Q8_0: GPU 5.82 TFLOPS vs NPU 3.5 TOPS
                } else {
                    ratio_pct = 40;
                }
            }
        } else {
            if (K == 2048) {
                ratio_pct = 36;
            } else if (K == 4096) {
                ratio_pct = 38;
            } else if (K == 8192) {
                ratio_pct = 36;
            } else {
                ratio_pct = 34;
            }
        }
    }

    const uint32_t n_strips = M_npu / m_strip;
    const uint32_t n_align  = (n_strips < 4u) ? 256u : 64u;
    uint32_t N_npu = (uint32_t) ((N * (uint64_t) ratio_pct / 100ull) / n_align * n_align);

    const uint32_t max_n_by_b = (uint32_t) (kSizeB / K / n_align * n_align);
    const uint32_t max_n_by_c = (uint32_t) (kSizeC / ((uint64_t) M_npu * 4ull) / n_align * n_align);
    N_npu = std::min({ N_npu, max_n_by_b, max_n_by_c });

    if ((uint64_t) M_npu * K > kSizeA) return false;
    if (N_npu < n_align || N <= N_npu + 128u) return false;

    *out_m_npu   = M_npu;
    *out_n_npu   = N_npu;
    *out_tm_core = tm_core;
    return true;
}

bool ggml_vk_npu_int8_enqueue(
    uint64_t job_id,
    int      slot,
    uint32_t M_npu,
    uint32_t N_npu,
    uint32_t K,
    uint32_t tm_core,
    uint64_t weight_key,
    bool     a_is_cached,
    bool     cpu_unpack_f32,
    void *   vk_a_ptr,
    void *   vk_b_ptr,
    void *   vk_c_ptr,
    const float * scale_a_ptr,
    const float * scale_b_ptr,
    const char * debug_name,
    int      b_slot,
    uint64_t prep_wait_id) {
    auto & eng = get_engine();
    if (!eng.ok || !eng.worker.joinable()) return false;
    npu_job j;
    j.job_id     = job_id;
    j.prep_wait_id = prep_wait_id ? prep_wait_id : job_id;
    j.slot       = slot;
    j.b_slot     = (b_slot >= 0) ? b_slot : slot;
    j.M_npu      = M_npu;
    j.N_npu      = N_npu;
    j.K          = K;
    j.tm_core    = tm_core;
    j.weight_key = weight_key;
    j.a_cached   = a_is_cached;
    j.cpu_unpack = cpu_unpack_f32;
    j.vk_a       = vk_a_ptr;
    j.vk_b       = vk_b_ptr;
    j.vk_c       = vk_c_ptr;
    j.scale_a    = scale_a_ptr;
    j.scale_b    = scale_b_ptr;
    j.name       = debug_name ? debug_name : "";
    {
        std::lock_guard<std::mutex> lock(eng.q_mutex);
        eng.queue.push_back(std::move(j));
    }
    eng.q_cv.notify_one();
    return true;
}

void ggml_vk_npu_int8_synchronize() {
    auto & eng = get_engine();
    if (!eng.initialized || !eng.ok) return;
    std::unique_lock<std::mutex> lock(eng.q_mutex);
    eng.q_done_cv.wait(lock, [&] { return eng.queue.empty() && !eng.worker_busy; });
}

bool ggml_vk_npu_int8_debug() {
    auto & eng = get_engine();
    return eng.initialized && eng.debug;
}

bool ggml_vk_npu_int8_profile() {
    auto & eng = get_engine();
    return eng.initialized && eng.profile;
}

#else

bool ggml_vk_npu_int8_enabled() { return false; }
void ggml_vk_npu_int8_get_caps(ggml_vk_npu_int8_caps *) {}
bool ggml_vk_npu_int8_alloc_a_slot(uint64_t, uint32_t, uint32_t, size_t *, bool *) { return false; }
bool ggml_vk_npu_int8_attach_vulkan(VkDevice, VkSemaphore, VkSemaphore) { return false; }
bool ggml_vk_npu_int8_plan(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, uint32_t *, uint32_t *, uint32_t *) { return false; }
bool ggml_vk_npu_int8_enqueue(uint64_t, int, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, bool, bool, void *, void *, void *, const float *, const float *, const char *, int, uint64_t) { return false; }
void ggml_vk_npu_int8_synchronize() {}
void ggml_vk_npu_int8_detach_vulkan() {}
bool ggml_vk_npu_int8_debug() { return false; }
bool ggml_vk_npu_int8_profile() { return false; }

#endif
