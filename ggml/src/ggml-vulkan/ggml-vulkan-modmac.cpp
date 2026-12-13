#include "ggml-vulkan-modmac.h"
#include "ggml-vulkan.h"
#include "ggml-impl.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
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
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

static const int16_t W1_T_0[16] = {
      93,   -3,   13,  -67,
     -27, -111,  -37,   55,
      67,   81,   -3,   13,
     113,   35,   45,  -85
};
static const int16_t W1_T_1[16] = {
     109,   13, -111,  -83,
     103,    1,   73,  -41,
    -103,  119,  115,    5,
     -55,  -77,   55,  -63
};
static const int8_t W2_T_LO[32] = {
    -44,  62,  13, -33,  88,  43,  84, -42,
     14, -84,  59,  33, 108,  15, -40,  15,
     40, -85,  14, -18, -50,  59,  54, -85,
     22,  14,  -6, -59, -11, 120, -34,  75
};

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0)  return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

static size_t align256(size_t b) { return (b + 255u) & ~size_t(255u); }

static void req(bool cond, const char * msg) {
    if (!cond) throw std::runtime_error(msg);
}

static void vkc(VkResult r) {
    if (r != VK_SUCCESS) throw std::runtime_error("VK-MODMAC Vulkan error " + std::to_string(int(r)));
}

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

struct vkm_buf {
    VkDevice       dev    = VK_NULL_HANDLE;
    VkBuffer       buf    = VK_NULL_HANDLE;
    VkDeviceMemory mem    = VK_NULL_HANDLE;
    size_t         bytes  = 0;
    void         * mapped = nullptr;

    ~vkm_buf() {
        if (!dev) return;
        if (mapped) vkUnmapMemory(dev, mem);
        if (buf) vkDestroyBuffer(dev, buf, nullptr);
        if (mem) vkFreeMemory(dev, mem, nullptr);
    }
};

struct vkm_layer {
    uint32_t gu_codec       = 1;
    uint32_t gu_exp_u32     = 0;
    uint32_t dn_w_u32_off   = 0;
    uint32_t meta_gu_sc_off = 0;
    uint32_t meta_gu_sL_off = 0;
    uint32_t meta_gu_sR_off = 0;
    uint32_t meta_dn_sc_off = 0;
    uint32_t meta_dn_sL_off = 0;
    uint32_t meta_dn_sR_off = 0;
    std::unique_ptr<vkm_buf> w_buf;
    std::unique_ptr<vkm_buf> meta_buf;
};

constexpr size_t DEDUP_BYTES  = 2048;
constexpr size_t X_GU_BYTES   = size_t(32) * 4 * 2048 * sizeof(float); // 1,048,576 B
constexpr size_t Y_GU_BYTES   = size_t(32) * 1024 * sizeof(float);     //   131,072 B
constexpr size_t X_DN_BYTES   = size_t(32) * 8 * 512 * sizeof(float);  //   524,288 B
constexpr size_t Y_DN_BYTES   = size_t(32) * 2048 * sizeof(float);     //   262,144 B
constexpr size_t DN_TMP_BYTES = size_t(32) * 2048 * sizeof(float);     //   262,144 B

struct vk_modmac_engine {
    std::mutex       mtx;
    bool             inited = false;
    bool             ready  = false;
    modmac_header    hdr{};
    VkPhysicalDevice phys   = VK_NULL_HANDLE;
    VkDevice         dev    = VK_NULL_HANDLE;

    // 6 pipelines: 0=dedup, 1=prep_gu, 2=gemv, 3=mid_swiglu, 4=post_dn, 5=reduce
    static constexpr int N_PIPE = 6;
    std::array<VkDescriptorSetLayout, N_PIPE> dsl{};
    std::array<VkPipelineLayout,      N_PIPE> pl{};
    std::array<VkPipeline,            N_PIPE> pipe{};
    VkDescriptorPool                          dpool = VK_NULL_HANDLE;

    // Static per-layer descriptor sets (written ONCE at init — zero runtime vkUpdateDescriptorSets!)
    std::vector<VkDescriptorSet> ds_gemv_gu;
    std::vector<VkDescriptorSet> ds_gemv_dn;
    std::vector<VkDescriptorSet> ds_mid;
    std::vector<VkDescriptorSet> ds_post;

    // Cached descriptor sets keyed by Vulkan0 VkBuffer handle (offsets are in push constants!)
    std::map<VkBuffer, VkDescriptorSet>                      cache_dedup;
    std::map<std::pair<VkBuffer, int>, VkDescriptorSet>      cache_prep;
    std::map<std::pair<VkBuffer, VkBuffer>, VkDescriptorSet> cache_reduce;

    std::unique_ptr<vkm_buf> cb_buf;      // 512 KB fp16 LUT in DEVICE_LOCAL VRAM
    std::unique_ptr<vkm_buf> scratch_buf; // 2.2 MB scratch + indirect commands in DEVICE_LOCAL VRAM
    size_t off_dedup  = 0;
    size_t off_x_gu   = 0;
    size_t off_y_gu   = 0;
    size_t off_x_dn   = 0;
    size_t off_y_dn   = 0;
    size_t off_dn_tmp = 0;

    std::vector<vkm_layer> layers;
    bool        profile = false;
    VkQueryPool qpool   = VK_NULL_HANDLE;
    uint32_t    prof_layer_cnt = 0;
    float       ts_period_ns   = 10.0f;

    std::unique_ptr<vkm_buf> alloc_buf(size_t bytes, VkBufferUsageFlags usage, bool prefer_vram, bool host_map) {
        auto r = std::make_unique<vkm_buf>();
        r->dev   = dev;
        r->bytes = bytes;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        vkc(vkCreateBuffer(dev, &bci, nullptr, &r->buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, r->buf, &mr);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);

        uint32_t chosen = UINT32_MAX;
        const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if (!(mr.memoryTypeBits & (1u << i))) continue;
            const auto fl = mp.memoryTypes[i].propertyFlags;
            if (host_map && (fl & hv) != hv) continue;
            const bool is_dl = (fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            if (is_dl == prefer_vram) { chosen = i; break; }
            if (chosen == UINT32_MAX) chosen = i;
        }
        req(chosen != UINT32_MAX, "no suitable Vulkan memory type");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, chosen};
        vkc(vkAllocateMemory(dev, &mai, nullptr, &r->mem));
        vkc(vkBindBufferMemory(dev, r->buf, r->mem, 0));
        if (host_map) {
            vkc(vkMapMemory(dev, r->mem, 0, VK_WHOLE_SIZE, 0, &r->mapped));
        }
        return r;
    }

    void build_pipe(int idx, const std::string & path, uint32_t n_binds, uint32_t push_bytes) {
        std::vector<VkDescriptorSetLayoutBinding> binds(n_binds);
        for (uint32_t i = 0; i < n_binds; ++i) {
            binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, n_binds, binds.data()};
        vkc(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl[idx]));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl[idx], push_bytes ? 1u : 0u, push_bytes ? &pcr : nullptr};
        vkc(vkCreatePipelineLayout(dev, &plci, nullptr, &pl[idx]));

        std::ifstream f(path, std::ios::binary | std::ios::ate);
        req(bool(f) && f.tellg() > 0 && size_t(f.tellg()) % 4 == 0, ("cannot open SPIR-V: " + path).c_str());
        std::vector<uint32_t> code(size_t(f.tellg()) / 4);
        f.seekg(0);
        req(bool(f.read(reinterpret_cast<char *>(code.data()), code.size() * 4)), "cannot read SPIR-V");

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4, code.data()};
        VkShaderModule sm = VK_NULL_HANDLE;
        vkc(vkCreateShaderModule(dev, &smci, nullptr, &sm));
        VkComputePipelineCreateInfo cpci{
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr},
            pl[idx], VK_NULL_HANDLE, 0
        };
        const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe[idx]);
        vkDestroyShaderModule(dev, sm, nullptr);
        vkc(r);
    }

    void ensure_init(VkPhysicalDevice p, VkDevice d) {
        std::lock_guard<std::mutex> lock(mtx);
        if (inited) return;
        inited = true;
        phys = p;
        dev  = d;

        const char * bin_path = std::getenv("GGML_VK_MODMAC");
        if (!bin_path || !*bin_path) return;
        const char * pr_env = std::getenv("GGML_VK_MODMAC_PROFILE");
        profile = (pr_env && std::strcmp(pr_env, "1") == 0);
        if (profile) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(phys, &props);
            ts_period_ns = props.limits.timestampPeriod;
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 40 * 8, 0};
            vkc(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));
        }
        const char * sh_env = std::getenv("GGML_VK_MODMAC_SHADERS");
        const std::string sh_dir = (sh_env && *sh_env)
            ? std::string(sh_env)
            : std::string("/tmp/opencode/xdna1_modmac_vert/vk_shaders");

        try {
            const auto t0 = std::chrono::high_resolution_clock::now();

            // 1. Open and mmap weights file
            const int fd = open(bin_path, O_RDONLY);
            req(fd >= 0, "cannot open GGML_VK_MODMAC weights file");
            struct stat st{};
            req(fstat(fd, &st) == 0, "fstat failed");
            const size_t file_len = size_t(st.st_size);
            void * mp = mmap(nullptr, file_len, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            req(mp != MAP_FAILED, "mmap failed");
            const uint8_t * base = static_cast<const uint8_t *>(mp);

            std::memcpy(&hdr, base, sizeof(hdr));
            req(std::memcmp(hdr.magic, "MMAC", 4) == 0 && hdr.version == 1, "bad MMAC header");
            std::vector<modmac_layer_entry> ldir(hdr.n_layers);
            std::memcpy(ldir.data(), base + 64, hdr.n_layers * sizeof(modmac_layer_entry));

            // 2. Build 4 KB TAB_LO[256] + TAB_HI[256] table (loaded into CU LDS once per WG — 100% immune to L2 eviction!)
            cb_buf = alloc_buf(512 * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true);
            uint8_t * tb = static_cast<uint8_t *>(cb_buf->mapped);
            for (int i = 0; i < 256; ++i) {
                const int n0 = i & 15, n1 = i >> 4;
                for (int k = 0; k < 8; ++k) {
                    const int r = k & 3;
                    const int16_t * W = (k < 4) ? W1_T_0 : W1_T_1;
                    tb[i * 8 + k]           = uint8_t((W[r * 4 + 0] * n0 + W[r * 4 + 1] * n1) & 0xFF);
                    tb[(256 + i) * 8 + k]   = uint8_t((W[r * 4 + 2] * n0 + W[r * 4 + 3] * n1) & 0xFF);
                }
            }

            // 3. Allocate 2.2 MB scratch buffer in VRAM (with INDIRECT_BUFFER usage for vkCmdDispatchIndirect!)
            off_dedup  = 0;
            off_x_gu   = align256(off_dedup  + DEDUP_BYTES);
            off_y_gu   = align256(off_x_gu   + X_GU_BYTES);
            off_x_dn   = align256(off_y_gu   + Y_GU_BYTES);
            off_y_dn   = align256(off_x_dn   + X_DN_BYTES);
            off_dn_tmp = align256(off_y_dn   + Y_DN_BYTES);
            const size_t scratch_total = align256(off_dn_tmp + DN_TMP_BYTES);
            scratch_buf = alloc_buf(scratch_total, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, true, false);

            // 4. Pipelines & descriptor pool (static per-layer sets + cached dynamic buffer sets)
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096 * 6};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4096, 1, &dps};
            vkc(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

            build_pipe(0, sh_dir + "/vk_modmac_dedup.spv",      2, 12);
            build_pipe(1, sh_dir + "/vk_modmac_prep_gu.spv",    4, 16);
            build_pipe(2, sh_dir + "/vk_modmac_gemv.spv",       5, 20);
            build_pipe(3, sh_dir + "/vk_modmac_mid_swiglu.spv", 4, 12);
            build_pipe(4, sh_dir + "/vk_modmac_post_dn.spv",    4,  4);
            build_pipe(5, sh_dir + "/vk_modmac_reduce.spv",     4, 16);

            // 5. Load all 40 layers into GTT (ZERO repacking — direct memcpy per expert!)
            layers.resize(hdr.n_layers);
            const uint32_t n_exp = hdr.n_experts;
            size_t total_w_bytes = 0;

            for (uint32_t li = 0; li < hdr.n_layers; ++li) {
                const auto & ent = ldir[li];
                auto & lm = layers[li];
                lm.gu_codec = ent.gu_codec;
                const size_t gu_exp_bytes = (ent.gu_codec == 1) ? (4u * 32u * 3072u) : (4u * 64u * 2048u);
                const size_t dn_exp_bytes = 8u * 16u * 2048u; // 262,144 B (UN-PADDED!)
                lm.gu_exp_u32 = uint32_t(gu_exp_bytes / 4u);
                const size_t gu_wb = size_t(n_exp) * gu_exp_bytes;
                const size_t dn_wb = size_t(n_exp) * dn_exp_bytes;
                lm.dn_w_u32_off = uint32_t(gu_wb / 4u);
                total_w_bytes += gu_wb + dn_wb;

                lm.w_buf = alloc_buf(gu_wb + dn_wb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, true);

                const size_t b_gu_sc = size_t(n_exp) * 4 * 2048 * 2;
                const size_t b_gu_sL = size_t(n_exp) * 1024;
                const size_t b_gu_sR = size_t(n_exp) * 2048;
                const size_t b_dn_sc = size_t(n_exp) * 8 * 512 * 2;
                const size_t b_dn_sL = size_t(n_exp) * 2048;
                const size_t b_dn_sR = size_t(n_exp) * 512;

                size_t cur_off = 0;
                lm.meta_gu_sc_off = uint32_t(cur_off / 4); cur_off += b_gu_sc;
                lm.meta_gu_sL_off = uint32_t(cur_off / 4); cur_off += b_gu_sL;
                lm.meta_gu_sR_off = uint32_t(cur_off / 4); cur_off += b_gu_sR;
                lm.meta_dn_sc_off = uint32_t(cur_off / 4); cur_off += b_dn_sc;
                lm.meta_dn_sL_off = uint32_t(cur_off / 4); cur_off += b_dn_sL;
                lm.meta_dn_sR_off = uint32_t(cur_off / 4); cur_off += b_dn_sR;

                lm.meta_buf = alloc_buf(cur_off, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, true);
            }

            // Copy weights + metadata in parallel across CPU threads
            const unsigned n_thr = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            std::vector<std::thread> workers;
            workers.reserve(n_thr);
            for (unsigned t = 0; t < n_thr; ++t) {
                workers.emplace_back([&, t]() {
                    for (uint32_t li = t; li < hdr.n_layers; li += n_thr) {
                        const auto & ent = ldir[li];
                        auto & lm = layers[li];
                        const size_t gu_exp_bytes = size_t(lm.gu_exp_u32) * 4u;
                        const size_t dn_exp_bytes = 8u * 16u * 2048u;
                        const size_t gu_wb = size_t(n_exp) * gu_exp_bytes;
                        uint8_t * wdst = static_cast<uint8_t *>(lm.w_buf->mapped);
                        uint8_t * mdst = static_cast<uint8_t *>(lm.meta_buf->mapped);

                        for (uint32_t e = 0; e < n_exp; ++e) {
                            const uint8_t * gsrc = base + ent.gu_offset + size_t(e) * ent.gu_exp_stride;
                            std::memcpy(mdst + size_t(lm.meta_gu_sc_off) * 4 + size_t(e) * 4 * 2048 * 2, gsrc, 4 * 2048 * 2);
                            std::memcpy(mdst + size_t(lm.meta_gu_sL_off) * 4 + size_t(e) * 1024,         gsrc + 4 * 2048 * 2, 1024);
                            std::memcpy(mdst + size_t(lm.meta_gu_sR_off) * 4 + size_t(e) * 2048,         gsrc + 4 * 2048 * 2 + 1024, 2048);
                            std::memcpy(wdst + size_t(e) * gu_exp_bytes, gsrc + 4 * 2048 * 2 + 1024 + 2048, gu_exp_bytes);

                            const uint8_t * dsrc = base + ent.dn_offset + size_t(e) * ent.dn_exp_stride;
                            std::memcpy(mdst + size_t(lm.meta_dn_sc_off) * 4 + size_t(e) * 8 * 512 * 2,  dsrc, 8 * 512 * 2);
                            std::memcpy(mdst + size_t(lm.meta_dn_sL_off) * 4 + size_t(e) * 2048,         dsrc + 8 * 512 * 2, 2048);
                            std::memcpy(mdst + size_t(lm.meta_dn_sR_off) * 4 + size_t(e) * 512,          dsrc + 8 * 512 * 2 + 2048, 512);
                            std::memcpy(wdst + gu_wb + size_t(e) * dn_exp_bytes, dsrc + 8 * 512 * 2 + 2048 + 512, dn_exp_bytes);
                        }
                    }
                });
            }
            for (auto & w : workers) w.join();
            munmap(mp, file_len);

            // Pre-allocate and write static per-layer descriptor sets ONCE (never updated at runtime!)
            ds_gemv_gu.resize(hdr.n_layers);
            ds_gemv_dn.resize(hdr.n_layers);
            ds_mid.resize(hdr.n_layers);
            ds_post.resize(hdr.n_layers);
            for (uint32_t li = 0; li < hdr.n_layers; ++li) {
                const auto & lm = layers[li];
                ds_gemv_gu[li] = alloc_and_write_dset(2, {
                    {cb_buf->buf, 0, cb_buf->bytes},
                    {scratch_buf->buf, off_dedup, DEDUP_BYTES},
                    {lm.w_buf->buf, 0, lm.w_buf->bytes},
                    {scratch_buf->buf, off_x_gu, X_GU_BYTES},
                    {scratch_buf->buf, off_y_gu, Y_GU_BYTES},
                });
                ds_gemv_dn[li] = alloc_and_write_dset(2, {
                    {cb_buf->buf, 0, cb_buf->bytes},
                    {scratch_buf->buf, off_dedup, DEDUP_BYTES},
                    {lm.w_buf->buf, 0, lm.w_buf->bytes},
                    {scratch_buf->buf, off_x_dn, X_DN_BYTES},
                    {scratch_buf->buf, off_y_dn, Y_DN_BYTES},
                });
                ds_mid[li] = alloc_and_write_dset(3, {
                    {scratch_buf->buf, off_dedup, DEDUP_BYTES},
                    {lm.meta_buf->buf, 0, lm.meta_buf->bytes},
                    {scratch_buf->buf, off_y_gu, Y_GU_BYTES},
                    {scratch_buf->buf, off_x_dn, X_DN_BYTES},
                });
                ds_post[li] = alloc_and_write_dset(4, {
                    {scratch_buf->buf, off_dedup, DEDUP_BYTES},
                    {lm.meta_buf->buf, 0, lm.meta_buf->bytes},
                    {scratch_buf->buf, off_y_dn, Y_DN_BYTES},
                    {scratch_buf->buf, off_dn_tmp, DN_TMP_BYTES},
                });
            }

            ready = true;
            const double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
            GGML_LOG_INFO("Vulkan MOD-MAC: loaded %u layers (%.2f GB un-padded GTT + 2.7 MiB VRAM, init %.2fs)\n",
                hdr.n_layers, double(total_w_bytes) / 1e9, dt);
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("Vulkan MOD-MAC init failed: %s\n", e.what());
            ready = false;
        }
    }

    VkDescriptorSet alloc_and_write_dset(int p, const std::vector<VkDescriptorBufferInfo> & infos) {
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl[p]};
        vkc(vkAllocateDescriptorSets(dev, &dsai, &ds));
        std::vector<VkWriteDescriptorSet> ws(infos.size());
        for (size_t i = 0; i < infos.size(); ++i) {
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, uint32_t(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, uint32_t(ws.size()), ws.data(), 0, nullptr);
        return ds;
    }

    VkDescriptorSet get_dedup_dset(VkBuffer b_ids) {
        auto & ds = cache_dedup[b_ids];
        if (!ds) {
            ds = alloc_and_write_dset(0, {
                {b_ids, 0, VK_WHOLE_SIZE},
                {scratch_buf->buf, off_dedup, DEDUP_BYTES},
            });
        }
        return ds;
    }

    VkDescriptorSet get_prep_dset(VkBuffer b_cur, int il) {
        auto & ds = cache_prep[{b_cur, il}];
        if (!ds) {
            ds = alloc_and_write_dset(1, {
                {b_cur, 0, VK_WHOLE_SIZE},
                {scratch_buf->buf, off_dedup, DEDUP_BYTES},
                {layers[il].meta_buf->buf, 0, layers[il].meta_buf->bytes},
                {scratch_buf->buf, off_x_gu, X_GU_BYTES},
            });
        }
        return ds;
    }

    VkDescriptorSet get_reduce_dset(VkBuffer b_wgt, VkBuffer b_dst) {
        auto & ds = cache_reduce[{b_wgt, b_dst}];
        if (!ds) {
            ds = alloc_and_write_dset(5, {
                {scratch_buf->buf, off_dedup, DEDUP_BYTES},
                {b_wgt, 0, VK_WHOLE_SIZE},
                {scratch_buf->buf, off_dn_tmp, DN_TMP_BYTES},
                {b_dst, 0, VK_WHOLE_SIZE},
            });
        }
        return ds;
    }

    void barrier_compute(VkCommandBuffer cmd, bool indirect_dst) {
        const VkAccessFlags dst_acc = VK_ACCESS_SHADER_READ_BIT | (indirect_dst ? VkAccessFlags(VK_ACCESS_INDIRECT_COMMAND_READ_BIT) : VkAccessFlags(0));
        const VkPipelineStageFlags dst_stg = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (indirect_dst ? VkPipelineStageFlags(VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) : VkPipelineStageFlags(0));
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, dst_acc};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stg, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void record(
            VkPhysicalDevice p, VkDevice d, VkCommandBuffer cmd,
            int il, int n_tokens,
            VkBuffer b_cur, size_t off_cur, uint32_t stride_cur_f32,
            VkBuffer b_ids, size_t off_ids, uint32_t stride_ids_i32,
            VkBuffer b_wgt, size_t off_wgt, uint32_t stride_wgt_f32,
            VkBuffer b_dst, size_t off_dst, uint32_t stride_dst_f32) {
        ensure_init(p, d);
        req(ready && il >= 0 && uint32_t(il) < hdr.n_layers && n_tokens >= 1,
            "Vulkan MOD-MAC not ready or invalid layer/n_tokens");

        std::lock_guard<std::mutex> lock(mtx);
        const auto & lm = layers[il];

        for (int t0 = 0; t0 < n_tokens; t0 += 4) {
            const int nt = std::min(4, n_tokens - t0);
            const size_t cur_o = off_cur + size_t(t0) * size_t(stride_cur_f32) * 4u;
            const size_t ids_o = off_ids + size_t(t0) * size_t(stride_ids_i32) * 4u;
            const size_t wgt_o = off_wgt + size_t(t0) * size_t(stride_wgt_f32) * 4u;
            const size_t dst_o = off_dst + size_t(t0) * size_t(stride_dst_f32) * 4u;

            const bool rec_ts = (t0 == 0) && profile && qpool && (prof_layer_cnt >= 120 && prof_layer_cnt < 160);
            const uint32_t qb = rec_ts ? (prof_layer_cnt - 120) * 8u : 0u;
            if (rec_ts) {
                vkCmdResetQueryPool(cmd, qpool, qb, 8);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, qb + 0);
            }

            // 1. Dedup expert IDs across nt -> emit indirect dispatch commands (ind_1d, ind_gu, ind_dn)
            {
                VkDescriptorSet ds = get_dedup_dset(b_ids);
                const uint32_t pc[3] = {uint32_t(nt), uint32_t(ids_o / 4u), stride_ids_i32};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[0]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[0], 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pl[0], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatch(cmd, 1, 1, 1);
                barrier_compute(cmd, true);
                if (rec_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, qb + 1);
            }

            // 2. prep_gu: parallel FWHT-2048 + gu_scales for all nt*8 pairs
            {
                VkDescriptorSet ds = get_prep_dset(b_cur, il);
                const uint32_t pc[4] = {uint32_t(cur_o / 4u), stride_cur_f32, lm.meta_gu_sc_off, lm.meta_gu_sR_off};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[1]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[1], 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pl[1], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatch(cmd, uint32_t(nt * 8), 1, 1);
                barrier_compute(cmd, false);
                if (rec_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, qb + 2);
            }

            // 3. gate_up MOD-MAC GEMV (indirect: n_unique, 4, 2)
            {
                VkDescriptorSet ds = ds_gemv_gu[il];
                const uint32_t pc[5] = {lm.gu_codec, 256u, 4u, 0u, lm.gu_exp_u32};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[2]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[2], 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pl[2], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatchIndirect(cmd, scratch_buf->buf, off_dedup + 16);
                barrier_compute(cmd, false);
                if (rec_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, qb + 3);
            }

            // 4. mid_swiglu: parallel invFWHT-1024 + gu_sL + SwiGLU + dn_sR + FWHT-512 + dn_scales
            {
                VkDescriptorSet ds = ds_mid[il];
                const uint32_t pc[3] = {lm.meta_gu_sL_off, lm.meta_dn_sc_off, lm.meta_dn_sR_off};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[3]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[3], 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pl[3], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatch(cmd, uint32_t(nt * 8), 1, 1);
                barrier_compute(cmd, false);
                if (rec_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, qb + 4);
            }

            // 5. down MOD-MAC GEMV (indirect: n_unique, 8, 2; un-padded 2.00 bpw!)
            {
                VkDescriptorSet ds = ds_gemv_dn[il];
                const uint32_t pc[5] = {2u, 64u, 8u, lm.dn_w_u32_off, 65536u};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[2]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[2], 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pl[2], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatchIndirect(cmd, scratch_buf->buf, off_dedup + 32);
                barrier_compute(cmd, false);
                if (rec_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, qb + 5);
            }

            // 6a. post_dn: parallel invFWHT-2048 + dn_sL -> dn_tmp
            {
                VkDescriptorSet ds = ds_post[il];
                const uint32_t pc[1] = {lm.meta_dn_sL_off};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[4]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[4], 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pl[4], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatch(cmd, uint32_t(nt * 8), 1, 1);
                barrier_compute(cmd, false);
                if (rec_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, qb + 6);
            }

            // 6b. reduce: weighted sum over 8 experts per token -> dst
            {
                VkDescriptorSet ds = get_reduce_dset(b_wgt, b_dst);
                const uint32_t pc[4] = {
                    uint32_t(wgt_o / 4u), stride_wgt_f32,
                    uint32_t(dst_o / 4u), stride_dst_f32
                };
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[5]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[5], 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pl[5], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatch(cmd, 8, uint32_t(nt), 1);
                barrier_compute(cmd, false);
                if (rec_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, qb + 7);
            }
        }

        if (profile && qpool) {
            ++prof_layer_cnt;
            if (prof_layer_cnt == 200) {
                // Token #3 (layers 120..159) is guaranteed complete by token #5
                std::vector<uint64_t> ts(40 * 8, 0);
                if (vkGetQueryPoolResults(dev, qpool, 0, 40 * 8, ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                    double s[7] = {};
                    for (int l = 0; l < 40; ++l)
                        for (int k = 0; k < 7; ++k)
                            s[k] += double(ts[l * 8 + k + 1] - ts[l * 8 + k]) * ts_period_ns * 1e-6;
                    fprintf(stderr,
                        "\n[VK-MODMAC PROFILE 40L (n_tokens=%d)]\n"
                        "  dedup=%.2f | prep_gu=%.2f | GEMV_gu=%.2f | mid_sw=%.2f | GEMV_dn=%.2f | post_dn=%.2f | reduce=%.2f | SUM=%.2f ms\n",
                        n_tokens, s[0], s[1], s[2], s[3], s[4], s[5], s[6],
                        s[0]+s[1]+s[2]+s[3]+s[4]+s[5]+s[6]);
                }
            }
        }
    }
};

vk_modmac_engine & get_vk_modmac_engine() {
    static vk_modmac_engine inst;
    return inst;
}

} // namespace

bool ggml_vk_modmac_enabled(int il, int64_t n_embd, int64_t n_expert, int64_t n_expert_used) {
    const char * p = std::getenv("GGML_VK_MODMAC");
    return p && *p && il >= 0 && il < 40 && n_embd == 2048 && n_expert == 256 && n_expert_used == 8;
}

void ggml_vk_modmac_moe_op(
        struct ggml_tensor *,
        const struct ggml_tensor *,
        const struct ggml_tensor *,
        const struct ggml_tensor *,
        int, int, void *) {
    GGML_ABORT("ggml_vk_modmac_moe_op must run on Vulkan backend, not CPU");
}

bool ggml_vk_is_modmac_op(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_MAP_CUSTOM3) return false;
    ggml_map_custom3_op_params params{};
    std::memcpy(&params, op->op_params, sizeof(params));
    return params.fun == ggml_vk_modmac_moe_op;
}

void ggml_vk_modmac_record(
        VkPhysicalDevice phys,
        VkDevice         dev,
        VkCommandBuffer  cmd,
        int              il,
        int              n_tokens,
        VkBuffer         b_cur, size_t off_cur, uint32_t stride_cur_f32,
        VkBuffer         b_ids, size_t off_ids, uint32_t stride_ids_i32,
        VkBuffer         b_wgt, size_t off_wgt, uint32_t stride_wgt_f32,
        VkBuffer         b_dst, size_t off_dst, uint32_t stride_dst_f32) {
    get_vk_modmac_engine().record(
        phys, dev, cmd, il, n_tokens,
        b_cur, off_cur, stride_cur_f32,
        b_ids, off_ids, stride_ids_i32,
        b_wgt, off_wgt, stride_wgt_f32,
        b_dst, off_dst, stride_dst_f32);
}
