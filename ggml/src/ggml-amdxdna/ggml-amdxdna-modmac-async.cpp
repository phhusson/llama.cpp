#include "ggml-amdxdna-modmac-async.h"
#include "ggml-impl.h"

#include <vulkan/vulkan.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <linux/dma-buf.h>
#include <linux/sync_file.h>
#include <map>
#include <memory>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr size_t ZC_EXPERT_BYTES = size_t(2) * 16 * 4 * 3072; // 393,216 B
constexpr size_t W_STAGE_BYTES   = 8 * ZC_EXPERT_BYTES;       // 3,145,728 B
constexpr size_t X_STAGE_BYTES   = 4 * 4 * 16 * 1056;         //   270,336 B
constexpr size_t Y_STAGE_BYTES   = 64 * 512 * sizeof(int32_t);//   131,072 B
constexpr size_t GU_ACC_BYTES    = 8 * 1024 * sizeof(int32_t);//    32,768 B
constexpr size_t SX_GU_BYTES     = 256;
constexpr size_t SX_DN_BYTES     = 256;
constexpr size_t DN_TMP_BYTES    = 8 * 2048 * sizeof(float);  //    65,536 B

static size_t align256(size_t b) { return (b + 255u) & ~size_t(255u); }

static void req(bool cond, const char * msg) {
    if (!cond) throw std::runtime_error(msg);
}

static void vk_check(VkResult r) {
    if (r != VK_SUCCESS) throw std::runtime_error("MODMAC-ASYNC Vulkan error " + std::to_string(int(r)));
}

static void ioctl_retry(int fd, unsigned long req_code, void * data) {
    int r;
    do { r = ioctl(fd, req_code, data); } while (r < 0 && (errno == EINTR || errno == EAGAIN));
    if (r < 0) throw std::runtime_error("MODMAC-ASYNC ioctl failed, errno=" + std::to_string(errno));
}

static void wait_sync_fd(int fd) {
    if (fd < 0) return;
    pollfd pfd{fd, POLLIN, 0};
    int r;
    do { r = poll(&pfd, 1, -1); } while (r < 0 && errno == EINTR);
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

struct vk_buf {
    VkDevice       device = VK_NULL_HANDLE;
    VkBuffer       buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    size_t         bytes  = 0;
    void         * mapped = nullptr;

    ~vk_buf() {
        if (!device) return;
        if (mapped) vkUnmapMemory(device, memory);
        if (buffer) vkDestroyBuffer(device, buffer, nullptr);
        if (memory) vkFreeMemory(device, memory, nullptr);
    }
};

struct gpu_cmd_slot {
    VkCommandBuffer          cmd       = VK_NULL_HANDLE;
    VkDescriptorSet          dset      = VK_NULL_HANDLE;
    VkFence                  fence     = VK_NULL_HANDLE;
    VkSemaphore              sig_sem   = VK_NULL_HANDLE;
    std::vector<VkSemaphore> wait_sems;
    bool                     in_use    = false;
};

struct npu_run_slot {
    xrt::run run;
    bool     in_use = false;
};

struct async_layer_info {
    uint32_t gu_codec       = 1;
    uint32_t dn_w_u32_off   = 0;
    uint32_t meta_gu_sc_off = 0;
    uint32_t meta_gu_sL_off = 0;
    uint32_t meta_gu_sR_off = 0;
    uint32_t meta_dn_sc_off = 0;
    uint32_t meta_dn_sL_off = 0;
    uint32_t meta_dn_sR_off = 0;
    std::unique_ptr<vk_buf> w_buf;
    std::unique_ptr<vk_buf> meta_buf;
};

struct modmac_async_engine {
    bool ready = false;
    bool profile = false;
    modmac_header hdr{};
    std::mutex mtx;
    uint64_t prof_calls = 0;
    double   prof_host_us = 0.0;
    double   prof_npu_submit_us = 0.0;
    double   prof_gpu_submit_us = 0.0;
    float    ts_period_ns = 0.0f;
    VkQueryPool qpool = VK_NULL_HANDLE;
    uint32_t    q_idx = 0;
    static constexpr uint32_t MAX_QUERIES = 512;
    struct q_rec { int stage; uint32_t q0, q1; };
    std::vector<q_rec> q_recs;

    // Vulkan state
    VkInstance       instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice         device   = VK_NULL_HANDLE;
    VkQueue          queue    = VK_NULL_HANDLE;
    uint32_t         qfamily  = 0;
    VkCommandPool    cmd_pool = VK_NULL_HANDLE;
    VkDescriptorPool dpool    = VK_NULL_HANDLE;

    PFN_vkGetSemaphoreFdKHR        pfn_get_sem_fd  = nullptr;
    PFN_vkImportSemaphoreFdKHR     pfn_imp_sem_fd  = nullptr;
    PFN_vkGetMemoryFdKHR           pfn_get_mem_fd  = nullptr;
    PFN_vkGetMemoryFdPropertiesKHR pfn_get_fd_prop = nullptr;

    // 6 pipelines: 0=prep_gu, 1=acc_gu, 2=mid_swiglu, 3=post_dn, 4=reduce, 5=copy_w
    static constexpr int N_PIPE = 6;
    std::array<VkDescriptorSetLayout, N_PIPE> dsl{};
    std::array<VkPipelineLayout,      N_PIPE> pl{};
    std::array<VkPipeline,            N_PIPE> pipe{};

    // Shared exported DMA-BUF between Vulkan & XRT
    std::unique_ptr<vk_buf> packed;
    int    packed_fd   = -1;
    size_t off_w       = 0;
    size_t off_x       = 0;
    size_t off_y       = 0;
    size_t off_gu_acc  = 0;
    size_t off_sx_gu   = 0;
    size_t off_sx_dn   = 0;
    size_t off_dn_tmp  = 0;

    // Imported external DMA-BUFs (from ggml_dmabuf)
    std::map<int, std::shared_ptr<vk_buf>> imports;

    // Per-layer weight & metadata buffers (in GTT HOST_VISIBLE | HOST_COHERENT)
    std::vector<async_layer_info> layers;

    // Async command & NPU run rings
    static constexpr size_t GPU_RING_SIZE = 256;
    static constexpr size_t NPU_RING_SIZE = 128;
    std::array<std::vector<gpu_cmd_slot>, N_PIPE> gpu_rings;
    std::array<size_t, N_PIPE>                    gpu_ring_head{};
    std::vector<npu_run_slot>                     npu_ring;
    size_t                                        npu_ring_head = 0;

    int last_packed_fence = -1; // serializes packed_fd reuse across consecutive layers ON GPU (no CPU wait!)

    // XRT state
    xrt::device     xrt_dev;
    xrt::hw_context xrt_ctx;
    xrt::kernel     xrt_kernel;
    xrt::bo         bo_instr;
    xrt::bo         bo_packed;
    xrt::bo         bo_w, bo_x, bo_y;
    uint32_t        n_instr = 0;

    std::unique_ptr<vk_buf> alloc_buf(size_t bytes, int import_fd, bool export_dmabuf, bool host_map) {
        auto res = std::make_unique<vk_buf>();
        res->device = device;
        res->bytes  = bytes;

        VkExternalMemoryBufferCreateInfo ext{};
        ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = (import_fd >= 0 || export_dmabuf) ? &ext : nullptr;
        bci.size  = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        vk_check(vkCreateBuffer(device, &bci, nullptr, &res->buffer));

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, res->buffer, &mr);
        uint32_t types = mr.memoryTypeBits;

        if (import_fd >= 0) {
            req(mr.size <= bytes, "imported DMA-BUF smaller than buffer requirements");
            VkMemoryFdPropertiesKHR props{};
            props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
            vk_check(pfn_get_fd_prop(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, import_fd, &props));
            types &= props.memoryTypeBits;
        } else {
            VkPhysicalDeviceMemoryProperties mp{};
            vkGetPhysicalDeviceMemoryProperties(physical, &mp);
            // Prefer HOST_VISIBLE | HOST_COHERENT GTT (non-DEVICE_LOCAL) so we don't starve Vulkan0's VRAM carveout
            uint32_t gtt_types = 0, any_hv_types = 0;
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                if (!(types & (1u << i))) continue;
                const auto fl = mp.memoryTypes[i].propertyFlags;
                const auto hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                if ((fl & hv) == hv) {
                    any_hv_types |= (1u << i);
                    if (!(fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                        gtt_types |= (1u << i);
                    }
                }
            }
            types = gtt_types ? gtt_types : any_hv_types;
        }
        req(types != 0, "no compatible Vulkan memory type");

        VkMemoryDedicatedAllocateInfo ded{};
        ded.sType  = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        ded.buffer = res->buffer;

        VkImportMemoryFdInfoKHR imp{};
        imp.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        imp.pNext      = &ded;
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        imp.fd         = (import_fd >= 0) ? dup(import_fd) : -1;
        req(import_fd < 0 || imp.fd >= 0, "dup(import_fd) failed");

        VkExportMemoryAllocateInfo exp{};
        exp.sType       = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        exp.pNext       = &ded;
        exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkMemoryAllocateInfo mai{};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext           = (import_fd >= 0) ? static_cast<void *>(&imp) : (export_dmabuf ? static_cast<void *>(&exp) : nullptr);
        mai.allocationSize  = mr.size;
        mai.memoryTypeIndex = uint32_t(__builtin_ctz(types));

        const VkResult st = vkAllocateMemory(device, &mai, nullptr, &res->memory);
        if (st != VK_SUCCESS && imp.fd >= 0) close(imp.fd);
        vk_check(st);
        vk_check(vkBindBufferMemory(device, res->buffer, res->memory, 0));
        if (host_map) {
            vk_check(vkMapMemory(device, res->memory, 0, VK_WHOLE_SIZE, 0, &res->mapped));
        }
        return res;
    }

    void build_pipeline(int idx, const std::string & spv_path, uint32_t n_bindings, uint32_t push_bytes) {
        std::vector<VkDescriptorSetLayoutBinding> binds(n_bindings);
        for (uint32_t i = 0; i < n_bindings; ++i) {
            binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dlci{};
        dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dlci.bindingCount = n_bindings;
        dlci.pBindings    = binds.data();
        vk_check(vkCreateDescriptorSetLayout(device, &dlci, nullptr, &dsl[idx]));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &dsl[idx];
        plci.pushConstantRangeCount = push_bytes > 0 ? 1u : 0u;
        plci.pPushConstantRanges    = push_bytes > 0 ? &pcr : nullptr;
        vk_check(vkCreatePipelineLayout(device, &plci, nullptr, &pl[idx]));

        std::ifstream f(spv_path, std::ios::binary | std::ios::ate);
        req(bool(f) && f.tellg() > 0 && size_t(f.tellg()) % 4 == 0, ("cannot open SPIR-V: " + spv_path).c_str());
        std::vector<uint32_t> code(size_t(f.tellg()) / 4);
        f.seekg(0);
        req(bool(f.read(reinterpret_cast<char *>(code.data()), code.size() * 4)), "cannot read SPIR-V");

        VkShaderModuleCreateInfo smci{};
        smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code.size() * 4;
        smci.pCode    = code.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        vk_check(vkCreateShaderModule(device, &smci, nullptr, &sm));

        VkComputePipelineCreateInfo cpci{};
        cpci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage  = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpci.layout = pl[idx];
        const VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe[idx]);
        vkDestroyShaderModule(device, sm, nullptr);
        vk_check(r);
    }

    gpu_cmd_slot & acquire_gpu_slot(int pipe_idx) {
        auto & ring = gpu_rings[pipe_idx];
        size_t & head = gpu_ring_head[pipe_idx];
        gpu_cmd_slot & slot = ring[head];
        head = (head + 1) % ring.size();
        if (slot.in_use) {
            vk_check(vkWaitForFences(device, 1, &slot.fence, VK_TRUE, UINT64_MAX));
            vk_check(vkResetFences(device, 1, &slot.fence));
            for (auto s : slot.wait_sems) vkDestroySemaphore(device, s, nullptr);
            slot.wait_sems.clear();
            vk_check(vkResetCommandBuffer(slot.cmd, 0));
            slot.in_use = false;
        }
        return slot;
    }

    int submit_gpu_slot(gpu_cmd_slot & slot, const std::vector<int> & wait_fds) {
        std::vector<VkPipelineStageFlags> stages;
        for (int fd : wait_fds) {
            if (fd < 0) continue;
            VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
            VkSemaphore sem = VK_NULL_HANDLE;
            vk_check(vkCreateSemaphore(device, &sci, nullptr, &sem));
            slot.wait_sems.push_back(sem);
            stages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            const int d = dup(fd);
            req(d >= 0, "dup(wait_fd) failed");
            VkImportSemaphoreFdInfoKHR imp{};
            imp.sType      = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
            imp.semaphore  = sem;
            imp.flags      = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
            imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
            imp.fd         = d;
            const VkResult r = pfn_imp_sem_fd(device, &imp);
            if (r != VK_SUCCESS) close(d);
            vk_check(r);
        }

        const auto t_sub0 = profile ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
        VkSubmitInfo si{};
        si.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount   = uint32_t(slot.wait_sems.size());
        si.pWaitSemaphores      = slot.wait_sems.empty() ? nullptr : slot.wait_sems.data();
        si.pWaitDstStageMask    = stages.empty() ? nullptr : stages.data();
        si.commandBufferCount   = 1;
        si.pCommandBuffers      = &slot.cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores    = &slot.sig_sem;
        vk_check(vkQueueSubmit(queue, 1, &si, slot.fence));
        slot.in_use = true;

        VkSemaphoreGetFdInfoKHR gfi{};
        gfi.sType      = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        gfi.semaphore  = slot.sig_sem;
        gfi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        int out_fd = -1;
        vk_check(pfn_get_sem_fd(device, &gfi, &out_fd));
        if (profile) {
            prof_gpu_submit_us += std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t_sub0).count();
        }
        return out_fd;
    }

    int submit_npu_async(int wait_prep_fd) {
        const auto t_sub0 = profile ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
        if (wait_prep_fd >= 0) {
            dma_buf_import_sync_file dep{DMA_BUF_SYNC_WRITE, wait_prep_fd};
            ioctl_retry(packed_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &dep);
        }
        auto & slot = npu_ring[npu_ring_head];
        npu_ring_head = (npu_ring_head + 1) % npu_ring.size();
        if (slot.in_use) {
            slot.run.wait();
            slot.in_use = false;
        }
        slot.run.start();
        slot.in_use = true;

        dma_buf_export_sync_file comp{DMA_BUF_SYNC_READ, -1};
        ioctl_retry(packed_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &comp);
        if (profile) {
            prof_npu_submit_us += std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t_sub0).count();
        }
        return comp.fd;
    }

    void packed_ext_barrier(VkCommandBuffer cmd, bool acquire) {
        VkBufferMemoryBarrier b{};
        b.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b.srcAccessMask       = acquire ? 0u : (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        b.dstAccessMask       = acquire ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : 0u;
        b.srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : qfamily;
        b.dstQueueFamilyIndex = acquire ? qfamily : VK_QUEUE_FAMILY_EXTERNAL;
        b.buffer              = packed->buffer;
        b.size                = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
    }

    VkBuffer import_view(const amdxdna_modmac_view & v) {
        auto & ptr = imports[v.fd];
        if (!ptr) {
            ptr = alloc_buf(v.allocation_bytes, v.fd, false, false);
        }
        return ptr->buffer;
    }

    modmac_async_engine() {
        const char * en = std::getenv("GGML_AMDXDNA_MODMAC_ASYNC");
        const char * bin_path = std::getenv("GGML_AMDXDNA_MODMAC");
        if (!en || std::strcmp(en, "1") != 0 || !bin_path || !*bin_path) {
            return;
        }
        const char * pr = std::getenv("GGML_AMDXDNA_MODMAC_PROFILE");
        profile = (pr && std::strcmp(pr, "1") == 0);
        const char * xcl_env = std::getenv("GGML_AMDXDNA_MODMAC_XCLBIN");
        const std::string xcl_prefix = (xcl_env && *xcl_env)
            ? std::string(xcl_env)
            : std::string("/tmp/opencode/xdna1_modmac_vert/artifacts/qwen4_modmac_zc_8exp_m2");
        const char * sh_env = std::getenv("GGML_AMDXDNA_MODMAC_SHADERS");
        const std::string sh_dir = (sh_env && *sh_env)
            ? std::string(sh_env)
            : std::string("/tmp/opencode/xdna1_modmac_vert/shaders");

        try {
            const auto t0 = std::chrono::high_resolution_clock::now();

            // 1. Vulkan device (exact same external-fd pattern as ggml-amdxdna-q2.cpp)
            VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "modmac-async", 1, "ggml", 1, VK_API_VERSION_1_2};
            VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
            vk_check(vkCreateInstance(&ici, nullptr, &instance));

            uint32_t cnt = 0;
            vk_check(vkEnumeratePhysicalDevices(instance, &cnt, nullptr));
            std::vector<VkPhysicalDevice> devs(cnt);
            vk_check(vkEnumeratePhysicalDevices(instance, &cnt, devs.data()));
            for (auto d : devs) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(d, &props);
                if (props.vendorID == 0x1002) {
                    physical = d;
                    ts_period_ns = props.limits.timestampPeriod;
                    break;
                }
            }
            req(physical != VK_NULL_HANDLE, "AMD Vulkan device missing");

            vkGetPhysicalDeviceQueueFamilyProperties(physical, &cnt, nullptr);
            std::vector<VkQueueFamilyProperties> fams(cnt);
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &cnt, fams.data());
            qfamily = 0;
            while (qfamily < cnt && !(fams[qfamily].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++qfamily;
            req(qfamily < cnt, "no Vulkan compute queue");

            float prio = 1.0f;
            VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfamily, 1, &prio};
            const char * exts[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf", "VK_KHR_external_semaphore_fd"};
            VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 3, exts, nullptr};
            vk_check(vkCreateDevice(physical, &dci, nullptr, &device));
            vkGetDeviceQueue(device, qfamily, 0, &queue);

            pfn_get_sem_fd  = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR"));
            pfn_imp_sem_fd  = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(vkGetDeviceProcAddr(device, "vkImportSemaphoreFdKHR"));
            pfn_get_mem_fd  = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR"));
            pfn_get_fd_prop = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(vkGetDeviceProcAddr(device, "vkGetMemoryFdPropertiesKHR"));
            req(pfn_get_sem_fd && pfn_imp_sem_fd && pfn_get_mem_fd && pfn_get_fd_prop, "missing Vulkan external FD procs");

            // 2. Shared exported DMA-BUF for W_stage, X_stage, Y_stage, and small scratch
            off_w      = 0;
            off_x      = align256(off_w + W_STAGE_BYTES);
            off_y      = align256(off_x + X_STAGE_BYTES);
            off_gu_acc = align256(off_y + Y_STAGE_BYTES);
            off_sx_gu  = align256(off_gu_acc + GU_ACC_BYTES);
            off_sx_dn  = align256(off_sx_gu + SX_GU_BYTES);
            off_dn_tmp = align256(off_sx_dn + SX_DN_BYTES);
            const size_t packed_total = align256(off_dn_tmp + DN_TMP_BYTES);

            packed = alloc_buf(packed_total, -1, true, false);
            VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, nullptr, packed->memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
            vk_check(pfn_get_mem_fd(device, &gfi, &packed_fd));
            req(packed_fd >= 0, "failed to export packed DMA-BUF");

            // 3. Pools, pipelines, and command/descriptor rings
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfamily};
            vk_check(vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool));
            if (profile) {
                VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, MAX_QUERIES, 0};
                vk_check(vkCreateQueryPool(device, &qpci, nullptr, &qpool));
            }

            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, uint32_t(N_PIPE * GPU_RING_SIZE * 10)};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, uint32_t(N_PIPE * GPU_RING_SIZE), 1, &dps};
            vk_check(vkCreateDescriptorPool(device, &dpci, nullptr, &dpool));

            build_pipeline(0, sh_dir + "/modmac_prep_gu.spv",     7, 36);
            build_pipeline(1, sh_dir + "/modmac_acc_gu.spv",      2,  0);
            build_pipeline(2, sh_dir + "/modmac_mid_swiglu.spv",  9, 28);
            build_pipeline(3, sh_dir + "/modmac_post_dn.spv",     6, 16);
            build_pipeline(4, sh_dir + "/modmac_reduce.spv",      2,  4);
            build_pipeline(5, sh_dir + "/modmac_copy_w.spv",      3, 16);

            for (int p = 0; p < N_PIPE; ++p) {
                gpu_rings[p].resize(GPU_RING_SIZE);
                std::vector<VkCommandBuffer> cmds(GPU_RING_SIZE);
                VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, uint32_t(GPU_RING_SIZE)};
                vk_check(vkAllocateCommandBuffers(device, &cbai, cmds.data()));

                std::vector<VkDescriptorSetLayout> dsls(GPU_RING_SIZE, dsl[p]);
                std::vector<VkDescriptorSet> dsets(GPU_RING_SIZE);
                VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, uint32_t(GPU_RING_SIZE), dsls.data()};
                vk_check(vkAllocateDescriptorSets(device, &dsai, dsets.data()));

                for (size_t i = 0; i < GPU_RING_SIZE; ++i) {
                    auto & sl = gpu_rings[p][i];
                    sl.cmd  = cmds[i];
                    sl.dset = dsets[i];
                    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
                    vk_check(vkCreateFence(device, &fci, nullptr, &sl.fence));
                    VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, nullptr, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT};
                    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci, 0};
                    vk_check(vkCreateSemaphore(device, &sci, nullptr, &sl.sig_sem));
                }
            }

            // 4. Load qwen4-modmac-experts.bin into per-layer Vulkan GTT buffers (100% GPU-readable!)
            const int fd = open(bin_path, O_RDONLY);
            req(fd >= 0, "cannot open MOD-MAC weights bin");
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

            layers.resize(hdr.n_layers);
            const uint32_t n_exp = hdr.n_experts;
            for (uint32_t li = 0; li < hdr.n_layers; ++li) {
                const auto & ent = ldir[li];
                auto & lm = layers[li];
                lm.gu_codec = ent.gu_codec;
                const size_t gu_blks = (ent.gu_codec == 2) ? 2u : 1u;
                const size_t gu_wb   = size_t(n_exp) * gu_blks * ZC_EXPERT_BYTES;
                const size_t dn_wb   = size_t(n_exp) * ZC_EXPERT_BYTES;
                lm.dn_w_u32_off = uint32_t(gu_wb / 4u);

                lm.w_buf = alloc_buf(gu_wb + dn_wb, -1, false, true);
                uint8_t * wdst = static_cast<uint8_t *>(lm.w_buf->mapped);

                // Meta layout (all 4-byte aligned uint32 offsets):
                // [gu_scales | gu_sL | gu_sR | dn_scales | dn_sL | dn_sR]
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

                lm.meta_buf = alloc_buf(cur_off, -1, false, true);
                uint8_t * mdst = static_cast<uint8_t *>(lm.meta_buf->mapped);

                #pragma omp parallel for schedule(static)
                for (uint32_t e = 0; e < n_exp; ++e) {
                    const uint8_t * gsrc = base + ent.gu_offset + size_t(e) * ent.gu_exp_stride;
                    std::memcpy(mdst + size_t(lm.meta_gu_sc_off) * 4 + size_t(e) * 4 * 2048 * 2, gsrc, 4 * 2048 * 2);
                    std::memcpy(mdst + size_t(lm.meta_gu_sL_off) * 4 + size_t(e) * 1024,         gsrc + 4 * 2048 * 2, 1024);
                    std::memcpy(mdst + size_t(lm.meta_gu_sR_off) * 4 + size_t(e) * 2048,         gsrc + 4 * 2048 * 2 + 1024, 2048);
                    const uint8_t * gw = gsrc + 4 * 2048 * 2 + 1024 + 2048;

                    if (ent.gu_codec == 1) {
                        uint8_t * edst = wdst + size_t(e) * ZC_EXPERT_BYTES;
                        for (int half = 0; half < 2; ++half)
                            for (int s = 0; s < 16; ++s)
                                for (int r = 0; r < 4; ++r)
                                    std::memcpy(edst + ((size_t(half) * 16 + s) * 4 + r) * 3072,
                                                gw   + (size_t(r) * 32 + half * 16 + s) * 3072, 3072);
                    } else {
                        uint8_t * edst = wdst + size_t(e) * 2 * ZC_EXPERT_BYTES;
                        for (int blk = 0; blk < 2; ++blk)
                            for (int si_loc = 0; si_loc < 2; ++si_loc)
                                for (int s = 0; s < 16; ++s)
                                    for (int r = 0; r < 4; ++r)
                                        std::memcpy(edst + size_t(blk) * ZC_EXPERT_BYTES + ((size_t(si_loc) * 16 + s) * 4 + r) * 3072,
                                                    gw   + (size_t(r) * 64 + (blk * 2 + si_loc) * 16 + s) * 2048, 2048);
                    }

                    const uint8_t * dsrc = base + ent.dn_offset + size_t(e) * ent.dn_exp_stride;
                    std::memcpy(mdst + size_t(lm.meta_dn_sc_off) * 4 + size_t(e) * 8 * 512 * 2, dsrc, 8 * 512 * 2);
                    std::memcpy(mdst + size_t(lm.meta_dn_sL_off) * 4 + size_t(e) * 2048,        dsrc + 8 * 512 * 2, 2048);
                    std::memcpy(mdst + size_t(lm.meta_dn_sR_off) * 4 + size_t(e) * 512,         dsrc + 8 * 512 * 2 + 2048, 512);
                    const uint8_t * dw = dsrc + 8 * 512 * 2 + 2048 + 512;

                    uint8_t * ddst = wdst + gu_wb + size_t(e) * ZC_EXPERT_BYTES;
                    for (int vg = 0; vg < 2; ++vg)
                        for (int s = 0; s < 16; ++s)
                            for (int r = 0; r < 4; ++r)
                                std::memcpy(ddst + ((size_t(vg) * 16 + s) * 4 + r) * 3072,
                                            dw   + (size_t(vg * 4 + r) * 16 + s) * 2048, 2048);
                }
            }
            munmap(mp, file_len);

            // 5. XRT setup: static bo_instr patched ONCE to contiguous offsets [0..7] * ZC_EXPERT_BYTES inside packed_fd!
            xrt_dev = xrt::device(0);
            auto xcl = xrt::xclbin(xcl_prefix + ".xclbin");
            xrt_dev.register_xclbin(xcl);
            xrt_ctx    = xrt::hw_context(xrt_dev, xcl.get_uuid());
            xrt_kernel = xrt::kernel(xrt_ctx, "MLIR_AIE");

            std::ifstream fi(xcl_prefix + "_insts.bin", std::ios::binary);
            req(bool(fi), "cannot open XCLBIN insts.bin");
            std::vector<uint32_t> instr;
            uint32_t w;
            while (fi.read(reinterpret_cast<char *>(&w), 4)) instr.push_back(w);
            for (int ei = 0; ei < 8; ++ei) {
                const uint32_t sent = uint32_t(ei + 1) * 0x00100000u;
                const uint32_t fixed_off = uint32_t(size_t(ei) * ZC_EXPERT_BYTES);
                int hits = 0;
                for (auto & word : instr) {
                    if (word == sent) { word = fixed_off; ++hits; }
                }
                req(hits == 2, "sentinel patch mismatch in async insts.bin");
            }
            n_instr = uint32_t(instr.size());
            bo_instr = xrt::bo(xrt_dev, instr.size() * 4, XCL_BO_FLAGS_CACHEABLE, xrt_kernel.group_id(1));
            std::memcpy(bo_instr.map<void *>(), instr.data(), instr.size() * 4);
            bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

            bo_packed = xrt::bo(xrt_dev, packed_fd);
            bo_w = xrt::bo(bo_packed, W_STAGE_BYTES, off_w);
            bo_x = xrt::bo(bo_packed, X_STAGE_BYTES, off_x);
            bo_y = xrt::bo(bo_packed, Y_STAGE_BYTES, off_y);

            npu_ring.resize(NPU_RING_SIZE);
            for (size_t i = 0; i < NPU_RING_SIZE; ++i) {
                npu_ring[i].run = xrt::run(xrt_kernel);
                npu_ring[i].run.set_arg(0, 3);
                npu_ring[i].run.set_arg(1, bo_instr);
                npu_ring[i].run.set_arg(2, n_instr);
                npu_ring[i].run.set_arg(3, bo_w);
                npu_ring[i].run.set_arg(4, bo_x);
                npu_ring[i].run.set_arg(5, bo_y);
            }

            ready = true;
            const double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
            GGML_LOG_INFO("AMDXDNA MOD-MAC ASYNC-GPU: ready (%u layers in Vulkan GTT, 0 CPU stalls, init %.2fs)\n", hdr.n_layers, dt);
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("AMDXDNA MOD-MAC ASYNC-GPU init failed: %s\n", e.what());
            ready = false;
        }
    }

    ~modmac_async_engine() {
        synchronize();
        if (last_packed_fence >= 0) close(last_packed_fence);
        if (device) {
            vkDeviceWaitIdle(device);
            if (qpool) vkDestroyQueryPool(device, qpool, nullptr);
            for (int p = 0; p < N_PIPE; ++p) {
                for (auto & sl : gpu_rings[p]) {
                    for (auto s : sl.wait_sems) vkDestroySemaphore(device, s, nullptr);
                    if (sl.sig_sem) vkDestroySemaphore(device, sl.sig_sem, nullptr);
                    if (sl.fence)   vkDestroyFence(device, sl.fence, nullptr);
                }
                if (pipe[p]) vkDestroyPipeline(device, pipe[p], nullptr);
                if (pl[p])   vkDestroyPipelineLayout(device, pl[p], nullptr);
                if (dsl[p])  vkDestroyDescriptorSetLayout(device, dsl[p], nullptr);
            }
            layers.clear();
            imports.clear();
            packed.reset();
            if (dpool)    vkDestroyDescriptorPool(device, dpool, nullptr);
            if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (packed_fd >= 0) close(packed_fd);
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void synchronize() {
        std::lock_guard<std::mutex> lock(mtx);
        if (last_packed_fence >= 0) {
            wait_sync_fd(last_packed_fence);
            close(last_packed_fence);
            last_packed_fence = -1;
        }
        for (auto & s : npu_ring) {
            if (s.in_use) { s.run.wait(); s.in_use = false; }
        }
        if (device) vkDeviceWaitIdle(device);
    }

    void release_fd(int fd) {
        std::lock_guard<std::mutex> lock(mtx);
        imports.erase(fd);
    }

    int submit_layer(
            int il, int n_tokens,
            const amdxdna_modmac_view & cur_v,
            const amdxdna_modmac_view & ids_v,
            const amdxdna_modmac_view & wgt_v,
            const amdxdna_modmac_view & dst_v,
            const std::vector<int> & incoming_fences) {
        std::lock_guard<std::mutex> lock(mtx);
        const auto t_host0 = profile ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
        const bool rec_q = profile && (prof_calls >= 160 && prof_calls < 200); // token #4 (40 layers)
        const auto & lm = layers[il];

        const VkBuffer b_cur = import_view(cur_v);
        const VkBuffer b_ids = import_view(ids_v);
        const VkBuffer b_wgt = import_view(wgt_v);
        const VkBuffer b_dst = import_view(dst_v);

        auto write_dset = [&](VkDescriptorSet ds, const std::vector<VkDescriptorBufferInfo> & infos) {
            std::vector<VkWriteDescriptorSet> ws(infos.size());
            for (size_t i = 0; i < infos.size(); ++i) {
                ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, uint32_t(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
            }
            vkUpdateDescriptorSets(device, uint32_t(ws.size()), ws.data(), 0, nullptr);
        };

        int final_fd = -1;

        for (int tok = 0; tok < n_tokens; ++tok) {
            std::vector<int> cur_waits;
            if (tok == 0) {
                for (int fd : incoming_fences) if (fd >= 0) cur_waits.push_back(fd);
            }
            if (last_packed_fence >= 0) cur_waits.push_back(last_packed_fence);

            const uint32_t cur_off_f32 = uint32_t((cur_v.offset / 4u) + size_t(tok) * 2048u);
            const uint32_t ids_off_i32 = uint32_t((ids_v.offset / 4u) + size_t(tok) * 8u);
            const uint32_t wgt_off_f32 = uint32_t((wgt_v.offset / 4u) + size_t(tok) * 8u);
            const uint32_t dst_off_f32 = uint32_t((dst_v.offset / 4u) + size_t(tok) * 2048u);

            auto dispatch_prep_gu = [&](uint32_t blk, uint32_t kb0, uint32_t kb1, const std::vector<int> & waits, bool do_acc_first) -> int {
                auto & sl_cp = acquire_gpu_slot(5);
                write_dset(sl_cp.dset, {
                    {b_ids, 0, ids_v.allocation_bytes},
                    {lm.w_buf->buffer, 0, lm.w_buf->bytes},
                    {packed->buffer, off_w, W_STAGE_BYTES},
                });
                const uint32_t pc_cp[4] = {lm.gu_codec == 2u ? 2u : 1u, blk, 0u, ids_off_i32};

                if (do_acc_first) {
                    auto & sl = acquire_gpu_slot(0);
                    auto & sl_acc = acquire_gpu_slot(1);
                    write_dset(sl_acc.dset, {
                        {packed->buffer, off_y, Y_STAGE_BYTES},
                        {packed->buffer, off_gu_acc, GU_ACC_BYTES},
                    });
                    write_dset(sl.dset, {
                        {b_cur, 0, cur_v.allocation_bytes},
                        {b_ids, 0, ids_v.allocation_bytes},
                        {lm.w_buf->buffer, 0, lm.w_buf->bytes},
                        {lm.meta_buf->buffer, 0, lm.meta_buf->bytes},
                        {packed->buffer, off_w, W_STAGE_BYTES},
                        {packed->buffer, off_x, X_STAGE_BYTES},
                        {packed->buffer, off_sx_gu, SX_GU_BYTES},
                    });
                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                    vk_check(vkBeginCommandBuffer(sl.cmd, &bi));
                    packed_ext_barrier(sl.cmd, true);
                    vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[1]);
                    vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[1], 0, 1, &sl_acc.dset, 0, nullptr);
                    vkCmdDispatch(sl.cmd, 8, 1, 1);
                    vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[5]);
                    vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[5], 0, 1, &sl_cp.dset, 0, nullptr);
                    vkCmdPushConstants(sl.cmd, pl[5], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_cp), pc_cp);
                    vkCmdDispatch(sl.cmd, 64, 1, 1);
                    const uint32_t pc[9] = {lm.gu_codec, blk, kb0, kb1, 0u, lm.meta_gu_sc_off, lm.meta_gu_sR_off, cur_off_f32, ids_off_i32};
                    vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[0]);
                    vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[0], 0, 1, &sl.dset, 0, nullptr);
                    vkCmdPushConstants(sl.cmd, pl[0], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                    vkCmdDispatch(sl.cmd, 8, 1, 1);
                    packed_ext_barrier(sl.cmd, false);
                    vk_check(vkEndCommandBuffer(sl.cmd));
                    return submit_gpu_slot(sl, waits);
                } else {
                    auto & sl = acquire_gpu_slot(0);
                    write_dset(sl.dset, {
                        {b_cur, 0, cur_v.allocation_bytes},
                        {b_ids, 0, ids_v.allocation_bytes},
                        {lm.w_buf->buffer, 0, lm.w_buf->bytes},
                        {lm.meta_buf->buffer, 0, lm.meta_buf->bytes},
                        {packed->buffer, off_w, W_STAGE_BYTES},
                        {packed->buffer, off_x, X_STAGE_BYTES},
                        {packed->buffer, off_sx_gu, SX_GU_BYTES},
                    });
                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                    vk_check(vkBeginCommandBuffer(sl.cmd, &bi));
                    uint32_t q0 = 0, q1 = 0;
                    if (rec_q && q_idx + 2 <= MAX_QUERIES) {
                        q0 = q_idx++; q1 = q_idx++;
                        vkCmdResetQueryPool(sl.cmd, qpool, q0, 2);
                        vkCmdWriteTimestamp(sl.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, q0);
                    }
                    packed_ext_barrier(sl.cmd, true);
                    vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[5]);
                    vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[5], 0, 1, &sl_cp.dset, 0, nullptr);
                    vkCmdPushConstants(sl.cmd, pl[5], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_cp), pc_cp);
                    vkCmdDispatch(sl.cmd, 64, 1, 1);
                    const uint32_t pc[9] = {lm.gu_codec, blk, kb0, kb1, 0u, lm.meta_gu_sc_off, lm.meta_gu_sR_off, cur_off_f32, ids_off_i32};
                    vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[0]);
                    vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[0], 0, 1, &sl.dset, 0, nullptr);
                    vkCmdPushConstants(sl.cmd, pl[0], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                    vkCmdDispatch(sl.cmd, 8, 1, 1);
                    packed_ext_barrier(sl.cmd, false);
                    if (q1 > q0) {
                        vkCmdWriteTimestamp(sl.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, q1);
                        q_recs.push_back({0, q0, q1});
                    }
                    vk_check(vkEndCommandBuffer(sl.cmd));
                    return submit_gpu_slot(sl, waits);
                }
            };

            int fd_npu_gu = -1;
            if (lm.gu_codec == 1) {
                int fd_p0 = dispatch_prep_gu(0, 0, 1024, cur_waits, false);
                fd_npu_gu = submit_npu_async(fd_p0);
                if (fd_p0 >= 0) close(fd_p0);
            } else {
                // 2.00 bpw gate_up (Layers 0 & 39): 2 async NPU passes
                int fd_p0 = dispatch_prep_gu(0, 0, 512, cur_waits, false);
                int fd_n0 = submit_npu_async(fd_p0);
                if (fd_p0 >= 0) close(fd_p0);
                int fd_p1 = dispatch_prep_gu(1, 1024, 1536, {fd_n0}, true);
                if (fd_n0 >= 0) close(fd_n0);
                fd_npu_gu = submit_npu_async(fd_p1);
                if (fd_p1 >= 0) close(fd_p1);
            }

            // Stage 3: mid_swiglu + down prep (async on GPU!)
            int fd_prep_dn = -1;
            {
                auto & sl = acquire_gpu_slot(2);
                auto & sl_cp = acquire_gpu_slot(5);
                write_dset(sl_cp.dset, {
                    {b_ids, 0, ids_v.allocation_bytes},
                    {lm.w_buf->buffer, 0, lm.w_buf->bytes},
                    {packed->buffer, off_w, W_STAGE_BYTES},
                });
                write_dset(sl.dset, {
                    {b_ids, 0, ids_v.allocation_bytes},
                    {lm.w_buf->buffer, 0, lm.w_buf->bytes},
                    {lm.meta_buf->buffer, 0, lm.meta_buf->bytes},
                    {packed->buffer, off_y, Y_STAGE_BYTES},
                    {packed->buffer, off_gu_acc, GU_ACC_BYTES},
                    {packed->buffer, off_sx_gu, SX_GU_BYTES},
                    {packed->buffer, off_w, W_STAGE_BYTES},
                    {packed->buffer, off_x, X_STAGE_BYTES},
                    {packed->buffer, off_sx_dn, SX_DN_BYTES},
                });
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                vk_check(vkBeginCommandBuffer(sl.cmd, &bi));
                uint32_t q0 = 0, q1 = 0;
                if (rec_q && q_idx + 2 <= MAX_QUERIES) {
                    q0 = q_idx++; q1 = q_idx++;
                    vkCmdResetQueryPool(sl.cmd, qpool, q0, 2);
                    vkCmdWriteTimestamp(sl.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, q0);
                }
                packed_ext_barrier(sl.cmd, true);
                const uint32_t pc_cp[4] = {1u, 0u, lm.dn_w_u32_off >> 2u, ids_off_i32};
                vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[5]);
                vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[5], 0, 1, &sl_cp.dset, 0, nullptr);
                vkCmdPushConstants(sl.cmd, pl[5], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_cp), pc_cp);
                vkCmdDispatch(sl.cmd, 64, 1, 1);
                struct { uint32_t add_acc; float cb_std; uint32_t w_dn_off; uint32_t gu_sL; uint32_t dn_sc; uint32_t dn_sR; uint32_t ids_off; } pc{
                    lm.gu_codec == 2 ? 1u : 0u, hdr.cb_std, lm.dn_w_u32_off, lm.meta_gu_sL_off, lm.meta_dn_sc_off, lm.meta_dn_sR_off, ids_off_i32
                };
                vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[2]);
                vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[2], 0, 1, &sl.dset, 0, nullptr);
                vkCmdPushConstants(sl.cmd, pl[2], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(sl.cmd, 8, 1, 1);
                packed_ext_barrier(sl.cmd, false);
                if (q1 > q0) {
                    vkCmdWriteTimestamp(sl.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, q1);
                    q_recs.push_back({1, q0, q1});
                }
                vk_check(vkEndCommandBuffer(sl.cmd));
                fd_prep_dn = submit_gpu_slot(sl, {fd_npu_gu});
            }
            if (fd_npu_gu >= 0) close(fd_npu_gu);

            // Stage 4: down on NPU (async!)
            int fd_npu_dn = submit_npu_async(fd_prep_dn);
            if (fd_prep_dn >= 0) close(fd_prep_dn);

            // Stage 5: post_dn + reduce directly into Vulkan0's DMA_BUF dst (async on GPU!)
            int fd_done = -1;
            {
                auto & sl = acquire_gpu_slot(3);
                auto & sl_red = acquire_gpu_slot(4);
                write_dset(sl.dset, {
                    {b_ids, 0, ids_v.allocation_bytes},
                    {b_wgt, 0, wgt_v.allocation_bytes},
                    {lm.meta_buf->buffer, 0, lm.meta_buf->bytes},
                    {packed->buffer, off_y, Y_STAGE_BYTES},
                    {packed->buffer, off_sx_dn, SX_DN_BYTES},
                    {packed->buffer, off_dn_tmp, DN_TMP_BYTES},
                });
                write_dset(sl_red.dset, {
                    {packed->buffer, off_dn_tmp, DN_TMP_BYTES},
                    {b_dst, 0, dst_v.allocation_bytes},
                });
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                vk_check(vkBeginCommandBuffer(sl.cmd, &bi));
                uint32_t q0 = 0, q1 = 0;
                if (rec_q && q_idx + 2 <= MAX_QUERIES) {
                    q0 = q_idx++; q1 = q_idx++;
                    vkCmdResetQueryPool(sl.cmd, qpool, q0, 2);
                    vkCmdWriteTimestamp(sl.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, q0);
                }
                packed_ext_barrier(sl.cmd, true);
                struct { float cb_std; uint32_t dn_sL; uint32_t ids_off; uint32_t w_off; } pc3{
                    hdr.cb_std, lm.meta_dn_sL_off, ids_off_i32, wgt_off_f32
                };
                vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[3]);
                vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[3], 0, 1, &sl.dset, 0, nullptr);
                vkCmdPushConstants(sl.cmd, pl[3], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3), &pc3);
                vkCmdDispatch(sl.cmd, 8, 1, 1);

                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                vkCmdPipelineBarrier(sl.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

                vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[4]);
                vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl[4], 0, 1, &sl_red.dset, 0, nullptr);
                vkCmdPushConstants(sl.cmd, pl[4], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dst_off_f32), &dst_off_f32);
                vkCmdDispatch(sl.cmd, 8, 1, 1);

                // Release dst back to external (Vulkan0)
                VkBufferMemoryBarrier rel{};
                rel.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                rel.srcAccessMask       = VK_ACCESS_SHADER_WRITE_BIT;
                rel.dstAccessMask       = 0;
                rel.srcQueueFamilyIndex = qfamily;
                rel.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
                rel.buffer              = b_dst;
                rel.offset              = dst_v.offset;
                rel.size                = dst_v.bytes;
                vkCmdPipelineBarrier(sl.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &rel, 0, nullptr);
                if (q1 > q0) {
                    vkCmdWriteTimestamp(sl.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, q1);
                    q_recs.push_back({2, q0, q1});
                }

                vk_check(vkEndCommandBuffer(sl.cmd));
                fd_done = submit_gpu_slot(sl, {fd_npu_dn});
            }
            if (fd_npu_dn >= 0) close(fd_npu_dn);

            if (last_packed_fence >= 0) close(last_packed_fence);
            last_packed_fence = dup(fd_done);
            if (final_fd >= 0) close(final_fd);
            final_fd = fd_done;
        }
        if (profile) {
            prof_host_us += std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t_host0).count();
            ++prof_calls;
            if (prof_calls == 200) {
                vkDeviceWaitIdle(device);
                std::vector<uint64_t> ts(q_idx, 0);
                vk_check(vkGetQueryPoolResults(device, qpool, 0, q_idx, ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                double stage_ms[3] = {0, 0, 0};
                double gap_npu_gu_ms = 0, gap_npu_dn_ms = 0, gap_vk0_ms = 0;
                for (size_t i = 0; i < q_recs.size(); ++i) {
                    const auto & r = q_recs[i];
                    stage_ms[r.stage] += double(ts[r.q1] - ts[r.q0]) * ts_period_ns * 1e-6;
                    if (i > 0) {
                        const auto & prev = q_recs[i - 1];
                        const double gap = double(ts[r.q0] - ts[prev.q1]) * ts_period_ns * 1e-6;
                        if (prev.stage == 0 && r.stage == 1) gap_npu_gu_ms += gap;
                        else if (prev.stage == 1 && r.stage == 2) gap_npu_dn_ms += gap;
                        else if (prev.stage == 2 && r.stage == 0) gap_vk0_ms += gap;
                    }
                }
                const double total_span_ms = q_recs.size() >= 2
                    ? double(ts[q_recs.back().q1] - ts[q_recs.front().q0]) * ts_period_ns * 1e-6
                    : 0.0;
                fprintf(stderr,
                    "\n[MODMAC-ASYNC PROFILE 1 tok = 40L]\n"
                    "  Host submit (40L avg): total=%.2f ms (gpu_sub=%.2f ms, npu_sub=%.2f ms)\n"
                    "  GPU shaders (40L):     prep_gu=%.2f ms, mid_swiglu=%.2f ms, post_dn=%.2f ms (sum=%.2f ms)\n"
                    "  Inter-shader gaps:     NPU_gu=%.2f ms, NPU_dn=%.2f ms, Vulkan0_between=%.2f ms\n"
                    "  Total L0..L39 span:    %.2f ms\n",
                    (prof_host_us / 5.0) * 1e-3, (prof_gpu_submit_us / 5.0) * 1e-3, (prof_npu_submit_us / 5.0) * 1e-3,
                    stage_ms[0], stage_ms[1], stage_ms[2], stage_ms[0] + stage_ms[1] + stage_ms[2],
                    gap_npu_gu_ms, gap_npu_dn_ms, gap_vk0_ms, total_span_ms);
            }
        }
        return final_fd;
    }
};

modmac_async_engine & get_async_engine() {
    static modmac_async_engine inst;
    return inst;
}

} // namespace

bool amdxdna_modmac_async_available() {
    return get_async_engine().ready;
}

int amdxdna_modmac_async_submit(
        int il, int n_tokens,
        const amdxdna_modmac_view & cur_view,
        const amdxdna_modmac_view & ids_view,
        const amdxdna_modmac_view & wgt_view,
        const amdxdna_modmac_view & dst_view,
        const std::vector<int> & incoming_fences) {
    return get_async_engine().submit_layer(il, n_tokens, cur_view, ids_view, wgt_view, dst_view, incoming_fences);
}

void amdxdna_modmac_async_synchronize() {
    if (get_async_engine().ready) {
        get_async_engine().synchronize();
    }
}

void amdxdna_modmac_async_release_fd(int fd) {
    if (get_async_engine().ready) {
        get_async_engine().release_fd(fd);
    }
}
