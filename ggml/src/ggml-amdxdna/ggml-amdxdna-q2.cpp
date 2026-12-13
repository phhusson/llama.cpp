#include "ggml-amdxdna-q2.h"
#include "ggml.h"

#include <vulkan/vulkan.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unistd.h>

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

static void check(VkResult result) {
    if (result != VK_SUCCESS) throw std::runtime_error("AMDXDNA Vulkan result " + std::to_string(result));
}

static size_t aligned(size_t bytes) { return (bytes + 255) / 256 * 256; }

struct q2_memory {
    VkDevice device{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    size_t bytes{};
    void * mapped = nullptr;
    ~q2_memory() {
        if (mapped) vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    }
};

struct amdxdna_q2::impl {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    uint32_t queue_family{};
    VkPhysicalDeviceProperties properties{};
    VkDescriptorSetLayout descriptors{}, cold_descriptors{};
    VkPipelineLayout layout{}, cold_layout{};
    VkDescriptorPool descriptor_pool{};
    VkCommandPool pool{};
    std::array<VkPipeline, 7> pipelines{};
    std::shared_ptr<q2_memory> packed, routing;
    std::map<int, std::shared_ptr<q2_memory>> imports;
    std::mutex mutex;
    std::array<size_t, 3> offsets{}, sizes{};
    size_t cold_offset{}, ids_offset{};
    uint32_t groups, rows, columns, threshold, ids_stride;
    uint32_t input_width, output_width, input_groups, a_copies, cold_rows;
    unsigned version, small_rows, vector_subgroup;
    bool dense_bf16, joint;
    unsigned tokens;
    int routing_fd;
    size_t routing_bytes;
    int exported = -1;
    std::ofstream profile;
    uint64_t timestamp_mask = 0;
    PFN_vkGetSemaphoreFdKHR export_semaphore{};
    PFN_vkImportSemaphoreFdKHR import_semaphore{};
    PFN_vkGetMemoryFdPropertiesKHR memory_properties{};

    impl(unsigned groups, unsigned rows, unsigned columns, unsigned threshold, unsigned ids_stride, unsigned input_width, unsigned output_width, unsigned input_groups, unsigned version, unsigned small_rows, unsigned vector_subgroup, bool dense_bf16, unsigned tokens, int routing_fd, size_t routing_bytes) :
        groups(groups), rows(rows), columns(columns), threshold(threshold), ids_stride(ids_stride), input_width(input_width), output_width(version == 4 ? output_width * 2 : output_width), input_groups(input_groups),
        a_copies(version == 4 || (input_groups == 10 && version == 2) ? 1 : output_width / 4 / columns), cold_rows(input_groups == 10 ? 32 : 16), version(version), small_rows(small_rows), vector_subgroup(vector_subgroup), dense_bf16(dense_bf16), joint(version == 4), tokens(tokens), routing_fd(routing_fd), routing_bytes(routing_bytes) {}

    std::shared_ptr<q2_memory> allocate(size_t bytes, int fd, bool shared, VkBufferUsageFlags extra_usage = 0, bool host = false) {
        auto result = std::make_shared<q2_memory>();
        result->device = device;
        result->bytes = bytes;
        VkExternalMemoryBufferCreateInfo external{};
        external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = fd >= 0 || shared ? &external : nullptr;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extra_usage;
        check(vkCreateBuffer(device, &bci, nullptr, &result->buffer));
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(device, result->buffer, &requirements);
        uint32_t types = requirements.memoryTypeBits;
        if (fd >= 0) {
            require(requirements.size <= bytes, "DMA-BUF smaller than Vulkan import");
            VkMemoryFdPropertiesKHR props{};
            props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
            check(memory_properties(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &props));
            types &= props.memoryTypeBits;
        } else {
            VkPhysicalDeviceMemoryProperties props;
            vkGetPhysicalDeviceMemoryProperties(physical, &props);
            for (unsigned i = 0; i < props.memoryTypeCount; ++i) {
                const auto flags = props.memoryTypes[i].propertyFlags;
                if (host) {
                    const auto required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                    if ((flags & required) != required) types &= ~(1u << i);
                } else if (shared ? (!(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) || (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) : !(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) types &= ~(1u << i);
            }
        }
        require(types != 0, "no compatible Vulkan buffer memory");
        VkMemoryDedicatedAllocateInfo dedicated{};
        dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedicated.buffer = result->buffer;
        VkImportMemoryFdInfoKHR import{};
        import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        import.pNext = &dedicated;
        import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        import.fd = fd >= 0 ? dup(fd) : -1;
        require(fd < 0 || import.fd >= 0, "duplicate DMA-BUF failed");
        VkExportMemoryAllocateInfo export_info{};
        export_info.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        export_info.pNext = &dedicated;
        export_info.handleTypes = external.handleTypes;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = fd >= 0 ? static_cast<void *>(&import) : shared ? static_cast<void *>(&export_info) : nullptr;
        mai.allocationSize = requirements.size;
        mai.memoryTypeIndex = __builtin_ctz(types);
        const auto status = vkAllocateMemory(device, &mai, nullptr, &result->memory);
        if (status != VK_SUCCESS && import.fd >= 0) close(import.fd);
        check(status);
        check(vkBindBufferMemory(device, result->buffer, result->memory, 0));
        if (host) check(vkMapMemory(device, result->memory, 0, VK_WHOLE_SIZE, 0, &result->mapped));
        return result;
    }

    void barrier(VkCommandBuffer command, bool acquire) {
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = acquire ? 0 : VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
        barrier.dstAccessMask = acquire ? VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT : 0;
        barrier.srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : queue_family;
        barrier.dstQueueFamilyIndex = acquire ? queue_family : VK_QUEUE_FAMILY_EXTERNAL;
        barrier.buffer = packed->buffer;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void initialize(const std::string & base) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        check(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
        for (auto candidate : devices) {
            vkGetPhysicalDeviceProperties(candidate, &properties);
            if (properties.vendorID == 0x1002) { physical = candidate; break; }
        }
        require(physical != VK_NULL_HANDLE, "AMD Vulkan device missing");
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        uint32_t family = 0;
        while (family < count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        require(family < count, "Vulkan compute queue unavailable");
        queue_family = family;
        const char * profile_path = std::getenv("GGML_AMDXDNA_Q2_PROFILE");
        if (profile_path && *profile_path) {
            require(families[family].timestampValidBits != 0, "Q2 profiling requires GPU timestamps");
            timestamp_mask = UINT64_MAX >> (64 - families[family].timestampValidBits);
            profile.open(profile_path, std::ios::app);
            require(profile.is_open(), "cannot open Q2 profile");
        }
        float priority = 1;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        const bool vector_wave32 = vector_subgroup == 32;
        const char * extensions[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf", "VK_KHR_external_semaphore_fd", "VK_KHR_cooperative_matrix", "VK_EXT_subgroup_size_control"};
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT subgroup_features{};
        subgroup_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{};
        matrix.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        if (vector_wave32) matrix.pNext = &subgroup_features;
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        std::array<uint32_t, 16> cold_spec{128, 64, cold_rows, 32, 32, cold_rows, 2, 0, 0, 0, 0, 1, GGML_TYPE_Q2_0, 4, 0, small_rows};
        if (!dense_bf16 && !joint) {
            features.pNext = &f11;
            f11.pNext = &f12;
            f12.pNext = &matrix;
            vkGetPhysicalDeviceFeatures2(physical, &features);
            require(features.features.shaderInt16 && f11.storageBuffer16BitAccess && f12.storageBuffer8BitAccess && f12.shaderFloat16 && f12.shaderInt8 && f12.vulkanMemoryModel && matrix.cooperativeMatrix, "cold matmul features unavailable");
            if (vector_wave32) require(subgroup_features.subgroupSizeControl && subgroup_features.computeFullSubgroups, "vector subgroup size control unavailable");
            features.features = {};
            features.features.shaderInt16 = VK_TRUE;
            f11 = {};
            f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
            f11.pNext = &f12;
            f11.storageBuffer16BitAccess = VK_TRUE;
            f12 = {};
            f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            f12.pNext = &matrix;
            f12.storageBuffer8BitAccess = f12.shaderFloat16 = f12.shaderInt8 = f12.vulkanMemoryModel = VK_TRUE;
            matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;
            VkPhysicalDeviceSubgroupProperties subgroup{};
            subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 props{};
            props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props.pNext = &subgroup;
            VkPhysicalDeviceSubgroupSizeControlPropertiesEXT subgroup_control{};
            subgroup_control.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
            if (vector_wave32) subgroup.pNext = &subgroup_control;
            vkGetPhysicalDeviceProperties2(physical, &props);
            require(subgroup.subgroupSize == 64, "cold matmul requires subgroup 64");
            if (vector_wave32) require(subgroup_control.minSubgroupSize <= 32 && subgroup_control.maxSubgroupSize >= 32 && (subgroup_control.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT), "vector wave32 unavailable");
            cold_spec[10] = subgroup.subgroupSize;
            auto get_matrix = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            require(get_matrix != nullptr, "cooperative matrix query unavailable");
            uint32_t count = 0;
            check(get_matrix(physical, &count, nullptr));
            std::vector<VkCooperativeMatrixPropertiesKHR> matrices(count);
            for (auto & m : matrices) m.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            check(get_matrix(physical, &count, matrices.data()));
            for (auto & m : matrices) {
                if (m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.scope == VK_SCOPE_SUBGROUP_KHR && m.MSize == 16 && m.NSize == 16 && m.KSize == 16) {
                    cold_spec[7] = m.MSize; cold_spec[8] = m.NSize; cold_spec[9] = m.KSize;
                }
            }
            require(cold_spec[7] != 0, "cold matmul matrix geometry unavailable");
        }
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = dense_bf16 || joint ? nullptr : &features;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = dense_bf16 || joint ? 3 : vector_wave32 ? 5 : 4;
        dci.ppEnabledExtensionNames = extensions;
        check(vkCreateDevice(physical, &dci, nullptr, &device));
        vkGetDeviceQueue(device, family, 0, &queue);
        export_semaphore = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR"));
        import_semaphore = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(vkGetDeviceProcAddr(device, "vkImportSemaphoreFdKHR"));
        memory_properties = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(vkGetDeviceProcAddr(device, "vkGetMemoryFdPropertiesKHR"));
        require(export_semaphore && import_semaphore && memory_properties, "external FD entry points missing");
        sizes = {size_t(groups) * rows * input_width * 2 * a_copies, size_t(groups) * output_width * (input_width / 64 * 18) + (version >= 3 ? 16 * columns * 36 : 0), size_t(groups) * rows * output_width * 4};
        if (dense_bf16) sizes = {size_t(groups) * rows * input_width * 2, 4 * (size_t(groups) / 4 * 160 + 1) * 11520, size_t(groups) * rows * output_width * 4};
        offsets = {0, aligned(sizes[0]), aligned(sizes[0]) + aligned(sizes[1])};
        packed = allocate(offsets[2] + aligned(sizes[2]), -1, true);
        cold_offset = aligned((512 + 512 * tokens + groups * 2 + 1) * 4);
        ids_offset = joint ? cold_offset : aligned(cold_offset + (1025 + 512 * tokens) * 4);
        if (joint) {
            require(routing_fd >= 0 && routing_bytes >= ids_offset + tokens * 10 * 4, "invalid joint routing allocation");
            routing = allocate(routing_bytes, routing_fd, false, profile.is_open() ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0);
        } else if (!dense_bf16) routing = allocate(ids_offset + tokens * 10 * 4, -1, false, profile.is_open() ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0);
        VkMemoryGetFdInfoKHR get{};
        get.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
        get.memory = packed->memory;
        get.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        auto export_memory = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR"));
        require(export_memory != nullptr, "Vulkan memory export unavailable");
        check(export_memory(device, &get, &exported));
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = queue_family;
        check(vkCreateCommandPool(device, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo initial{};
        initial.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        initial.commandPool = pool;
        initial.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        initial.commandBufferCount = 1;
        VkCommandBuffer command;
        check(vkAllocateCommandBuffers(device, &initial, &command));
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        check(vkBeginCommandBuffer(command, &begin));
        barrier(command, false);
        check(vkEndCommandBuffer(command));
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(queue));
        vkFreeCommandBuffers(device, pool, 1, &command);
        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 15 * 4096};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets = 2 * 4096;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_size;
        check(vkCreateDescriptorPool(device, &dpci, nullptr, &descriptor_pool));
        for (unsigned part = 0; part < (dense_bf16 || joint ? 1u : 2u); ++part) {
            std::array<VkDescriptorSetLayoutBinding, 10> bindings{};
            for (unsigned i = 0; i < bindings.size(); ++i) bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dlci{};
            dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dlci.bindingCount = part ? 5 : joint ? 10 : 9;
            dlci.pBindings = bindings.data();
            auto & descriptor = part ? cold_descriptors : descriptors;
            auto & pipeline_layout = part ? cold_layout : layout;
            check(vkCreateDescriptorSetLayout(device, &dlci, nullptr, &descriptor));
            VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, part ? 60u : 12u};
            VkPipelineLayoutCreateInfo plci{};
            plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount = 1;
            plci.pSetLayouts = &descriptor;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges = &push;
            check(vkCreatePipelineLayout(device, &plci, nullptr, &pipeline_layout));
        }
        for (unsigned stage = 0; stage < pipelines.size(); ++stage) {
            if (dense_bf16 && (stage < 2 || stage > 4)) continue;
            if (stage == 6 && !small_rows) continue;
            const auto path = base + (stage == 6 ? ".vector.spv" : stage == 5 && !joint ? ".cold.spv" : ".prep" + std::to_string(stage) + ".spv");
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            require(file && file.tellg() > 0 && size_t(file.tellg()) % 4 == 0 && file.tellg() < (1 << 26), "invalid grouped Q2 shader");
            std::vector<uint32_t> code(size_t(file.tellg()) / 4);
            file.seekg(0);
            require(bool(file.read(reinterpret_cast<char *>(code.data()), code.size() * 4)), "cannot read grouped Q2 shader");
            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = code.size() * 4;
            smci.pCode = code.data();
            VkShaderModule shader;
            check(vkCreateShaderModule(device, &smci, nullptr, &shader));
            std::array<uint32_t, 16> values = stage == 5 && !joint ? cold_spec : std::array<uint32_t, 16>{columns, joint ? 0u : 1u, ids_stride, input_width, output_width, input_groups, joint || (input_groups == 10 && version == 2) ? 1u : 0u, version >= 3 ? 1u : 0u};
            if (stage == 6) values = {small_rows, 4};
            std::array<VkSpecializationMapEntry, 16> entries{};
            for (uint32_t i = 0; i < entries.size(); ++i) entries[i] = {i, i * 4, 4};
            VkSpecializationInfo specialization{joint ? 8u : stage == 6 ? 2u : stage == 5 ? (small_rows ? 16u : 13u) : version == 3 ? 8u : version == 2 ? 7u : 3u, entries.data(), sizeof(values), values.data()};
            VkComputePipelineCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, shader, "main", dense_bf16 ? nullptr : &specialization};
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_size{};
            subgroup_size.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
            subgroup_size.requiredSubgroupSize = 32;
            if (stage == 6 && vector_wave32) {
                cpci.stage.pNext = &subgroup_size;
                cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            }
            cpci.layout = stage >= 5 && !joint ? cold_layout : layout;
            const auto status = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipelines[stage]);
            vkDestroyShaderModule(device, shader, nullptr);
            check(status);
        }
    }

    ~impl() {
        if (device) {
            vkDeviceWaitIdle(device);
            imports.clear();
            packed.reset();
            routing.reset();
            for (auto pipeline : pipelines) vkDestroyPipeline(device, pipeline, nullptr);
            vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            vkDestroyPipelineLayout(device, layout, nullptr);
            vkDestroyPipelineLayout(device, cold_layout, nullptr);
            vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
            vkDestroyDescriptorSetLayout(device, cold_descriptors, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (exported >= 0) close(exported);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

struct amdxdna_q2_packet::impl {
    std::shared_ptr<amdxdna_q2> context;
    std::array<std::shared_ptr<q2_memory>, 5> imports;
    std::array<VkDescriptorSet, 2> sets{};
    std::array<VkCommandBuffer, 3> commands{};
    std::vector<VkSemaphore> waits;
    VkSemaphore ready{};
    std::array<VkFence, 2> completed{};
    int last_submission = -1;
    VkQueryPool queries{};
    std::shared_ptr<q2_memory> counts;
    std::string name;
    bool reuse_input = false;
    std::array<int64_t, 7> host_times{};

    explicit impl(std::shared_ptr<amdxdna_q2> context) : context(std::move(context)) {}

    void initialize(const std::array<amdxdna_q2_view, 4> & tensors, const amdxdna_q2_view * up) {
        auto & s = *context->state;
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.profile.is_open()) {
            VkQueryPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = s.dense_bf16 ? 5 : 9;
            check(vkCreateQueryPool(s.device, &info, nullptr, &queries));
            if (!s.dense_bf16) counts = s.allocate(aligned(1025 * 4), -1, false, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        }
        require(s.joint == (up != nullptr), "joint weight binding mismatch");
        std::array<VkDescriptorBufferInfo, 5> native{};
        for (unsigned i = 0; i < 4 + unsigned(s.joint); ++i) {
            const auto & tensor = i == 4 ? *up : tensors[i];
            require(tensor.fd >= 0 && tensor.offset <= tensor.allocation_bytes && tensor.bytes <= tensor.allocation_bytes - tensor.offset && tensor.offset % s.properties.limits.minStorageBufferOffsetAlignment == 0 && tensor.bytes <= s.properties.limits.maxStorageBufferRange, "invalid grouped Q2 tensor span");
            auto & memory = s.imports[tensor.fd];
            if (!memory) memory = s.allocate(tensor.allocation_bytes, tensor.fd, false);
            require(memory->bytes == tensor.allocation_bytes, "stale grouped Q2 buffer import");
            imports[i] = memory;
            native[i] = {memory->buffer, tensor.offset, tensor.bytes};
        }
        std::array<VkDescriptorSetLayout, 2> layouts{s.descriptors, s.cold_descriptors};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = s.descriptor_pool;
        dsai.descriptorSetCount = s.dense_bf16 || s.joint ? 1 : 2;
        dsai.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(s.device, &dsai, sets.data()));
        std::array<VkDescriptorBufferInfo, 10> views{native[3], native[1], native[0], native[3],
            VkDescriptorBufferInfo{s.packed->buffer, s.offsets[0], s.sizes[0]}, VkDescriptorBufferInfo{s.packed->buffer, s.offsets[1], s.sizes[1]}, VkDescriptorBufferInfo{s.packed->buffer, s.offsets[2], s.sizes[2]}, native[2], native[3], native[4]};
        if (!s.dense_bf16) {
            views[3] = {s.routing->buffer, 0, s.ids_offset};
            views[8] = {s.routing->buffer, s.ids_offset, s.tokens * 10 * 4};
        }
        std::array<VkDescriptorBufferInfo, 5> cold{native[0], native[1], native[2], views[8], views[3]};
        if (!s.dense_bf16) cold[4] = {s.routing->buffer, s.cold_offset, s.ids_offset - s.cold_offset};
        for (unsigned part = 0; part < (s.dense_bf16 || s.joint ? 1u : 2u); ++part) {
            const auto * buffers = part ? cold.data() : views.data();
            for (unsigned i = 0; i < (part ? 5u : s.joint ? 10u : 9u); ++i) {
                VkWriteDescriptorSet write{};
                write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                write.dstSet = sets[part];
                write.dstBinding = i;
                write.descriptorCount = 1;
                write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                write.pBufferInfo = &buffers[i];
                vkUpdateDescriptorSets(s.device, 1, &write, 0, nullptr);
            }
        }
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = s.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = commands.size();
        check(vkAllocateCommandBuffers(s.device, &cai, commands.data()));
        for (unsigned part = 0; part < commands.size(); ++part) {
            if ((s.dense_bf16 || s.joint) && part == 1) continue;
            auto command = commands[part];
            VkCommandBufferBeginInfo begin{};
            begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            check(vkBeginCommandBuffer(command, &begin));
            if (queries && part == 0) vkCmdResetQueryPool(command, queries, 0, s.dense_bf16 ? 5 : 9);
            VkMemoryBarrier dependency{};
            dependency.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            dependency.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            dependency.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            auto barrier = [&] { vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &dependency, 0, nullptr, 0, nullptr); };
            if (part != 1) {
                s.barrier(command, true);
                const uint32_t parameters[] = {s.groups, s.rows, s.threshold};
                vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 1, &sets[0], 0, nullptr);
                vkCmdPushConstants(command, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(parameters), parameters);
                if (s.joint && part == 0 && s.ids_stride != 10) {
                    barrier();
                    if (queries) vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries, 0);
                    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipelines[5]);
                    vkCmdDispatch(command, (s.tokens * 10 + 255) / 256, 1, 1);
                }
                for (unsigned stage = part == 0 ? 0 : 4; stage < (part == 0 ? 4u : 5u); ++stage) {
                    if (s.dense_bf16 && stage < 2) continue;
                    barrier();
                    if (queries && ((s.dense_bf16 ? stage == 2 : stage == 0 && !(s.joint && s.ids_stride != 10)) || stage == 4)) vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries, stage == 4 ? (s.dense_bf16 ? 3 : 7) : 0);
                    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipelines[stage]);
                    if (s.dense_bf16) {
                        const uint32_t dispatches[] = {s.groups * 1280, s.groups * 800, s.groups * 20};
                        vkCmdDispatch(command, dispatches[stage - 2], 1, 1);
                        if (queries) vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, stage == 4 ? 4 : stage - 1);
                        continue;
                    }
                    if (stage == 0 && !reuse_input) vkCmdDispatch(command, 512, 1, 1);
                    if (stage == 1 && !reuse_input) vkCmdDispatch(command, 1, 1, 1);
                    if (stage == 2 && !reuse_input) vkCmdDispatch(command, s.input_width / 64 * s.a_copies, s.groups, s.rows / 8);
                    if (stage == 3) vkCmdDispatch(command, (s.columns * 9 + 255) / 256, s.groups * (s.output_width / 4 / s.columns) * (s.input_width / 128), 4);
                    if (stage == 4 && s.version >= 2) vkCmdDispatch(command, (s.rows * (s.columns / 4) + 255) / 256, s.groups * (s.output_width / (s.joint ? 8 : 4) / s.columns), 4);
                    if (stage == 4 && s.version == 1) vkCmdDispatch(command, 3, s.groups, s.rows);
                    if (queries) vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, stage == 4 ? 8 : stage + 1);
                }
                if (queries && s.joint && part == 0) {
                    vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 5);
                    vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 6);
                }
                if (queries && part == 0 && !s.dense_bf16) {
                    VkMemoryBarrier ready{};
                    ready.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    ready.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &ready, 0, nullptr, 0, nullptr);
                    const VkBufferCopy copies[] = {{0, 0, 512 * 4}, {s.joint ? 0 : s.cold_offset, 512 * 4, 512 * 4}, {(512 + 512 * s.tokens + s.groups * 2) * 4, 1024 * 4, 4}};
                    vkCmdCopyBuffer(command, s.routing->buffer, counts->buffer, 3, copies);
                    ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    ready.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &ready, 0, nullptr, 0, nullptr);
                }
                s.barrier(command, false);
            } else {
                barrier();
                const uint32_t parameters[] = {s.output_width, 10, s.input_width, s.input_width, s.input_width, s.output_width, s.input_width * s.output_width,
                    s.input_width * s.input_groups, s.output_width * 10, 10, 512, 10, s.input_groups, 512, 1};
                vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipelines[5]);
                vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, s.cold_layout, 0, 1, &sets[1], 0, nullptr);
                vkCmdPushConstants(command, s.cold_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(parameters), parameters);
                if (queries) vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries, 5);
                vkCmdDispatch(command, s.output_width / 64, 512 / s.cold_rows, 512);
                if (s.small_rows) {
                    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipelines[6]);
                    vkCmdDispatch(command, s.output_width / 4, 512, 1);
                }
                if (queries) vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 6);
            }
            check(vkEndCommandBuffer(command));
        }
        VkExportSemaphoreCreateInfo esci{};
        esci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &esci;
        check(vkCreateSemaphore(s.device, &sci, nullptr, &ready));
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        for (auto & fence : completed) check(vkCreateFence(s.device, &fci, nullptr, &fence));
    }

    int submit(unsigned part, const std::vector<int> & dependencies) {
        auto & s = *context->state;
        std::lock_guard<std::mutex> lock(s.mutex);
        const size_t first = waits.size();
        for (auto fd : dependencies) {
            if (fd < 0) continue;
            VkSemaphoreCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            VkSemaphore semaphore;
            check(vkCreateSemaphore(s.device, &sci, nullptr, &semaphore));
            waits.push_back(semaphore);
            const int copy = dup(fd);
            require(copy >= 0, "duplicate grouped Q2 dependency");
            VkImportSemaphoreFdInfoKHR info{};
            info.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
            info.semaphore = semaphore;
            info.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
            info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
            info.fd = copy;
            const auto status = s.import_semaphore(s.device, &info);
            if (status != VK_SUCCESS) close(copy);
            check(status);
        }
        std::vector<VkPipelineStageFlags> stages(waits.size() - first, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.waitSemaphoreCount = stages.size();
        submit.pWaitSemaphores = stages.empty() ? nullptr : waits.data() + first;
        submit.pWaitDstStageMask = stages.data();
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commands[part];
        submit.signalSemaphoreCount = part == 1 ? 0 : 1;
        submit.pSignalSemaphores = &ready;
        check(vkQueueSubmit(s.queue, 1, &submit, part == 1 ? VK_NULL_HANDLE : completed[part / 2]));
        last_submission = int(part);
        if (part == 1) return -1;
        VkSemaphoreGetFdInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        info.semaphore = ready;
        info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        int fd;
        check(s.export_semaphore(s.device, &info, &fd));
        return fd;
    }

    void write_profile() {
        auto & s = *context->state;
        uint64_t ticks[9];
        check(vkGetQueryPoolResults(s.device, queries, 0, s.dense_bf16 ? 5 : 9, sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT));
        auto duration = [&](unsigned first, unsigned last) { return double((ticks[last] - ticks[first]) & s.timestamp_mask) * s.properties.limits.timestampPeriod / 1e6; };
        nlohmann::json record;
        if (s.dense_bf16) {
            record = {{"name", name}, {"input_width", s.input_width}, {"output_width", s.output_width}, {"kind", s.groups == 4 ? "bf16-split-v1" : "bf16-broadcast-v1"},
                {"pack_a_ms", duration(0, 1)}, {"pack_b_ms", duration(1, 2)}, {"preparation_ms", duration(0, 2)},
                {"after_preparation_ms", duration(2, 3)}, {"scatter_ms", duration(3, 4)}, {"span_ms", duration(0, 4)}};
        } else {
            const auto * values = static_cast<const uint32_t *>(counts->mapped);
            unsigned total = 0, cold = 0, required = 0;
            for (unsigned i = 0; i < 512; ++i) {
                total += values[i];
                cold += values[512 + i];
                if (values[i] >= s.threshold) required += (values[i] + s.rows - 1) / s.rows;
            }
            if (s.joint) {
                unsigned prior_groups = 0, hot = 0;
                for (unsigned expert = 0; expert < 512; ++expert) {
                    if (values[expert] < s.threshold) continue;
                    if (prior_groups < s.groups) hot += std::min(values[expert], (s.groups - prior_groups) * s.rows);
                    prior_groups += (values[expert] + s.rows - 1) / s.rows;
                }
                cold = total - hot;
            }
            require(total == s.tokens * 10 && cold <= total && values[1024] == std::min(required, s.groups), "invalid Q2 profile routing counts");
            record = {{"name", name}, {"input_width", s.input_width}, {"output_width", s.output_width}, {"version", s.version},
                {"groups", s.groups}, {"required_groups", required}, {"used_groups", values[1024]}, {"hot_rows", total - cold}, {"cold_rows", cold},
                {"expert_counts", std::vector<uint32_t>(values, values + 512)}, {"reused_input", reuse_input},
                {"routing_ms", duration(0, 2)}, {"pack_a_ms", duration(2, 3)}, {"pack_b_ms", duration(3, 4)}, {"preparation_ms", duration(0, 4)},
                {"cold_ms", duration(5, 6)}, {"scatter_ms", duration(7, 8)}, {"after_cold_ms", duration(6, 7)}, {"span_ms", duration(0, 8)}};
        }
        if (s.joint) {
            record["joint_gate_up"] = true;
            record.erase("cold_ms");
            record.erase("after_cold_ms");
        }
        const char * fields[] = {"host_setup_ms", "host_input_conversion_ms", "host_run_allocation_ms", "host_ids_conversion_ms", "host_packet_ms", "host_submission_ms"};
        for (unsigned i = 0; i < 6; ++i) record[fields[i]] = double(host_times[i + 1] - host_times[i]) / 1000;
        record["host_total_ms"] = double(host_times[6] - host_times[0]) / 1000;
        s.profile << record.dump() << '\n';
        s.profile.flush();
    }

    ~impl() {
        auto & s = *context->state;
        std::lock_guard<std::mutex> lock(s.mutex);
        if (last_submission == 1) vkQueueWaitIdle(s.queue);
        else if (last_submission >= 0) vkWaitForFences(s.device, 1, &completed[last_submission / 2], VK_TRUE, UINT64_MAX);
        if (queries && last_submission == 2) {
            try { write_profile(); }
            catch (const std::exception & error) { std::fprintf(stderr, "AMDXDNA Q2 profile: %s\n", error.what()); }
        }
        vkDestroyQueryPool(s.device, queries, nullptr);
        for (auto fence : completed) vkDestroyFence(s.device, fence, nullptr);
        for (auto semaphore : waits) vkDestroySemaphore(s.device, semaphore, nullptr);
        vkDestroySemaphore(s.device, ready, nullptr);
        if (commands[0]) vkFreeCommandBuffers(s.device, s.pool, commands.size(), commands.data());
        if (sets[0]) vkFreeDescriptorSets(s.device, s.descriptor_pool, s.dense_bf16 || s.joint ? 1 : sets.size(), sets.data());
    }
};

amdxdna_q2::amdxdna_q2(const std::string & base, unsigned groups, unsigned rows, unsigned columns, unsigned threshold, unsigned ids_stride,
                     unsigned input_width, unsigned output_width, unsigned input_groups, unsigned version, unsigned small_rows, unsigned vector_subgroup, bool dense_bf16, unsigned tokens, int routing_fd, size_t routing_bytes) :
    state(new impl(groups, rows, columns, threshold, ids_stride, input_width, output_width, input_groups, version, small_rows, vector_subgroup, dense_bf16, tokens, routing_fd, routing_bytes)) { state->initialize(base); }
amdxdna_q2::~amdxdna_q2() = default;
int amdxdna_q2::fd() const { return state->exported; }
std::array<size_t, 3> amdxdna_q2::offsets() const { return state->offsets; }
std::array<size_t, 3> amdxdna_q2::sizes() const { return state->sizes; }
size_t amdxdna_q2::ids_offset() const { return state->ids_offset; }
void amdxdna_q2::release(int fd) { std::lock_guard<std::mutex> lock(state->mutex); state->imports.erase(fd); }
std::shared_ptr<amdxdna_q2_packet> amdxdna_q2::bind(const std::array<amdxdna_q2_view, 4> & tensors, const char * name, bool reuse_input, const amdxdna_q2_view * up) { return std::make_shared<amdxdna_q2_packet>(shared_from_this(), tensors, name, reuse_input, up); }
amdxdna_q2_packet::amdxdna_q2_packet(std::shared_ptr<amdxdna_q2> context, const std::array<amdxdna_q2_view, 4> & tensors, const char * name, bool reuse_input, const amdxdna_q2_view * up) : state(new impl(std::move(context))) {
    if (state->context->state->profile.is_open()) state->name = name;
    state->reuse_input = reuse_input;
    state->initialize(tensors, up);
}
amdxdna_q2_packet::~amdxdna_q2_packet() = default;
void amdxdna_q2_packet::profile_host(const std::array<int64_t, 7> & times) { state->host_times = times; }
int amdxdna_q2_packet::prepare(const std::vector<int> & dependencies) { return state->submit(0, dependencies); }
int amdxdna_q2_packet::finish(int npu_fence, int gpu_fence) { if (!state->context->state->dense_bf16 && !state->context->state->joint) state->submit(1, {}); return state->submit(2, {npu_fence, gpu_fence}); }
