#pragma once

#include <vulkan/vulkan.h>
#include <cstddef>
#include <cstdint>

struct ggml_tensor;

// Pure XRT + Vulkan Timeline Semaphore async worker for 16-core XDNA1 INT8 GEMM.
// Supports zero-copy AMDGPU BOOKKEEP_SYNC|USWC DMA-BUF sharing (when kernel + IOVA allow)
// with automatic fallback to eHostCached staging buffers + XRT host_only BOs.

struct ggml_vk_npu_int8_caps {
    int    num_slots   = 0;
    size_t size_a      = 0;
    size_t size_b      = 0;
    size_t size_c      = 0;
    bool   zerocopy    = false;
    int    fd_a_pool   = -1;
    size_t size_a_pool = 0;
    int    fd_a[4]     = { -1, -1, -1, -1 };
    int    fd_b[4]     = { -1, -1, -1, -1 };
    int    fd_c[4]     = { -1, -1, -1, -1 };
};

bool ggml_vk_npu_int8_enabled();
void ggml_vk_npu_int8_get_caps(ggml_vk_npu_int8_caps * out);

// In zero-copy mode, reserves or looks up a weight slice inside the shared A_i8 pool.
// Returns true if cached/allocated in a_pool (out_offset & out_hit set), false to use slot fallback.
bool ggml_vk_npu_int8_alloc_a_slot(
    uint64_t weight_key,
    uint32_t M_npu,
    uint32_t K,
    size_t * out_offset,
    bool   * out_hit);

// Registers the Vulkan device and timeline semaphores (prep: GPU->NPU, done: NPU->GPU).
bool ggml_vk_npu_int8_attach_vulkan(VkDevice device, VkSemaphore prep_tl_sem, VkSemaphore done_tl_sem);

// Chooses (M_npu, N_npu, tm_core) for a candidate dense matmul.
bool ggml_vk_npu_int8_plan(
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * dst,
    uint32_t * out_m_npu,
    uint32_t * out_n_npu,
    uint32_t * out_tm_core);

// Enqueues an async NPU job onto the background worker thread (non-blocking!).
// The worker waits for prep_tl_sem >= job_id, copies A/B -> XRT BO, runs 16-core XDNA1,
// copies XRT C -> vk_c_ptr, and signals done_tl_sem = job_id.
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
    int      b_slot = -1,
    uint64_t prep_wait_id = 0);

// Waits until all enqueued NPU jobs have finished (called from ggml_vk_synchronize).
void ggml_vk_npu_int8_synchronize();

// Shuts down worker thread cleanly before VkDevice destruction.
void ggml_vk_npu_int8_detach_vulkan();

bool ggml_vk_npu_int8_debug();
bool ggml_vk_npu_int8_profile();
