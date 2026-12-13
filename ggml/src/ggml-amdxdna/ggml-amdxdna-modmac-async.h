#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct amdxdna_modmac_view {
    int    fd;
    size_t allocation_bytes;
    size_t offset;
    size_t bytes;
};

// Returns true when GGML_AMDXDNA_MODMAC_ASYNC=1 (and GGML_AMDXDNA_MODMAC is valid).
bool amdxdna_modmac_async_available();

// Submit one layer's full MOD-MAC MoE (prep_gu -> NPU gate_up -> mid_swiglu -> NPU down -> post_dn+reduce)
// 100% asynchronously using GPU compute shaders + XRT NPU + DMA-BUF sync_file fences (ZERO CPU stalls!).
// Returns a newly allocated sync_file fd (caller owns and closes) signaling completion of `dst`.
int amdxdna_modmac_async_submit(
        int il,
        int n_tokens,
        const amdxdna_modmac_view & cur_view,
        const amdxdna_modmac_view & ids_view,
        const amdxdna_modmac_view & wgt_view,
        const amdxdna_modmac_view & dst_view,
        const std::vector<int> & incoming_fences);

// Wait for all in-flight async MOD-MAC GPU/NPU work to complete.
void amdxdna_modmac_async_synchronize();

// Release a cached Vulkan DMA-BUF import when ggml_dmabuf frees `fd`.
void amdxdna_modmac_async_release_fd(int fd);
