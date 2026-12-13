#pragma once

#include <vulkan/vulkan.h>
#include <cstddef>
#include <cstdint>

struct ggml_tensor;

bool ggml_vk_is_modmac_op(const ggml_tensor * op);

void ggml_vk_modmac_record(
        VkPhysicalDevice phys,
        VkDevice         dev,
        VkCommandBuffer  cmd,
        int              il,
        int              n_tokens,
        VkBuffer         b_cur, size_t off_cur, uint32_t stride_cur_f32,
        VkBuffer         b_ids, size_t off_ids, uint32_t stride_ids_i32,
        VkBuffer         b_wgt, size_t off_wgt, uint32_t stride_wgt_f32,
        VkBuffer         b_dst, size_t off_dst, uint32_t stride_dst_f32);
