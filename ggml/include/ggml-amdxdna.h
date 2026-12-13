#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_amdxdna_reg(void);

GGML_BACKEND_API bool ggml_amdxdna_modmac_available(void);
GGML_BACKEND_API int  ggml_amdxdna_modmac_npu_experts(void);
GGML_BACKEND_API bool ggml_amdxdna_modmac_enabled(int il, int64_t n_embd, int64_t n_expert, int64_t n_expert_used);
GGML_BACKEND_API void ggml_amdxdna_modmac_moe_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        const struct ggml_tensor * c,
        int ith, int nth, void * userdata);

#ifdef __cplusplus
}
#endif
