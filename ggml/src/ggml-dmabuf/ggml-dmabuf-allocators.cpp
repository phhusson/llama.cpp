#include "ggml-dmabuf-allocators.h"
#include "ggml-impl.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifndef MPOL_DEFAULT
#define MPOL_DEFAULT 0
#endif
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif

#ifdef GGML_DMABUF_NVIDIA
#include <drm/drm.h>
#endif

#ifdef GGML_DMABUF_AMDGPU
#include <drm/amdgpu_drm.h>
#endif

size_t ggml_dmabuf_page_align(size_t size) {
    const long page = sysconf(_SC_PAGESIZE);
    const size_t align = page > 0 ? (size_t) page : 4096;
    return (size + align - 1) & ~(align - 1);
}

static int allocate_dmabuf_heap(const char * heap, size_t size) {
    char path[256];
    snprintf(path, sizeof(path), "/dev/dma_heap/%s", heap);

    int heap_fd = open(path, O_RDWR | O_CLOEXEC);
    if (heap_fd < 0) {
        GGML_LOG_ERROR("%s: failed to open %s\n", __func__, path);
        return -1;
    }

    struct dma_heap_allocation_data data = {
        /* .len        = */ size,
        /* .fd         = */ 0,
        /* .fd_flags   = */ O_RDWR | O_CLOEXEC,
        /* .heap_flags = */ 0,
    };

    if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data) < 0) {
        GGML_LOG_ERROR("%s: DMA_HEAP_IOCTL_ALLOC failed for %zu bytes on %s\n", __func__, size, path);
        close(heap_fd);
        return -1;
    }
    close(heap_fd);

    const int fd = (int) data.fd;
    return fd;
}

#ifdef GGML_DMABUF_NVIDIA
// Crude NVIDIA nvkms GEM allocator.
// DRM_IOCTL_NVIDIA_GEM_ALLOC_NVKMS_MEMORY is an undocumented, unstable ioctl.
// It is opt-in via GGML_DMABUF_HEAP=nvidia, with the render node in GGML_DMABUF_NVIDIA_DEVICE.
#define DRM_NVIDIA_GEM_ALLOC_NVKMS_MEMORY 0x0b

#define NV_GEM_ALLOC_NO_SCANOUT (1 << 0)

struct drm_nvidia_gem_alloc_nvkms_memory_params {
    uint32_t handle;        /* OUT GEM handle */
    uint8_t  block_linear;  /* IN 1 = block linear, 0 = pitch linear */
    uint8_t  compressible;  /* IN/OUT 1 = allow compressible memory */
    uint16_t __pad0;        /* IN must be 0 */
    uint64_t memory_size;   /* IN size in bytes */
    uint32_t flags;         /* IN NV_GEM_ALLOC_* */
    uint32_t __pad1;        /* IN must be 0 */
};

#define DRM_IOCTL_NVIDIA_GEM_ALLOC_NVKMS_MEMORY                          \
    DRM_IOWR((DRM_COMMAND_BASE + DRM_NVIDIA_GEM_ALLOC_NVKMS_MEMORY),     \
             struct drm_nvidia_gem_alloc_nvkms_memory_params)

static int allocate_dmabuf_nvidia(size_t size) {
    const char * device = getenv("GGML_DMABUF_NVIDIA_DEVICE");
    if (device == nullptr) {
        GGML_LOG_ERROR("%s: GGML_DMABUF_NVIDIA_DEVICE is not set\n", __func__);
        return -1;
    }

    int drm_fd = open(device, O_RDWR | O_CLOEXEC);
    if (drm_fd < 0) {
        GGML_LOG_ERROR("%s: failed to open %s\n", __func__, device);
        return -1;
    }

    struct drm_nvidia_gem_alloc_nvkms_memory_params params;
    memset(&params, 0, sizeof(params));
    params.memory_size  = size;
    params.block_linear = 0;
    params.compressible = 0;
    params.flags        = NV_GEM_ALLOC_NO_SCANOUT;

    if (ioctl(drm_fd, DRM_IOCTL_NVIDIA_GEM_ALLOC_NVKMS_MEMORY, &params) < 0) {
        GGML_LOG_ERROR("%s: DRM_NVIDIA_GEM_ALLOC_NVKMS_MEMORY failed: %s\n", __func__, strerror(errno));
        close(drm_fd);
        return -1;
    }

    struct drm_prime_handle prime = {
        /* .handle = */ params.handle,
        /* .flags  = */ DRM_CLOEXEC | DRM_RDWR,
        /* .fd     = */ 0,
    };

    if (ioctl(drm_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime) < 0) {
        GGML_LOG_ERROR("%s: DRM_IOCTL_PRIME_HANDLE_TO_FD failed: %s\n", __func__, strerror(errno));
        close(drm_fd);
        return -1;
    }

    close(drm_fd);
    return prime.fd;
}
#endif // GGML_DMABUF_NVIDIA

#ifdef GGML_DMABUF_AMDGPU
static int allocate_dmabuf_amdgpu(size_t size) {
    const char * device = getenv("GGML_DMABUF_AMDGPU_DEVICE");
    if (device == nullptr) {
        GGML_LOG_ERROR("%s: GGML_DMABUF_AMDGPU_DEVICE is not set\n", __func__);
        return -1;
    }

    const int drm_fd = open(device, O_RDWR | O_CLOEXEC);
    if (drm_fd < 0) {
        GGML_LOG_ERROR("%s: failed to open %s: %s\n", __func__, device, strerror(errno));
        return -1;
    }

    const char * numa_env = getenv("GGML_DMABUF_NUMA_NODE");
    if (!numa_env || !*numa_env) numa_env = getenv("GGML_VK_NUMA_NODE");
    const int numa_node = (numa_env && *numa_env) ? atoi(numa_env) : -1;
    bool numa_bound = false;
    if (numa_node >= 0 && numa_node < 64) {
        unsigned long mask = 1UL << numa_node;
        numa_bound = (syscall(SYS_set_mempolicy, MPOL_BIND, &mask, sizeof(mask) * 8) == 0);
    }
    union drm_amdgpu_gem_create params = {};
    params.in.bo_size = size;
    params.in.alignment = ggml_dmabuf_page_align(1);
    params.in.domains = AMDGPU_GEM_DOMAIN_GTT;
    params.in.domain_flags = AMDGPU_GEM_CREATE_EXPLICIT_SYNC;
    const int gem_rc = ioctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &params);
    if (numa_bound) {
        syscall(SYS_set_mempolicy, MPOL_DEFAULT, nullptr, 0);
    }
    if (gem_rc < 0) {
        GGML_LOG_ERROR("%s: DRM_IOCTL_AMDGPU_GEM_CREATE failed: %s\n", __func__, strerror(errno));
        close(drm_fd);
        return -1;
    }

    struct drm_prime_handle prime = {};
    prime.handle = params.out.handle;
    prime.flags = DRM_CLOEXEC | DRM_RDWR;
    if (ioctl(drm_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime) < 0) {
        GGML_LOG_ERROR("%s: DRM_IOCTL_PRIME_HANDLE_TO_FD failed: %s\n", __func__, strerror(errno));
        close(drm_fd);
        return -1;
    }
    close(drm_fd);
    return prime.fd;
}
#endif

int ggml_backend_dmabuf_alloc(size_t size, bool & manual_cache_sync) {
#if defined(__x86_64__) || defined(__i386__)
    // The x86 DMA API treats devices as coherent, but the NPU is not.
    manual_cache_sync = true;
#else
    manual_cache_sync = false;
#endif
    const char * heap = getenv("GGML_DMABUF_HEAP");
    if (heap == nullptr) {
        heap = "system";
    }
    if (strcmp(heap, "amdgpu") == 0) {
#ifdef GGML_DMABUF_AMDGPU
        manual_cache_sync = true;
        return allocate_dmabuf_amdgpu(size);
#else
        GGML_LOG_ERROR("%s: this build has no AMDGPU dma-buf allocator\n", __func__);
        return -1;
#endif
    }
    if (strcmp(heap, "nvidia") == 0) {
        manual_cache_sync = false;
#ifdef GGML_DMABUF_NVIDIA
        return allocate_dmabuf_nvidia(size);
#else
        GGML_LOG_ERROR("%s: this build has no NVIDIA dma-buf allocator\n", __func__);
        return -1;
#endif
    }
    return allocate_dmabuf_heap(heap, size);
}
