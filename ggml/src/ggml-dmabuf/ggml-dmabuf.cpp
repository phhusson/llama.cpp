#include "ggml-dmabuf.h"
#include "ggml-dmabuf-allocators.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#if defined(__x86_64__) || defined(__i386__)
#include <emmintrin.h>
#endif
#include <sys/syscall.h>
#include <unistd.h>
#ifndef MPOL_DEFAULT
#define MPOL_DEFAULT 0
#endif
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
struct dmabuf_scoped_numa_bind {
    bool active = false;
    dmabuf_scoped_numa_bind() {
        static const int node = []() -> int {
            const char * env = std::getenv("GGML_DMABUF_NUMA_NODE");
            if (!env || !*env) env = std::getenv("GGML_VK_NUMA_NODE");
            return (env && *env) ? std::atoi(env) : -1;
        }();
        if (node >= 0 && node < 64) {
            unsigned long mask = 1UL << node;
            if (syscall(SYS_set_mempolicy, MPOL_BIND, &mask, sizeof(mask) * 8) == 0) {
                active = true;
            }
        }
    }
    ~dmabuf_scoped_numa_bind() {
        if (active) {
            syscall(SYS_set_mempolicy, MPOL_DEFAULT, nullptr, 0);
        }
    }
};

//
// importers - consumers that import the dma-buf of a buffer, notified on alloc/free
//

struct ggml_backend_dmabuf_importer_entry {
    const struct ggml_backend_dmabuf_importer * importer;
    void * user_data;
};

static std::mutex g_dmabuf_importer_mutex;
static std::vector<ggml_backend_dmabuf_importer_entry> g_dmabuf_importers;

static std::vector<ggml_backend_dmabuf_importer_entry> ggml_backend_dmabuf_importers_snapshot() {
    std::lock_guard<std::mutex> lock(g_dmabuf_importer_mutex);
    return g_dmabuf_importers;
}

void ggml_backend_dmabuf_register_importer(const struct ggml_backend_dmabuf_importer * importer, void * user_data) {
    std::lock_guard<std::mutex> lock(g_dmabuf_importer_mutex);
    g_dmabuf_importers.push_back({ importer, user_data });
}

void ggml_backend_dmabuf_unregister_importer(const struct ggml_backend_dmabuf_importer * importer, void * user_data) {
    std::lock_guard<std::mutex> lock(g_dmabuf_importer_mutex);
    for (auto it = g_dmabuf_importers.begin(); it != g_dmabuf_importers.end(); ++it) {
        if (it->importer == importer && it->user_data == user_data) {
            g_dmabuf_importers.erase(it);
            break;
        }
    }
}

//
// buffer
//

struct ggml_backend_dmabuf_buffer_context {
    int    fd;
    void * ptr;
    bool manual_cache_sync;
};

static void ggml_backend_dmabuf_cpu_access(ggml_backend_buffer_t buffer, size_t offset, size_t size, bool write, bool begin) {
    GGML_ASSERT(buffer->buft == ggml_backend_dmabuf_buffer_type());
    GGML_ASSERT(offset <= buffer->size && size <= buffer->size - offset);
    if (size == 0) {
        return;
    }
    auto * ctx = static_cast<ggml_backend_dmabuf_buffer_context *>(buffer->context);
    dma_buf_sync sync = {};
    sync.flags = (begin ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) | (write ? DMA_BUF_SYNC_RW : DMA_BUF_SYNC_READ);
    if (begin) {
        int ret;
        do {
            ret = ioctl(ctx->fd, DMA_BUF_IOCTL_SYNC, &sync);
        } while (ret < 0 && (errno == EINTR || errno == EAGAIN));
        if (ret < 0) {
            GGML_ABORT("DMA_BUF_IOCTL_SYNC START failed: %s", strerror(errno));
        }
    }
    // Some exporters and DMA mappings omit maintenance for non-coherent importers.
    if (ctx->manual_cache_sync && (begin || write)) {
        const uintptr_t first = reinterpret_cast<uintptr_t>(ctx->ptr) + offset;
#if defined(__x86_64__) || defined(__i386__)
        const size_t line_size = 64;
        _mm_mfence();
        for (uintptr_t line = first & ~(uintptr_t(line_size) - 1); line < first + size; line += line_size) {
            _mm_clflush(reinterpret_cast<const void *>(line));
        }
        _mm_mfence();
#elif defined(__aarch64__)
        uint64_t ctr;
        asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
        const size_t line_size = size_t(4) << ((ctr >> 16) & 15);
        asm volatile("dsb sy" ::: "memory");
        for (uintptr_t line = first & ~(uintptr_t(line_size) - 1); line < first + size; line += line_size) {
            asm volatile("dc civac, %0" :: "r"(line) : "memory");
        }
        asm volatile("dsb sy" ::: "memory");
#else
        GGML_UNUSED(first);
        GGML_ABORT("DMA-BUF CPU cache maintenance is unsupported on this architecture");
#endif
    }
    if (!begin) {
        int ret;
        do {
            ret = ioctl(ctx->fd, DMA_BUF_IOCTL_SYNC, &sync);
        } while (ret < 0 && (errno == EINTR || errno == EAGAIN));
        if (ret < 0) {
            GGML_ABORT("DMA_BUF_IOCTL_SYNC END failed: %s", strerror(errno));
        }
    }
}

static void ggml_backend_dmabuf_buffer_begin_cpu_access(ggml_backend_buffer_t buffer, size_t offset, size_t size, bool write) {
    ggml_backend_dmabuf_cpu_access(buffer, offset, size, write, true);
}

static void ggml_backend_dmabuf_buffer_end_cpu_access(ggml_backend_buffer_t buffer, size_t offset, size_t size, bool write) {
    ggml_backend_dmabuf_cpu_access(buffer, offset, size, write, false);
}

static void ggml_backend_dmabuf_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_dmabuf_buffer_context * ctx = (ggml_backend_dmabuf_buffer_context *) buffer->context;
    for (const auto & entry : ggml_backend_dmabuf_importers_snapshot()) {
        entry.importer->remove(entry.user_data, ctx->fd);
    }
    munmap(ctx->ptr, buffer->size);
    close(ctx->fd);
    delete ctx;
}

static void * ggml_backend_dmabuf_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_dmabuf_buffer_context * ctx = (ggml_backend_dmabuf_buffer_context *) buffer->context;
    return ctx->ptr;
}

static void ggml_backend_dmabuf_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t buffer_offset = (char *) tensor->data - (char *) ggml_backend_dmabuf_buffer_get_base(buffer) + offset;
    ggml_backend_dmabuf_buffer_begin_cpu_access(buffer, buffer_offset, size, true);
    memset((char *) tensor->data + offset, value, size);
    ggml_backend_dmabuf_buffer_end_cpu_access(buffer, buffer_offset, size, true);
}

static void ggml_backend_dmabuf_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    dmabuf_scoped_numa_bind numa_guard;
    const size_t buffer_offset = (char *) tensor->data - (char *) ggml_backend_dmabuf_buffer_get_base(buffer) + offset;
    ggml_backend_dmabuf_buffer_begin_cpu_access(buffer, buffer_offset, size, true);
    memcpy((char *) tensor->data + offset, data, size);
    ggml_backend_dmabuf_buffer_end_cpu_access(buffer, buffer_offset, size, true);
}

static void ggml_backend_dmabuf_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t buffer_offset = (const char *) tensor->data - (const char *) ggml_backend_dmabuf_buffer_get_base(buffer) + offset;
    ggml_backend_dmabuf_buffer_begin_cpu_access(buffer, buffer_offset, size, false);
    memcpy(data, (const char *) tensor->data + offset, size);
    ggml_backend_dmabuf_buffer_end_cpu_access(buffer, buffer_offset, size, false);
}

static void ggml_backend_dmabuf_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    dmabuf_scoped_numa_bind numa_guard;
    ggml_backend_dmabuf_buffer_context * ctx = (ggml_backend_dmabuf_buffer_context *) buffer->context;
    ggml_backend_dmabuf_buffer_begin_cpu_access(buffer, 0, buffer->size, true);
    memset(ctx->ptr, value, buffer->size);
    ggml_backend_dmabuf_buffer_end_cpu_access(buffer, 0, buffer->size, true);
}

static const struct ggml_backend_buffer_i ggml_backend_dmabuf_buffer_i = {
    /* .free_buffer     = */ ggml_backend_dmabuf_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_dmabuf_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ ggml_backend_dmabuf_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_dmabuf_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_dmabuf_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_dmabuf_buffer_clear,
    /* .reset           = */ NULL,
};

//
// buffer type
//

static const char * ggml_backend_dmabuf_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return GGML_DMABUF_NAME;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_dmabuf_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    static size_t alignment = 0;
    if (alignment == 0) {
        const long page = sysconf(_SC_PAGESIZE);
        alignment = page > 0 ? (size_t) page : 4096;
    }
    return alignment;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_dmabuf_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    size = ggml_dmabuf_page_align(size == 0 ? 1 : size);

    bool manual_cache_sync;
    const int fd = ggml_backend_dmabuf_alloc(size, manual_cache_sync);
    if (fd < 0) {
        return nullptr;
    }

    void * ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        GGML_LOG_ERROR("%s: failed to mmap dma-buf of %zu bytes\n", __func__, size);
        close(fd);
        return nullptr;
    }

    ggml_backend_dmabuf_buffer_context * ctx = new ggml_backend_dmabuf_buffer_context {
        /* .fd  = */ fd,
        /* .ptr = */ ptr,
        /* .manual_cache_sync = */ manual_cache_sync,
    };

    for (const auto & entry : ggml_backend_dmabuf_importers_snapshot()) {
        entry.importer->add(entry.user_data, ptr, size, fd);
    }

    auto buffer = ggml_backend_buffer_init(buft, ggml_backend_dmabuf_buffer_i, ctx, size);
    // Clean allocator initialization before a non-coherent device can write.
    ggml_backend_dmabuf_buffer_begin_cpu_access(buffer, 0, size, true);
    ggml_backend_dmabuf_buffer_end_cpu_access(buffer, 0, size, true);
    return buffer;
}

static bool ggml_backend_dmabuf_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    // CPU access requires the buffer callbacks to maintain caches.
    return false;

    GGML_UNUSED(buft);
}

static struct ggml_backend_buffer_type ggml_backend_dmabuf_buffer_type_static = {
    /* .iface   = */ {
        /* .get_name         = */ ggml_backend_dmabuf_buffer_type_get_name,
        /* .alloc_buffer     = */ ggml_backend_dmabuf_buffer_type_alloc_buffer,
        /* .alloc_buffer_n   = */ NULL,
        /* .get_alignment    = */ ggml_backend_dmabuf_buffer_type_get_alignment,
        /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
        /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
        /* .get_alloc_size_n = */ NULL,
        /* .is_host          = */ ggml_backend_dmabuf_buffer_type_is_host,
    },
    /* .device   = */ NULL,
    /* .context  = */ NULL,
};

//
// buffer type / buffer introspection for other backends
//

ggml_backend_buffer_type_t ggml_backend_dmabuf_buffer_type(void) {
    return &ggml_backend_dmabuf_buffer_type_static;
}

int ggml_backend_dmabuf_buffer_fd(ggml_backend_buffer_t buffer) {
    if (buffer->buft != ggml_backend_dmabuf_buffer_type()) {
        return -1;
    }
    ggml_backend_dmabuf_buffer_context * ctx = (ggml_backend_dmabuf_buffer_context *) buffer->context;
    return ctx->fd;
}
