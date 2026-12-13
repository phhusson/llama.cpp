#include "ggml-amdxdna.h"
#include "ggml-amdxdna-q2.h"
#include "ggml-amdxdna-modmac-async.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-dmabuf.h"
#include "ggml-impl.h"

#include <nlohmann/json.hpp>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <cstdio>
#include <array>
#include <cerrno>
#include <cctype>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <dlfcn.h>
#include <linux/dma-buf.h>
#include <linux/sync_file.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>

static void amdxdna_require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static void amdxdna_ioctl(int fd, unsigned long request, void * data) {
    int result;
    do {
        result = ioctl(fd, request, data);
    } while (result < 0 && (errno == EINTR || errno == EAGAIN));
    if (result < 0) {
        throw std::system_error(errno, std::generic_category(), "AMDXDNA dma-buf ioctl");
    }
}

struct amdxdna_fd {
    int fd;
    explicit amdxdna_fd(int fd) : fd(fd) {}
    ~amdxdna_fd() { if (fd >= 0) { close(fd); } }
    amdxdna_fd(const amdxdna_fd &) = delete;
    amdxdna_fd & operator=(const amdxdna_fd &) = delete;
};

static void amdxdna_wait_fence(int fd) {
    if (fd < 0) {
        return;
    }
    pollfd pfd = { fd, POLLIN, 0 };
    int result;
    do {
        result = poll(&pfd, 1, -1);
    } while (result < 0 && errno == EINTR);
    amdxdna_require(result == 1 && (pfd.revents & POLLIN) && !(pfd.revents & (POLLERR | POLLNVAL)), "fence wait failed");
    sync_file_info info = {};
    amdxdna_ioctl(fd, SYNC_IOC_FILE_INFO, &info);
    amdxdna_require(info.status > 0, "fence completed with an error");
}

static std::string amdxdna_lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return std::tolower(c); });
    return value;
}

static ggml_type amdxdna_type(const std::string & name) {
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const auto type = static_cast<ggml_type>(i);
        const char * candidate = ggml_type_name(type);
        if (candidate && amdxdna_lower(candidate) == name && ggml_blck_size(type) > 0) {
            return type;
        }
    }
    throw std::runtime_error("unknown ggml type: " + name);
}

static double amdxdna_env_double(const char * name, double fallback) {
    const char * value = std::getenv(name);
    if (!value || !*value) {
        return fallback;
    }
    char * end = nullptr;
    const double result = std::strtod(value, &end);
    amdxdna_require(end != value && !*end && std::isfinite(result) && result >= 0, (std::string(name) + " must be a finite nonnegative number").c_str());
    return result;
}

// The NPU pays a fixed cost per operation (fences, XRT submission), so small matmuls stay on the GPU.
static bool amdxdna_worth_offloading(const ggml_tensor * op) {
    static const double min_macs = amdxdna_env_double("GGML_AMDXDNA_MIN_MACS", 3.5e10);
    static const double min_intensity = amdxdna_env_double("GGML_AMDXDNA_MIN_INTENSITY", 45);
    if (min_macs <= 0 && min_intensity <= 0) {
        return true;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * a = op->src[1];
    const bool indexed = op->op == GGML_OP_MUL_MAT_ID;
    const double k = w->ne[0];
    const double n = a->ne[indexed ? 2 : 1];
    const double m = w->ne[1];
    const double macs = m*n*k;
    // external traffic: bf16 weight read, f32 activation converted to bf16, f32 output
    const double bytes = 2*m*k + 4*n*k + 2*n*k + 4*n*m;
    return macs >= min_macs && macs/bytes >= min_intensity;
}

static bool amdxdna_metadata_op(const ggml_tensor * op) {
    return op->op == GGML_OP_NONE || op->op == GGML_OP_VIEW || op->op == GGML_OP_RESHAPE ||
           op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE;
}

static bool amdxdna_shared_tensor(const ggml_tensor * tensor) {
    auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    return !buffer || std::strcmp(ggml_backend_buft_name(buffer->buft), GGML_DMABUF_NAME) == 0;
}

struct amdxdna_config {
    struct dimension_range {
        int min, max, step;
        bool contains(int64_t value) const { return value >= min && value <= max && value % step == 0; }
    };
    std::string name, base, kernel_name;
    ggml_op operation;
    ggml_type weight_type, activation_type;
    int experts = 1, experts_used = 1, input_groups = 1;
    bool dynamic, command_stream;
    bool dense_bf16 = false, split_bf16 = false;
    bool blocked_bf16 = false;
    unsigned q2_groups = 0, q2_rows = 0, q2_columns = 0, q2_threshold = 0, q2_small_rows = 0;
    unsigned q2_vector_subgroup = 64;
    unsigned q2_version = 0;
    size_t a_bytes, b_bytes, c_bytes, command_bytes, ids_bytes = 0, ids_row_stride = 0;
    size_t instruction_bytes = 0;
    size_t max_words = 0;
    std::vector<uint32_t> static_instructions;
    dimension_range tokens, input_width, output_width;

    explicit amdxdna_config(const std::filesystem::path & path) : name(path.stem().string()), base((path.parent_path() / path.stem()).string()) {
        std::ifstream file(path);
        amdxdna_require(bool(file), "cannot open kernel manifest");
        const auto manifest = nlohmann::json::parse(file);
        const auto & version = manifest.at("schema_version");
        amdxdna_require(version.is_number_integer() && version == 3 && manifest.at("target") == "npu1", "unsupported kernel ABI");
        kernel_name = manifest.at("kernel_name").get<std::string>();
        amdxdna_require(!kernel_name.empty(), "empty XRT kernel name");
        const auto & p = manifest.at("parameters");
        auto dimension = [&](const char * key, int limit, int fallback = 0) {
            const auto value = p.value(key, nlohmann::json(fallback));
            amdxdna_require(value.is_number_integer() && value > 0 && value <= limit, "invalid kernel geometry");
            return value.get<int>();
        };
        const int M = dimension("M", 65536);
        const int K = dimension("K", 1048576);
        const int N = dimension("N", 1048576);
        weight_type = amdxdna_type(amdxdna_lower(p.at("quant").get<std::string>()));
        activation_type = amdxdna_type(manifest.value("activation_type", std::string("f32")));
        amdxdna_require(ggml_is_quantized(weight_type) || weight_type == GGML_TYPE_F32 || weight_type == GGML_TYPE_F16 || weight_type == GGML_TYPE_BF16,
                        "unsupported weight type");
        amdxdna_require(activation_type == GGML_TYPE_F32 || activation_type == GGML_TYPE_BF16, "unsupported activation type");
        const auto op = manifest.value("op", std::string("matmul"));
        amdxdna_require(op == "matmul" || op == "matmul_id", "unsupported kernel operation");
        operation = op == "matmul_id" ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT;
        if (operation == GGML_OP_MUL_MAT_ID) {
            experts = dimension("experts", 65536);
            experts_used = dimension("experts_used", experts);
            input_groups = dimension("input_groups", experts_used);
            amdxdna_require(experts_used % input_groups == 0, "invalid expert broadcast");
        }
        dynamic = manifest.contains("txn");
        command_stream = p.value("command_stream", false);
        amdxdna_require(!command_stream || dynamic, "command buffers require a TXN builder");
        tokens = { M, M, M };
        input_width = { K, K, K };
        output_width = { N, N, N };
        amdxdna_require(K % ggml_blck_size(weight_type) == 0, "input width is not a quant block multiple");
        if (dynamic) {
            auto range = [&](const char * key, int maximum, int tile) {
                const auto & value = manifest.at("dimensions").at(key);
                amdxdna_require(value.at("min").is_number_integer() && value.at("max").is_number_integer() && value.at("max") == maximum &&
                                value.at("step").is_number_integer() && value.at("step") > 0 && value.at("step") <= maximum &&
                                value.at("min") > 0 && value.at("min") <= maximum, "invalid dimension bounds");
                dimension_range result { value.at("min").get<int>(), maximum, value.at("step").get<int>() };
                amdxdna_require(result.step % tile == 0 && result.min % result.step == 0 && maximum % result.step == 0, "invalid dimension alignment");
                return result;
            };
            tokens = range("tokens", M, 1);
            input_width = range("input_width", K, ggml_blck_size(weight_type));
            output_width = range("output_width", N, 1);
        }
        amdxdna_require(p.at("math") == "bf16" && p.at("c_bf16") == false, "unsupported arithmetic ABI");
        const auto & arithmetic = manifest.at("arithmetic");
        amdxdna_require(arithmetic.at("multiply") == "BF16" && arithmetic.at("accumulate") == "F32" && arithmetic.at("output") == "F32",
                        "unsupported arithmetic");
        const auto & xrt = manifest.at("xrt");
        const bool indexed = operation == GGML_OP_MUL_MAT_ID;
        const auto & buffers = manifest.at("buffers");
        if (manifest.contains("preparation")) {
            const auto & preparation = manifest.at("preparation");
            auto integer = [&](const char * key, unsigned maximum) {
                const auto & value = preparation.at(key);
                amdxdna_require(value.is_number_integer() && value > 0 && value <= maximum, "invalid grouped Q2 geometry");
                return value.get<unsigned>();
            };
            q2_groups = integer("groups", 1024);
            q2_rows = integer("rows", 64);
            q2_columns = integer("columns", 160);
            split_bf16 = preparation.at("kind") == "bf16-split-v1";
            dense_bf16 = split_bf16 || preparation.at("kind") == "bf16-broadcast-v1";
            q2_threshold = dense_bf16 ? 0 : integer("threshold", 512);
            if (preparation.contains("small_expert_rows")) {
                amdxdna_require(!dense_bf16, "dense BF16 has no expert routing");
                q2_small_rows = integer("small_expert_rows", 8);
                amdxdna_require((q2_small_rows & (q2_small_rows - 1)) == 0, "invalid small expert threshold");
                amdxdna_require(std::filesystem::is_regular_file(base + ".vector.spv"), "missing grouped Q2 vector shader");
            }
            if (preparation.contains("vector_subgroup_size")) {
                q2_vector_subgroup = integer("vector_subgroup_size", 64);
                amdxdna_require(q2_small_rows && (q2_vector_subgroup == 32 || q2_vector_subgroup == 64), "invalid vector subgroup size");
            }
            const auto & kind = preparation.at("kind");
            q2_version = kind == "q2-grouped-v1" ? 1 : kind == "q2-grouped-v2" ? 2 : kind == "q2-grouped-v3" ? 3 : kind == "q2-joint-v1" ? 4 : 0;
            const bool gate = K == 2560 && N == 640 && input_groups == 1;
            const bool down = q2_version >= 2 && K == 640 && N == 2560 && input_groups == 10 && q2_rows == 64 && q2_columns == 80;
            if (dense_bf16) {
                amdxdna_require(!indexed && !dynamic && !command_stream && weight_type == GGML_TYPE_BF16 && activation_type == GGML_TYPE_F32 &&
                                M == 512 && K == 10240 && N == 320 && q2_groups == (split_bf16 ? 4u : 8u) && q2_rows == 64 && q2_columns == 80, "unsupported broadcast BF16 preparation");
            } else {
                amdxdna_require(q2_version && indexed && dynamic == (q2_version >= 3) && !command_stream && weight_type == GGML_TYPE_Q2_0 && activation_type == GGML_TYPE_F32 &&
                            (q2_version == 4 ? (M == 2372 || M == 4092 || M == 4096) && gate && q2_rows == 64 && q2_columns == 80 && !q2_small_rows : M == 512 && (gate || down)) && experts == 512 && experts_used == 10 && q2_groups % 4 == 0 &&
                            ((q2_rows == 64 && q2_columns == 80) || ((q2_rows == 16 || q2_rows == 32) && q2_columns == 160)), "unsupported grouped Q2 preparation");
                amdxdna_require(q2_version < 3 || (q2_rows == 64 && q2_columns == 80 && tokens.min == M && input_width.min == K && output_width.min == N), "unsupported shared Q2 shape");
            }
            const std::vector<const char *> shaders = q2_version == 4 ? std::vector<const char *>{".prep0.spv", ".prep1.spv", ".prep2.spv", ".prep3.spv", ".prep4.spv", ".prep5.spv"} : dense_bf16 ? std::vector<const char *>{".prep2.spv", ".prep3.spv", ".prep4.spv"} :
                                                                 std::vector<const char *>{".prep0.spv", ".prep1.spv", ".prep2.spv", ".prep3.spv", ".prep4.spv", ".cold.spv"};
            for (const char * suffix : shaders) {
                amdxdna_require(std::filesystem::is_regular_file(base + suffix), "missing preparation shader");
            }
        }
        if (indexed) {
            const auto stride = buffers.at(3).value("row_stride", nlohmann::json(experts_used * sizeof(int32_t)));
            amdxdna_require(stride.is_number_integer() && stride >= experts_used * sizeof(int32_t) && stride <= INT32_MAX,
                            "invalid IDs row stride");
            ids_row_stride = stride.get<size_t>();
            amdxdna_require(ids_row_stride % sizeof(int32_t) == 0, "unaligned IDs row stride");
        }
        amdxdna_require(xrt.at("opcode") == 3 && xrt.at("instruction_size_unit") == "bytes" &&
                        xrt.at("num_host_bos") == 3 + int(command_stream) + int(indexed && !q2_groups), "unsupported XRT ABI");
        a_bytes = size_t(M) * K * ggml_type_size(activation_type) * input_groups;
        b_bytes = size_t(N) * ggml_row_size(weight_type, K) * experts;
        c_bytes = size_t(M) * N * sizeof(float) * experts_used;
        ids_bytes = indexed ? size_t(M - 1) * ids_row_stride + experts_used * sizeof(int32_t) : 0;
        command_bytes = 0;
        if (command_stream) {
            const auto & bytes = buffers.back().at("bytes");
            amdxdna_require(bytes.is_number_integer() && bytes > 0 && bytes <= INT32_MAX, "invalid command buffer capacity");
            command_bytes = bytes.get<size_t>();
        }
        amdxdna_require(std::max({ a_bytes, b_bytes, c_bytes, ids_bytes }) <= INT32_MAX, "buffer capacity exceeds TXN address range");
        amdxdna_require(buffers.size() == size_t(3 + int(command_stream) + int(indexed)), "invalid kernel buffer count");
        const std::vector<size_t> sizes = indexed ? std::vector<size_t>{ a_bytes, b_bytes, c_bytes, ids_bytes, command_bytes } :
                                                   std::vector<size_t>{ a_bytes, b_bytes, c_bytes, command_bytes };
        for (size_t i = 0; i < buffers.size(); ++i) {
            amdxdna_require(buffers[i].at("bytes") == sizes[i] && buffers[i].at("argument") == i + 3, "invalid kernel buffer capacity or argument");
            const std::string dtype = buffers[i].at("dtype");
            const std::string layout = buffers[i].at("layout");
            if (i == 1) {
                blocked_bf16 = layout == "bf16-n4-k8";
                amdxdna_require(dtype == "uint8" && (layout == "ggml-contiguous" || (blocked_bf16 && weight_type == GGML_TYPE_BF16 && !indexed && activation_type == GGML_TYPE_BF16)), "unsupported weight layout");
            } else if (i < 3 || (indexed && i == 3)) {
                const char * expected = i == 0 && activation_type == GGML_TYPE_BF16 ? "bf16" : indexed && i == 3 ? "int32" : "float32";
                amdxdna_require(dtype == expected && layout == "row-major", "unsupported tensor layout");
            } else {
                amdxdna_require(dtype == "uint8" && !layout.empty(), "invalid command layout");
            }
        }
        amdxdna_require(std::filesystem::is_regular_file(base + ".xclbin"), "missing xclbin");
        if (dynamic) {
            const auto & txn = manifest.at("txn");
            amdxdna_require(txn.contains("commands_symbol") == command_stream, "command builder declaration mismatch");
            if (command_stream) {
                amdxdna_require(txn.at("commands_symbol") == "npu_build_commands", "unsupported command builder ABI");
            }
            auto arguments = nlohmann::json::array({"tokens", "output_width", "input_width"});
            if (indexed) {
                for (const char * key : { "experts", "experts_used", "input_groups" }) { arguments.push_back(key); }
            }
            amdxdna_require(txn.at("symbol") == "npu_build_txn" && txn.at("arguments") == arguments &&
                            txn.at("max_words").is_number_integer() && txn.at("max_words") > 0 && txn.at("max_words") <= (1 << 24), "unsupported TXN builder ABI");
            amdxdna_require(std::filesystem::is_regular_file(base + ".txn.so"), "missing TXN builder");
            max_words = txn.at("max_words").get<size_t>();
        } else {
            std::ifstream instructions(base + ".bin", std::ios::binary | std::ios::ate);
            amdxdna_require(instructions && instructions.tellg() > 0 && instructions.tellg() <= (1 << 26) &&
                            size_t(instructions.tellg()) % sizeof(uint32_t) == 0, "invalid static instruction file");
            static_instructions.resize(size_t(instructions.tellg()) / sizeof(uint32_t));
            instructions.seekg(0);
            amdxdna_require(bool(instructions.read(reinterpret_cast<char *>(static_instructions.data()), static_instructions.size() * sizeof(uint32_t))), "cannot read static instructions");
            instruction_bytes = static_instructions.size() * sizeof(uint32_t);
        }
    }

    bool supports(const ggml_tensor * op) const {
        const bool indexed = operation == GGML_OP_MUL_MAT_ID;
        if (ggml_is_empty(op) || op->op != operation || op->type != GGML_TYPE_F32 || !op->src[0] || !op->src[1]) {
            return false;
        }
        const int acc = ggml_get_op_params_i32(op, 0);
        const int src = ggml_get_op_params_i32(op, 3);
        const bool acc_supported = acc == GGML_PREC_UNDEFINED || acc == GGML_PREC_BF16 || acc == GGML_PREC_F32 || acc == GGML_PREC_F16;
        const bool src_supported = src == GGML_PREC_UNDEFINED || src == GGML_PREC_Q8 || src == GGML_PREC_Q4 || src == GGML_PREC_BF16 || src == GGML_PREC_F16;
        if (!acc_supported || !src_supported || ggml_get_op_params_i32(op, 1) != GGML_HINT_NONE) {
            return false;
        }
        if (q2_groups && !dense_bf16 && acc != GGML_PREC_UNDEFINED && acc != GGML_PREC_F16) return false;
        const auto * w = op->src[0];
        const auto * a = op->src[1];
        if (blocked_bf16 != (std::strncmp(w->name, "npu_b4k8.", 9) == 0)) return false;
        if (!amdxdna_shared_tensor(w) || !amdxdna_shared_tensor(op)) return false;
        const bool convert = a->type == GGML_TYPE_F32 && activation_type == GGML_TYPE_BF16 && ggml_backend_dev_by_name("Vulkan0") != nullptr;
        // a contiguous BF16 kernel can read a quantized weight through the Vulkan dequant copy
        const bool convert_weight = weight_type == GGML_TYPE_BF16 && !blocked_bf16 && w->type != GGML_TYPE_BF16 &&
                                    ggml_is_quantized(w->type) && ggml_backend_dev_by_name("Vulkan0") != nullptr;
        if ((w->type != weight_type && !convert_weight) || (a->type != activation_type && !convert) || !ggml_is_contiguous(w) || !ggml_is_contiguous(a) || !ggml_is_contiguous(op) ||
            w->ne[3] != 1 || a->ne[3] != 1 || op->ne[3] != 1 || w->ne[0] != a->ne[0] || w->ne[1] != op->ne[0] || w->ne[2] != experts) {
            return false;
        }
        if (indexed) {
            const auto * ids = op->src[2];
            if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || (ids->ne[1] > 1 && ids->nb[1] != ids_row_stride) ||
                ggml_nbytes(ids) > ids_bytes || ids->ne[0] != experts_used || ids->ne[1] != a->ne[2] ||
                ids->ne[2] != 1 || ids->ne[3] != 1 || a->ne[1] != input_groups || op->ne[1] != experts_used || op->ne[2] != a->ne[2]) {
                return false;
            }
        } else if (a->ne[2] != 1 || op->ne[2] != 1 || op->ne[1] != a->ne[1]) {
            return false;
        }
        return tokens.contains(a->ne[indexed ? 2 : 1]) && input_width.contains(w->ne[0]) && output_width.contains(w->ne[1]) &&
               size_t(ggml_nelements(a)) * ggml_type_size(activation_type) <= a_bytes && ggml_nbytes(w) <= b_bytes && ggml_nbytes(op) <= c_bytes &&
               amdxdna_worth_offloading(op);
    }
};

static std::string amdxdna_trim(const std::string & value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    return first == std::string::npos ? "" : value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

// Split a dense matmul between the NPU and the GPU along the token dimension. The NPU computes the
// first tokens and Vulkan the rest, writing disjoint ranges of the same dma-buf output.
// Split fraction for one weight shape. "auto" uses the fractions measured from the per-shape GPU
// (Vulkan Q8_0) and NPU (bf16) rates; otherwise the env accepts "KxN=f[,KxN=f...][,fallback]".
static double amdxdna_split_fraction(const ggml_tensor * w) {
    static const struct { int64_t k, n; double fraction; } measured[] = {
        { 2048,  8192, 0.33  }, // gpu ~5.7, npu ~2.3 TFLOPS concurrent
        { 2048, 12288, 0.33  }, // gpu ~5.8, npu ~2.3 TFLOPS concurrent
        { 4096,  2048, 0.34  }, // gpu ~5.5, npu ~2.2 TFLOPS concurrent
        {  256,  8192, 0.375 }, // hc_up
        { 2048,   512, 0.33  }, // shexp gate/up
        {  512,  2048, 0.34  }, // shexp down
    };
    static const std::string spec = [] {
        const char * value = getenv("GGML_AMDXDNA_SPLIT");
        return value ? std::string(value) : std::string();
    }();
    if (spec.empty() || spec == "0") {
        return 0.0;
    }
    if (spec == "auto") {
        for (const auto & entry : measured) {
            if (w->ne[0] == entry.k && w->ne[1] == entry.n) {
                return entry.fraction;
            }
        }
        return 0.375;
    }
    double fallback = 0.0;
    size_t pos = 0;
    while (pos < spec.size()) {
        const size_t end = spec.find(',', pos);
        const std::string item = spec.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        pos = end == std::string::npos ? spec.size() : end + 1;
        const size_t equal = item.find('=');
        if (equal == std::string::npos) {
            fallback = std::strtod(item.c_str(), nullptr);
            continue;
        }
        long long k = 0, n = 0;
        if (std::sscanf(item.c_str(), "%lldx%lld=", &k, &n) == 2 && w->ne[0] == k && w->ne[1] == n) {
            return std::strtod(item.c_str() + equal + 1, nullptr);
        }
    }
    return fallback;
}

static int amdxdna_split_tokens(const struct amdxdna_config * config, const ggml_tensor * op, int M) {
    if (op->op != GGML_OP_MUL_MAT || config->weight_type != GGML_TYPE_BF16 ||
        config->blocked_bf16 || config->q2_groups || config->split_bf16 || !config->tokens.contains(M)) {
        return 0;
    }
    const double fraction = amdxdna_split_fraction(op->src[0]);
    if (fraction <= 0) {
        return 0;
    }
    int tokens = int(std::lround(M * fraction / 256.0)) * 256;
    if (tokens > M - 256) tokens = M - 256;
    return tokens >= 256 ? tokens : 0;
}

static bool amdxdna_is_modmac_op(const ggml_tensor * op);

struct amdxdna_registry {
    std::map<std::string, amdxdna_config> kernels;
    std::map<std::string, std::string> assignments;

    amdxdna_registry() = default;

    amdxdna_registry(const char * directory, const char * ini) {
        for (const auto & entry : std::filesystem::directory_iterator(directory)) {
            if (entry.is_regular_file() && entry.path().extension() == ".json") {
                try {
                    amdxdna_config config(entry.path());
                    const auto name = config.name;
                    kernels.emplace(name, std::move(config));
                } catch (const std::exception & e) {
                    GGML_LOG_WARN("AMDXDNA: ignoring %s: %s\n", entry.path().filename().c_str(), e.what());
                }
            }
        }
        std::ifstream file(ini);
        amdxdna_require(bool(file), "cannot open GGML_AMDXDNA_CONFIG");
        std::string section, line;
        bool assigned = true;
        while (std::getline(file, line)) {
            line = amdxdna_trim(line);
            if (line.empty() || line[0] == '#' || line[0] == ';') { continue; }
            if (line.front() == '[' && line.back() == ']') {
                amdxdna_require(assigned, "INI section has no kernel assignment");
                section = line.substr(1, line.size() - 2);
                amdxdna_require(!section.empty() && assignments.count(section) == 0, "empty or duplicate INI section");
                assigned = false;
            } else {
                const auto equal = line.find('=');
                amdxdna_require(!section.empty() && !assigned && equal != std::string::npos && amdxdna_trim(line.substr(0, equal)) == "kernel", "invalid INI assignment");
                const auto kernel = amdxdna_trim(line.substr(equal + 1));
                amdxdna_require(kernel.empty() || kernels.count(kernel), "INI references a missing or invalid kernel");
                assignments.emplace(section, kernel);
                assigned = true;
            }
        }
        amdxdna_require(assigned, "INI section has no kernel assignment");
    }

    const amdxdna_config * select(const ggml_tensor * op) const {
        if (op->op == GGML_OP_GLU) {
            const auto * gate = op->src[0];
            const auto * up = op->src[1];
            if (ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(op, 1) || !gate || !up || gate == up ||
                gate->op != GGML_OP_MUL_MAT_ID || up->op != gate->op || gate->src[1] != up->src[1] || gate->src[2] != up->src[2] ||
                std::memcmp(gate->op_params, up->op_params, sizeof(gate->op_params)) || !ggml_are_same_shape(gate, up) ||
                !ggml_are_same_shape(op, gate) || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || !amdxdna_shared_tensor(op)) return nullptr;
            const auto * candidate = select(gate);
            return candidate && candidate->q2_version == 4 && select(up) == candidate ? candidate : nullptr;
        }
        if ((op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) || !op->src[0] || !op->src[1]) { return nullptr; }
        const auto * w = op->src[0];
        const auto * a = op->src[1];
        auto it = assignments.find(w->name);
        if (it == assignments.end()) {
            const bool indexed = op->op == GGML_OP_MUL_MAT_ID;
            std::string key = "mm:" + amdxdna_lower(ggml_type_name(w->type)) + (indexed ? ":matmul_id:" : ":matmul:") +
                              std::to_string(w->ne[0]) + "x" + std::to_string(w->ne[1]) + "x" + std::to_string(a->ne[indexed ? 2 : 1]);
            if (indexed) {
                if (!op->src[2]) { return nullptr; }
                key += "x" + std::to_string(w->ne[2]) + "x" + std::to_string(op->src[2]->ne[0]) + "x" + std::to_string(a->ne[1]);
            }
            it = assignments.find(key);
        }
        if (it == assignments.end() || it->second.empty()) { return nullptr; }
        const auto & config = kernels.at(it->second);
        return config.supports(op) ? &config : nullptr;
    }

    bool supports(const ggml_tensor * op) const {
        return !ggml_is_empty(op) && (amdxdna_metadata_op(op) || amdxdna_is_modmac_op(op) || select(op) != nullptr);
    }
};

static bool amdxdna_is_modmac_op(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_MAP_CUSTOM3 || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    ggml_map_custom3_op_params params{};
    std::memcpy(&params, op->op_params, sizeof(params));
    return params.fun == ggml_amdxdna_modmac_moe_op && ggml_amdxdna_modmac_available();
}

static const amdxdna_registry * amdxdna_configuration() {
    static const std::unique_ptr<amdxdna_registry> registry = []() {
        std::unique_ptr<amdxdna_registry> result;
        const char * directory = getenv("GGML_AMDXDNA_KERNELS_DIR");
        const char * ini = getenv("GGML_AMDXDNA_CONFIG");
        if (directory && *directory && ini && *ini) {
            try {
                result.reset(new amdxdna_registry(directory, ini));
            } catch (const std::exception & e) {
                GGML_LOG_ERROR("AMDXDNA: %s\n", e.what());
            }
        } else if (ggml_amdxdna_modmac_available()) {
            result.reset(new amdxdna_registry());
        }
        return result;
    }();
    return registry.get();
}

struct amdxdna_dmabuf {
    ggml_backend_buffer_type_t buft = ggml_backend_dmabuf_buffer_type();
    decltype(&ggml_backend_dmabuf_buffer_fd) buffer_fd = ggml_backend_dmabuf_buffer_fd;
    decltype(&ggml_backend_dmabuf_register_importer) register_importer = ggml_backend_dmabuf_register_importer;
    decltype(&ggml_backend_dmabuf_unregister_importer) unregister_importer = ggml_backend_dmabuf_unregister_importer;

    ggml_backend_buffer_t buffer(const ggml_tensor * tensor) const {
        auto result = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        amdxdna_require(result && result->buft == buft && tensor->data, "tensor is not backed by DMA_BUF");
        const uintptr_t base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(result));
        const uintptr_t data = reinterpret_cast<uintptr_t>(tensor->data);
        amdxdna_require(data >= base && data - base <= result->size && ggml_nbytes(tensor) <= result->size - (data - base), "tensor exceeds DMA_BUF allocation");
        return result;
    }
};

struct amdxdna_conversion {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    ggml_tensor * source = nullptr;
    ggml_tensor * output = nullptr;
    ggml_cgraph * graph = nullptr;
    std::shared_ptr<amdxdna_fd> last_use;

    amdxdna_conversion(const ggml_tensor * input, ggml_type type, const amdxdna_dmabuf & dmabuf) {
        context.reset(ggml_init({4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
        amdxdna_require(context != nullptr, "conversion context allocation failed");
        source = ggml_new_tensor(context.get(), input->type, GGML_MAX_DIMS, input->ne);
        bind(input);
        if (ggml_is_quantized(input->type)) {
            // the Vulkan dequant copy handles every quant type; cast only covers float types
            output = ggml_cpy(context.get(), source, ggml_new_tensor(context.get(), type, GGML_MAX_DIMS, input->ne));
        } else {
            output = ggml_cast(context.get(), source, type);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(context.get(), dmabuf.buft));
        amdxdna_require(buffer != nullptr, "conversion buffer allocation failed");
        graph = ggml_new_graph(context.get());
        ggml_build_forward_expand(graph, output);
    }

    void bind(const ggml_tensor * input) {
        source->data = input->data;
        source->buffer = input->view_src ? input->view_src->buffer : input->buffer;
    }

};

struct amdxdna_converter {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{nullptr, ggml_backend_free};
    std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)> event{nullptr, ggml_backend_event_free};
    std::map<std::array<int64_t, GGML_MAX_DIMS + 2>, std::vector<std::unique_ptr<amdxdna_conversion>>> buffers;

    void initialize() {
        if (backend) return;
        backend.reset(ggml_backend_init_by_name("Vulkan0", nullptr));
        amdxdna_require(backend != nullptr, "Vulkan activation conversion is unavailable");
        event.reset(ggml_backend_event_new(ggml_backend_get_device(backend.get())));
        amdxdna_require(event != nullptr, "Vulkan conversion events are unavailable");
    }

    void record(ggml_backend_t producer, std::vector<std::shared_ptr<amdxdna_fd>> & dependencies) {
        ggml_backend_event_record(event.get(), producer);
        std::unique_ptr<ggml_backend_fence, decltype(&ggml_backend_fence_free)> fence(ggml_backend_event_export_fence(producer, event.get()), ggml_backend_fence_free);
        amdxdna_require(fence != nullptr, "Vulkan conversion cannot export completion");
        const int fd = ggml_backend_fence_fd(fence.get());
        if (fd >= 0) {
            auto completion = std::make_shared<amdxdna_fd>(dup(fd));
            amdxdna_require(completion->fd >= 0, "cannot duplicate conversion completion");
            dependencies.push_back(std::move(completion));
        }
    }

    void wait(int dependency) {
        if (dependency < 0) return;
        const int fd = dup(dependency);
        amdxdna_require(fd >= 0, "cannot duplicate conversion dependency");
        std::unique_ptr<ggml_backend_fence, decltype(&ggml_backend_fence_free)> fence(ggml_backend_fence_init(fd), ggml_backend_fence_free);
        amdxdna_require(ggml_backend_fence_wait(backend.get(), fence.get()), "Vulkan conversion cannot import dependency");
    }

    void wait(const std::shared_ptr<amdxdna_fd> & dependency) {
        if (dependency) wait(dependency->fd);
    }

    // Quantized weights are converted once into a private BF16 buffer, then reused by every job.
    amdxdna_conversion & prepare_weight(const ggml_tensor * input, ggml_type type, const amdxdna_dmabuf & dmabuf,
                                        std::map<const ggml_tensor *, std::unique_ptr<amdxdna_conversion>> & cache) {
        initialize();
        auto found = cache.find(input);
        if (found != cache.end()) {
            return *found->second;
        }
        found = cache.emplace(input, std::make_unique<amdxdna_conversion>(input, type, dmabuf)).first;
        auto & conversion = *found->second;
        amdxdna_require(ggml_backend_supports_op(backend.get(), conversion.output), "Vulkan does not support weight conversion");
        amdxdna_require(ggml_backend_graph_compute_async(backend.get(), conversion.graph) == GGML_STATUS_SUCCESS, "Vulkan weight conversion failed");
        ggml_backend_synchronize(backend.get());
        return conversion;
    }

    amdxdna_conversion & prepare(const ggml_tensor * input, ggml_type type, const amdxdna_dmabuf & dmabuf,
                                  std::vector<std::shared_ptr<amdxdna_fd>> & dependencies) {
        initialize();
        std::array<int64_t, GGML_MAX_DIMS + 2> shape;
        std::copy_n(input->ne, GGML_MAX_DIMS, shape.begin());
        shape[GGML_MAX_DIMS] = input->type;
        shape[GGML_MAX_DIMS + 1] = type;
        auto & pool = buffers[shape];
        amdxdna_conversion * chosen = nullptr;
        for (auto & slot : pool) {
            if (!slot->last_use || slot->last_use->fd < 0) {
                chosen = slot.get();
                break;
            }
            pollfd pfd{slot->last_use->fd, POLLIN, 0};
            if (poll(&pfd, 1, 0) == 1 && (pfd.revents & POLLIN)) {
                chosen = slot.get();
                break;
            }
        }
        if (!chosen) {
            if (pool.size() < 2) {
                pool.push_back(std::make_unique<amdxdna_conversion>(input, type, dmabuf));
                chosen = pool.back().get();
            } else {
                // Rotate oldest slot to the back so back-to-back same-shape ops ping-pong.
                std::rotate(pool.begin(), pool.begin() + 1, pool.end());
                chosen = pool.back().get();
            }
        }
        auto & conversion = *chosen;
        conversion.bind(input);
        amdxdna_require(ggml_backend_supports_op(backend.get(), conversion.output), "Vulkan does not support activation conversion");
        for (const auto & dependency : dependencies) wait(dependency);
        // Keep a new cast from overwriting activations still read by the NPU.
        wait(conversion.last_use);
        amdxdna_require(ggml_backend_graph_compute_async(backend.get(), conversion.graph) == GGML_STATUS_SUCCESS, "Vulkan activation conversion failed");
        record(backend.get(), dependencies);
        return conversion;
    }


};

struct amdxdna_library {
    void * handle = nullptr;
    ~amdxdna_library() { if (handle) { dlclose(handle); } }
};

struct amdxdna_import {
    xrt::bo bo;
    std::map<std::pair<size_t, size_t>, xrt::bo> views;
};

struct amdxdna_job {
    xrt::bo input, weights, output, instructions, commands, ids;
    xrt::run run;
    std::shared_ptr<amdxdna_q2_packet> q2_packet;
    std::shared_ptr<amdxdna_fd> fence;
    std::shared_ptr<amdxdna_fd> gpu_fence;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> gpu_graph_context{nullptr, ggml_free};
    bool submitted = false;
    bool complete = false;

    explicit amdxdna_job(const xrt::kernel & kernel) : run(kernel) {}

    void finish() {
        if (!submitted || complete) {
            return;
        }
        amdxdna_require(run.wait() == ERT_CMD_STATE_COMPLETED, "XRT command failed");
        if (fence) {
            amdxdna_wait_fence(fence->fd);
        }
        complete = true;
    }

    ~amdxdna_job() {
        try {
            finish();
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("AMDXDNA: %s\n", e.what());
        }
    }
};

struct amdxdna_event {
    std::vector<std::shared_ptr<amdxdna_job>> jobs;
    std::vector<std::shared_ptr<amdxdna_fd>> dependencies;
    std::unique_ptr<amdxdna_fd> exported;

    void synchronize() {
        for (auto & job : jobs) {
            job->finish();
            if (job->gpu_fence) amdxdna_wait_fence(job->gpu_fence->fd);
        }
        for (auto & fence : dependencies) {
            amdxdna_wait_fence(fence->fd);
        }
    }
};

struct amdxdna_program {
    xrt::bo instructions, commands;
    uint32_t instruction_bytes;
};

struct amdxdna_execution {
    const amdxdna_config & config;
    xrt::device & device;
    xrt::hw_context hw_context;
    xrt::kernel kernel;
    amdxdna_library library;
    int (*build_txn)(const int32_t *, uint32_t *, size_t) = nullptr;
    int (*build_commands)(const int32_t *, uint8_t *, size_t) = nullptr;
    std::map<std::array<int, 3>, amdxdna_program> programs;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> routing_buffer{nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> cold_context{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> cold_buffer{nullptr, ggml_backend_buffer_free};
    std::array<ggml_tensor *, 2> cold_outputs{};
    std::shared_ptr<amdxdna_q2> q2;
    xrt::bo q2_bo;

    amdxdna_execution(const amdxdna_config & config, xrt::device & device, std::map<std::string, xrt::hw_context> & contexts, const amdxdna_dmabuf & dmabuf) : config(config), device(device) {
        xrt::xclbin binary(config.base + ".xclbin");
        const auto uuid = binary.get_uuid();
        auto found = contexts.find(uuid.to_string());
        if (found == contexts.end()) {
            device.register_xclbin(binary);
            found = contexts.emplace(uuid.to_string(), xrt::hw_context(device, uuid)).first;
            GGML_LOG_DEBUG("AMDXDNA: created hardware context %s\n", uuid.to_string().c_str());
        }
        hw_context = found->second;
        kernel = xrt::kernel(hw_context, config.kernel_name);
        if (config.q2_groups) {
            if (config.q2_version == 4) {
                const size_t metadata = (512 + 512 * size_t(config.tokens.max) + config.q2_groups * 2 + 1) * 4;
                routing_buffer.reset(ggml_backend_buft_alloc_buffer(dmabuf.buft, (metadata + 255) / 256 * 256 + size_t(config.tokens.max) * 10 * 4));
                amdxdna_require(bool(routing_buffer), "joint routing allocation failed");
            }
            q2 = std::make_shared<amdxdna_q2>(config.base, config.q2_groups, config.q2_rows, config.q2_columns, config.q2_threshold, config.ids_row_stride / 4,
                                            config.input_width.max, config.output_width.max, config.input_groups, config.q2_version, config.q2_small_rows, config.q2_vector_subgroup, config.dense_bf16, config.tokens.max, routing_buffer ? dmabuf.buffer_fd(routing_buffer.get()) : -1, routing_buffer ? routing_buffer->size : 0);
            q2_bo = xrt::bo(device, q2->fd());
        }
        if (config.dynamic) {
            library.handle = dlopen((config.base + ".txn.so").c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!library.handle) {
                throw std::runtime_error(std::string("cannot load TXN builder: ") + dlerror());
            }
            build_txn = reinterpret_cast<decltype(build_txn)>(dlsym(library.handle, "npu_build_txn"));
            amdxdna_require(build_txn != nullptr, "TXN builder symbol is missing");
            if (config.command_stream) {
                build_commands = reinterpret_cast<decltype(build_commands)>(dlsym(library.handle, "npu_build_commands"));
                amdxdna_require(build_commands != nullptr, "command builder symbol is missing");
            }
        }
    }

    const amdxdna_program & program(int M, int N, int K) {
        const std::array<int, 3> shape = { M, N, K };
        auto found = programs.find(shape);
        if (found != programs.end()) {
            return found->second;
        }
        amdxdna_program result;
        const size_t bytes = config.dynamic ? config.max_words * sizeof(uint32_t) : config.instruction_bytes;
        result.instructions = xrt::bo(device, bytes, xrt::bo::flags::cacheable, kernel.group_id(1));
        const int32_t args[] = { M, N, K, config.experts, config.experts_used, config.input_groups };
        if (config.dynamic) {
            const int count = build_txn(args, result.instructions.map<uint32_t *>(), config.max_words);
            amdxdna_require(count > 0 && size_t(count) <= config.max_words, "TXN builder returned an invalid instruction count");
            result.instruction_bytes = uint32_t(count) * sizeof(uint32_t);
        } else {
            memcpy(result.instructions.map<void *>(), config.static_instructions.data(), bytes);
            result.instruction_bytes = uint32_t(bytes);
        }
        result.instructions.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        if (config.command_stream) {
            result.commands = xrt::bo(device, config.command_bytes, xrt::bo::flags::host_only, kernel.group_id(config.operation == GGML_OP_MUL_MAT_ID ? 7 : 6));
            const int count = build_commands(args, result.commands.map<uint8_t *>(), config.command_bytes);
            amdxdna_require(count > 0 && size_t(count) == config.command_bytes, "command builder returned an invalid byte count");
            result.commands.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        return programs.emplace(shape, std::move(result)).first->second;
    }
};

struct amdxdna_context {
    const amdxdna_registry & config;
    xrt::device device{0};
    amdxdna_dmabuf dmabuf;
    amdxdna_converter converter;
    bool profile_q2 = false;
    std::mutex imports_mutex;
    std::map<int, amdxdna_import> imports;
    std::vector<std::weak_ptr<amdxdna_q2>> q2_contexts;
    std::vector<std::shared_ptr<amdxdna_job>> jobs;
    std::vector<std::shared_ptr<amdxdna_fd>> dependencies;
    std::vector<std::shared_ptr<ggml_context>> fallback_graphs;
    uint64_t joint_calls = 0;
    uint64_t gpu_joint_calls = 0;
    uint64_t gpu_group_calls = 0;
    std::map<std::string, xrt::hw_context> hw_contexts;
    std::map<std::string, std::unique_ptr<amdxdna_execution>> executions;
    std::map<const ggml_tensor *, std::unique_ptr<amdxdna_conversion>> weight_bf16;
    const ggml_backend_dmabuf_importer importer = {
        [](void *, void *, size_t, int) {},
        [](void * data, int fd) {
            auto * ctx = static_cast<amdxdna_context *>(data);
            std::lock_guard<std::mutex> lock(ctx->imports_mutex);
            ctx->imports.erase(fd);
            amdxdna_modmac_async_release_fd(fd);
            for (auto & context : ctx->q2_contexts) if (auto q2 = context.lock()) q2->release(fd);
        },
    };

    explicit amdxdna_context(const amdxdna_registry & config) : config(config) {
        const char * profile = std::getenv("GGML_AMDXDNA_Q2_PROFILE");
        profile_q2 = profile && *profile;
        for (const auto & assignment : config.assignments) {
            if (!assignment.second.empty() && (config.kernels.at(assignment.second).split_bf16 || config.kernels.at(assignment.second).q2_version == 4)) {
                converter.initialize();
                break;
            }
        }
        dmabuf.register_importer(&importer, this);
    }

    ~amdxdna_context() {
        try {
            synchronize();
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("AMDXDNA: %s\n", e.what());
        }
        converter.buffers.clear();
        weight_bf16.clear();
        if (joint_calls) GGML_LOG_INFO("AMDXDNA: joint gate/up calls=%llu\n", (unsigned long long) joint_calls);
        if (gpu_joint_calls) GGML_LOG_INFO("AMDXDNA: GPU fallback gate/up calls=%llu\n", (unsigned long long) gpu_joint_calls);
        if (gpu_group_calls) GGML_LOG_INFO("AMDXDNA: GPU grouped gate/up calls=%llu\n", (unsigned long long) gpu_group_calls);
        dmabuf.unregister_importer(&importer, this);
    }

    std::pair<xrt::bo, int> tensor_bo(const ggml_tensor * tensor) {
        auto buffer = dmabuf.buffer(tensor);
        const int fd = dmabuf.buffer_fd(buffer);
        amdxdna_require(fd >= 0, "missing DMA_BUF file descriptor");
        const size_t offset = uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer));
        const auto key = std::make_pair(offset, ggml_nbytes(tensor));
        std::lock_guard<std::mutex> lock(imports_mutex);
        auto found = imports.find(fd);
        if (found == imports.end()) {
            found = imports.emplace(fd, amdxdna_import { xrt::bo(device, fd), {} }).first;
        }
        auto & imported = found->second;
        auto view = imported.views.find(key);
        if (view == imported.views.end()) {
            view = imported.views.emplace(key, xrt::bo(imported.bo, key.second, offset)).first;
        }
        return { view->second, fd };
    }

    void synchronize() {
        if (converter.backend) ggml_backend_synchronize(converter.backend.get());
        amdxdna_modmac_async_synchronize();
        for (auto & job : jobs) { job->finish(); }
        for (auto & fence : dependencies) { amdxdna_wait_fence(fence->fd); }
        jobs.clear();
        fallback_graphs.clear();
        dependencies.clear();
    }

    void compute_vulkan(ggml_tensor * node, bool joint = false) {
        converter.initialize();
        auto context = std::shared_ptr<ggml_context>(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}), ggml_free);
        amdxdna_require(bool(context), "Vulkan fallback graph allocation failed");
        std::map<ggml_tensor *, ggml_tensor *> aliases;
        auto alias = [&](ggml_tensor * original) {
            auto found = aliases.find(original);
            if (found != aliases.end()) return found->second;
            auto * tensor = ggml_dup_tensor(context.get(), original);
            std::memcpy(tensor->nb, original->nb, sizeof(tensor->nb));
            tensor->data = original->data;
            tensor->buffer = original->view_src ? original->view_src->buffer : original->buffer;
            aliases.emplace(original, tensor);
            return tensor;
        };
        auto operation = [&](ggml_tensor * original) {
            auto * tensor = alias(original);
            tensor->op = original->op;
            std::memcpy(tensor->op_params, original->op_params, sizeof(tensor->op_params));
            for (unsigned i = 0; i < GGML_MAX_SRC; ++i) if (original->src[i]) tensor->src[i] = alias(original->src[i]);
            return tensor;
        };
        if (joint) {
            operation(node->src[0]);
            operation(node->src[1]);
        }
        auto * out = operation(node);
        auto * graph = ggml_new_graph_custom(context.get(), 16, false);
        ggml_build_forward_expand(graph, out);
        if (!jobs.empty() && jobs.back()->fence) dependencies.push_back(jobs.back()->fence);
        for (const auto & dependency : dependencies) converter.wait(dependency);
        amdxdna_require(ggml_backend_graph_compute_async(converter.backend.get(), graph) == GGML_STATUS_SUCCESS, "Vulkan fallback failed");
        dependencies.clear();
        converter.record(converter.backend.get(), dependencies);
        fallback_graphs.push_back(std::move(context));
    }

    void compute(ggml_tensor * node, bool reuse_input, ggml_tensor * joint_up = nullptr, ggml_tensor * joint_output = nullptr) {
        auto * output = joint_output ? joint_output : node;
        const auto * selected = config.select(node);
        amdxdna_require(selected != nullptr, "operation has no compatible INI assignment");
        const bool profile = profile_q2 && selected->q2_groups;
        std::array<int64_t, 7> host_times{};
        if (profile) host_times[0] = ggml_time_us();
        auto found = executions.find(selected->name);
        if (found == executions.end()) {
            auto execution = std::make_unique<amdxdna_execution>(*selected, device, hw_contexts, dmabuf);
            if (execution->q2) {
                std::lock_guard<std::mutex> lock(imports_mutex);
                q2_contexts.push_back(execution->q2);
            }
            found = executions.emplace(selected->name, std::move(execution)).first;
            GGML_LOG_DEBUG("AMDXDNA: loaded kernel %s\n", selected->name.c_str());
        }
        auto & execution = *found->second;
        ggml_tensor * weights = node->src[0];
        const auto * input = node->src[1];
        if (weights->type != selected->weight_type) {
            weights = converter.prepare_weight(weights, selected->weight_type, dmabuf, weight_bf16).output;
        }
        const int M_total = int(input->ne[selected->operation == GGML_OP_MUL_MAT_ID ? 2 : 1]);
        jobs.erase(std::remove_if(jobs.begin(), jobs.end(), [](const std::shared_ptr<amdxdna_job> & job) {
            pollfd fence{job->fence ? job->fence->fd : -1, POLLIN, 0};
            pollfd gpu_fence{job->gpu_fence ? job->gpu_fence->fd : -1, POLLIN, 0};
            const bool gpu_done = gpu_fence.fd < 0 || (poll(&gpu_fence, 1, 0) == 1 && (gpu_fence.revents & POLLIN));
            if ((job->complete || (job->run.state() == ERT_CMD_STATE_COMPLETED && (fence.fd < 0 || (poll(&fence, 1, 0) == 1 && (fence.revents & POLLIN))))) && gpu_done) {
                job->finish();
                return true;
            }
            return false;
        }), jobs.end());
        if (!jobs.empty() && jobs.back()->fence) {
            dependencies.push_back(jobs.back()->fence);
        }
        amdxdna_conversion * conversion = nullptr;
        int M = M_total;
        ggml_tensor npu_input_span = {};
        ggml_tensor npu_output_span = {};
        ggml_tensor * npu_input  = const_cast<ggml_tensor *>(input);
        ggml_tensor * npu_output = node;
        std::shared_ptr<ggml_context> split_gpu_ctx;
        ggml_cgraph * split_graph = nullptr;
        std::vector<std::shared_ptr<amdxdna_fd>> split_gpu_deps;
        std::shared_ptr<amdxdna_fd> split_cast_fence;
        const int split = amdxdna_split_tokens(selected, node, M_total);
        if (profile) host_times[1] = ggml_time_us();
        if (split > 0) {
            GGML_LOG_DEBUG("AMDXDNA: split %s %d/%d tokens\n", node->name, split, M_total);
            converter.initialize();
            // Save incoming dependencies before converter.prepare() appends the NPU cast fence.
            split_gpu_deps = dependencies;
            // Convert the NPU activation slice FIRST so its lightweight cast fence signals right away.
            ggml_tensor a_span = *input;
            a_span.ne[1] = split;
            conversion = &converter.prepare(&a_span, selected->activation_type, dmabuf, dependencies);
            if (!dependencies.empty()) split_cast_fence = dependencies.back();
            npu_input_span = *conversion->output;
            npu_input = &npu_input_span;
            npu_output_span = *node;
            npu_output_span.ne[1] = split;
            npu_output = &npu_output_span;
            M = split;

            // Build the GPU split graph now, but submit it AFTER job->run.start() so amdxdna
            // never sees a GPU write fence in c_fd's dma_resv (amdgpu honors EXPLICIT_SYNC).
            split_gpu_ctx.reset(ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}), ggml_free);
            amdxdna_require(bool(split_gpu_ctx), "split graph allocation failed");
            auto bind = [](ggml_tensor * tensor, const ggml_tensor * source) {
                std::memcpy(tensor->nb, source->nb, sizeof(tensor->nb));
                tensor->data = source->data;
                tensor->buffer = source->view_src ? source->view_src->buffer : source->buffer;
            };
            ggml_tensor * gpu_w = ggml_dup_tensor(split_gpu_ctx.get(), node->src[0]);
            bind(gpu_w, node->src[0]);
            ggml_tensor * gpu_a = ggml_dup_tensor(split_gpu_ctx.get(), node->src[1]);
            gpu_a->ne[1] = M_total - split;
            bind(gpu_a, node->src[1]);
            gpu_a->data = (char *) node->src[1]->data + size_t(split) * node->src[1]->nb[1];
            ggml_tensor * gpu_out = ggml_dup_tensor(split_gpu_ctx.get(), node);
            gpu_out->ne[1] = M_total - split;
            bind(gpu_out, node);
            gpu_out->data = (char *) node->data + size_t(split) * node->nb[1];
            gpu_out->op = GGML_OP_MUL_MAT;
            std::memcpy(gpu_out->op_params, node->op_params, sizeof(gpu_out->op_params));
            gpu_out->src[0] = gpu_w;
            gpu_out->src[1] = gpu_a;
            split_graph = ggml_new_graph_custom(split_gpu_ctx.get(), 16, false);
            ggml_build_forward_expand(split_graph, gpu_out);
            amdxdna_require(ggml_backend_supports_op(converter.backend.get(), gpu_out), "Vulkan does not support the split matmul");
        } else if (input->type != selected->activation_type || !amdxdna_shared_tensor(input)) {
            conversion = &converter.prepare(input, selected->activation_type, dmabuf, dependencies);
            input = conversion->output;
            npu_input = const_cast<ggml_tensor *>(input);
        }
        const auto & program = execution.program(M, int(weights->ne[1]), int(weights->ne[0]));
        if (profile) host_times[2] = ggml_time_us();
        auto job = std::make_shared<amdxdna_job>(execution.kernel);
        ggml_cgraph * gpu_graph = nullptr;
        if (selected->split_bf16) {
            job->gpu_graph_context.reset(ggml_init({3 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}));
            auto * context = job->gpu_graph_context.get();
            amdxdna_require(context != nullptr, "BF16 split graph allocation failed");
            auto * w = ggml_new_tensor_2d(context, weights->type, weights->ne[0], weights->ne[1]);
            auto * a = ggml_new_tensor_2d(context, input->type, input->ne[0], M / 2);
            auto * out = ggml_mul_mat(context, w, a);
            std::memcpy(out->op_params, node->op_params, sizeof(out->op_params));
            amdxdna_require(ggml_backend_tensor_alloc(dmabuf.buffer(weights), w, weights->data) == GGML_STATUS_SUCCESS &&
                            ggml_backend_tensor_alloc(dmabuf.buffer(input), a, static_cast<char *>(input->data) + ggml_nbytes(input) / 2) == GGML_STATUS_SUCCESS &&
                            ggml_backend_tensor_alloc(dmabuf.buffer(node), out, static_cast<char *>(node->data) + ggml_nbytes(node) / 2) == GGML_STATUS_SUCCESS, "BF16 split tensor alias failed");
            amdxdna_require(ggml_backend_supports_op(converter.backend.get(), out), "Vulkan BF16 split is unsupported");
            gpu_graph = ggml_new_graph_custom(context, 16, false);
            ggml_build_forward_expand(gpu_graph, out);
        }
        if (profile) host_times[3] = ggml_time_us();
        if (execution.q2) {
            const auto * ids = selected->dense_bf16 ? input : node->src[2];
            amdxdna_conversion * converted_ids = nullptr;
            if (!selected->dense_bf16 && !amdxdna_shared_tensor(ids)) {
                ggml_tensor span = *ids;
                span.ne[0] = ggml_nbytes(ids) / sizeof(int32_t);
                span.ne[1] = span.ne[2] = span.ne[3] = 1;
                converted_ids = &converter.prepare(&span, GGML_TYPE_I32, dmabuf, dependencies);
                ids = converted_ids->output;
            }
            if (profile) host_times[4] = ggml_time_us();
            auto view = [&](const ggml_tensor * tensor) {
                auto buffer = dmabuf.buffer(tensor);
                return amdxdna_q2_view{dmabuf.buffer_fd(buffer), buffer->size, uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer)), ggml_nbytes(tensor)};
            };
            amdxdna_q2_view up_view{};
            if (joint_up) {
                amdxdna_require(selected->q2_version == 4 && joint_output, "joint operation mismatch");
                converter.initialize();
                up_view = view(joint_up->src[0]);
                if (!execution.cold_buffer) {
                    execution.cold_context.reset(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
                    amdxdna_require(bool(execution.cold_context), "joint scratch context allocation failed");
                    for (auto & tensor : execution.cold_outputs) tensor = ggml_new_tensor_3d(execution.cold_context.get(), GGML_TYPE_F32, 640, 10, M);
                    execution.cold_buffer.reset(ggml_backend_alloc_ctx_tensors(execution.cold_context.get(), converter.backend.get()));
                    amdxdna_require(bool(execution.cold_buffer), "joint GPU scratch allocation failed");
                }
                job->gpu_graph_context.reset(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}));
                auto * context = job->gpu_graph_context.get();
                amdxdna_require(context != nullptr, "joint GPU graph allocation failed");
                auto * gate_w = ggml_new_tensor_3d(context, GGML_TYPE_Q2_0, 2560, 640, 512);
                auto * up_w = ggml_new_tensor_3d(context, GGML_TYPE_Q2_0, 2560, 640, 512);
                auto * a = ggml_new_tensor_3d(context, GGML_TYPE_F32, 2560, 1, M);
                auto * cold_ids = ggml_new_tensor_2d(context, GGML_TYPE_I32, 10, M);
                auto * gate = ggml_mul_mat_id(context, gate_w, a, cold_ids);
                auto * up = ggml_mul_mat_id(context, up_w, a, cold_ids);
                std::memcpy(gate->op_params, node->op_params, sizeof(gate->op_params));
                std::memcpy(up->op_params, joint_up->op_params, sizeof(up->op_params));
                auto * out = ggml_swiglu_split(context, gate, up);
                auto bind = [&](ggml_tensor * tensor, ggml_backend_buffer_t buffer, void * data) {
                    amdxdna_require(ggml_backend_tensor_alloc(buffer, tensor, data) == GGML_STATUS_SUCCESS, "joint tensor alias failed");
                };
                bind(gate_w, dmabuf.buffer(weights), weights->data);
                bind(up_w, dmabuf.buffer(joint_up->src[0]), joint_up->src[0]->data);
                bind(a, dmabuf.buffer(input), input->data);
                bind(cold_ids, execution.routing_buffer.get(), static_cast<char *>(ggml_backend_buffer_get_base(execution.routing_buffer.get())) + execution.q2->ids_offset());
                bind(gate, execution.cold_buffer.get(), execution.cold_outputs[0]->data);
                bind(up, execution.cold_buffer.get(), execution.cold_outputs[1]->data);
                bind(out, dmabuf.buffer(output), output->data);
                gpu_graph = ggml_new_graph_custom(context, 16, false);
                ggml_build_forward_expand(gpu_graph, out);
                ++joint_calls;
            }
            job->q2_packet = execution.q2->bind({view(weights), view(input), view(output), view(ids)}, weights->name, reuse_input, joint_up ? &up_view : nullptr);
            auto sizes = execution.q2->sizes();
            auto offsets = execution.q2->offsets();
            job->input = xrt::bo(execution.q2_bo, sizes[0], offsets[0]);
            job->weights = xrt::bo(execution.q2_bo, sizes[1], offsets[1]);
            job->output = xrt::bo(execution.q2_bo, sizes[2], offsets[2]);
            job->instructions = program.instructions;
            job->run.set_arg(0, 3);
            job->run.set_arg(1, job->instructions);
            job->run.set_arg(2, program.instruction_bytes);
            job->run.set_arg(3, job->input);
            job->run.set_arg(4, job->weights);
            job->run.set_arg(5, job->output);
            std::vector<int> incoming;
            for (const auto & fence : dependencies) incoming.push_back(fence->fd);
            if (profile) host_times[5] = ggml_time_us();
            amdxdna_fd ready(job->q2_packet->prepare(incoming));
            dma_buf_import_sync_file dependency{DMA_BUF_SYNC_WRITE, ready.fd};
            if (ready.fd >= 0) amdxdna_ioctl(execution.q2->fd(), DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &dependency);
            jobs.push_back(job);
            job->run.start();
            job->submitted = true;
            dma_buf_export_sync_file completion{DMA_BUF_SYNC_READ, -1};
            amdxdna_ioctl(execution.q2->fd(), DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &completion);
            amdxdna_fd done(completion.fd);
            std::vector<std::shared_ptr<amdxdna_fd>> gpu_completion;
            if (gpu_graph) {
                converter.wait(ready.fd);
                amdxdna_require(ggml_backend_graph_compute_async(converter.backend.get(), gpu_graph) == GGML_STATUS_SUCCESS, "Vulkan BF16 split failed");
                converter.record(converter.backend.get(), gpu_completion);
            }
            job->fence = std::make_shared<amdxdna_fd>(job->q2_packet->finish(done.fd, gpu_completion.empty() ? -1 : gpu_completion.back()->fd));
            if (conversion) conversion->last_use = job->fence;
            if (converted_ids) converted_ids->last_use = job->fence;
            dependencies.clear();
            if (profile) {
                host_times[6] = ggml_time_us();
                job->q2_packet->profile_host(host_times);
            }
            return;
        }
        auto [input_bo, a_fd] = tensor_bo(npu_input);
        auto [output_bo, c_fd] = tensor_bo(npu_output);
        job->input = std::move(input_bo);
        job->weights = tensor_bo(weights).first;
        job->output = std::move(output_bo);
        job->instructions = program.instructions;
        job->commands = program.commands;
        job->run.set_arg(0, 3);
        job->run.set_arg(1, job->instructions);
        job->run.set_arg(2, program.instruction_bytes);
        job->run.set_arg(3, job->input);
        job->run.set_arg(4, job->weights);
        job->run.set_arg(5, job->output);
        amdxdna_conversion * converted_ids = nullptr;
        if (selected->operation == GGML_OP_MUL_MAT_ID) {
            const auto * ids = node->src[2];
            if (!amdxdna_shared_tensor(ids)) {
                // Preserve padding between expert-ID rows by copying the full byte span.
                ggml_tensor span = *ids;
                span.ne[0] = ggml_nbytes(ids) / sizeof(int32_t);
                span.ne[1] = span.ne[2] = span.ne[3] = 1;
                converted_ids = &converter.prepare(&span, GGML_TYPE_I32, dmabuf, dependencies);
                ids = converted_ids->output;
            }
            job->ids = tensor_bo(ids).first;
            job->run.set_arg(6, job->ids);
        }
        if (selected->command_stream) {
            job->run.set_arg(selected->operation == GGML_OP_MUL_MAT_ID ? 7 : 6, job->commands);
        }
        for (auto & fence : dependencies) {
            dma_buf_import_sync_file dependency = { DMA_BUF_SYNC_WRITE, fence->fd };
            amdxdna_ioctl(a_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &dependency);
        }
        jobs.push_back(job);
        job->run.start();
        job->submitted = true;
        // Export after submission, so the fence covers this write.
        auto fence = std::make_shared<amdxdna_fd>(-1);
        dma_buf_export_sync_file completion = { DMA_BUF_SYNC_READ, -1 };
        amdxdna_ioctl(c_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &completion);
        fence->fd = completion.fd;
        job->fence = std::move(fence);
        if (conversion) conversion->last_use = job->fence;
        if (converted_ids) converted_ids->last_use = job->fence;
        if (split_graph) {
            for (const auto & dependency : split_gpu_deps) converter.wait(dependency);
            amdxdna_require(ggml_backend_graph_compute_async(converter.backend.get(), split_graph) == GGML_STATUS_SUCCESS, "Vulkan split matmul failed");
            std::vector<std::shared_ptr<amdxdna_fd>> gpu_completion;
            converter.record(converter.backend.get(), gpu_completion);
            if (!gpu_completion.empty()) job->gpu_fence = gpu_completion.back();
            fallback_graphs.push_back(std::move(split_gpu_ctx));
            static const bool profile_split = [] {
                const char * v = std::getenv("GGML_AMDXDNA_PROFILE_SPLIT");
                return v && *v && std::strcmp(v, "0") != 0;
            }();
            if (profile_split && job->fence && job->gpu_fence) {
                static int logged = 0;
                if (logged < 16) {
                    const int64_t t0 = ggml_time_us();
                    int64_t t_cast = -1, t_npu = -1, t_gpu = -1;
                    pollfd pfds[3] = {
                        { split_cast_fence ? split_cast_fence->fd : -1, POLLIN, 0 },
                        { job->fence->fd, POLLIN, 0 },
                        { job->gpu_fence->fd, POLLIN, 0 },
                    };
                    if (pfds[0].fd < 0) t_cast = t0;
                    while (t_npu < 0 || t_gpu < 0) {
                        poll(pfds, 3, -1);
                        const int64_t now = ggml_time_us();
                        if (t_cast < 0 && (pfds[0].revents & POLLIN)) { t_cast = now; pfds[0].fd = -1; }
                        if (t_npu  < 0 && (pfds[1].revents & POLLIN)) { t_npu  = now; pfds[1].fd = -1; }
                        if (t_gpu  < 0 && (pfds[2].revents & POLLIN)) { t_gpu  = now; pfds[2].fd = -1; }
                    }
                    GGML_LOG_INFO("AMDXDNA_SPLIT[%d] %s %lldx%lld M=%d/%d: cast=%.2fms npu=%.2fms gpu=%.2fms\n",
                                  logged, node->name, (long long) weights->ne[0], (long long) weights->ne[1],
                                  split, M_total,
                                  (t_cast - t0) / 1000.0, (t_npu - t0) / 1000.0, (t_gpu - t0) / 1000.0);
                    ++logged;
                }
            }
        }
        dependencies.clear();
    }
};

static const char * amdxdna_name(ggml_backend_t) { return "AMDXDNA0"; }

static void amdxdna_free(ggml_backend_t backend) {
    delete static_cast<amdxdna_context *>(backend->context);
    delete backend;
}

static void amdxdna_synchronize(ggml_backend_t backend) {
    try {
        static_cast<amdxdna_context *>(backend->context)->synchronize();
    } catch (const std::exception & e) {
        GGML_ABORT("AMDXDNA: synchronization failed: %s", e.what());
    }
}

static enum ggml_status amdxdna_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * ctx = static_cast<amdxdna_context *>(backend->context);
    try {
        for (int i = 0; i < graph->n_nodes; ++i) {
            auto * node = graph->nodes[i];
            if (ggml_is_empty(node)) {
                continue;
            }
            amdxdna_require(ctx->config.supports(node), "unsupported operation or shape");
        }
        ggml_tensor * previous = nullptr;
        for (int i = 0; i < graph->n_nodes; ++i) {
            auto * node = graph->nodes[i];
            if (i + 2 < graph->n_nodes && node->op == GGML_OP_MUL_MAT_ID) {
                auto * glu = graph->nodes[i + 2];
                const auto * selected = ctx->config.select(glu);
                const ggml_op ops[] = {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU};
                const int last = i + 2;
                if (selected && selected->q2_version == 4 && ggml_can_fuse_subgraph(graph, i, 3, ops, &last, 1) &&
                    ((glu->src[0] == node && glu->src[1] == graph->nodes[i + 1]) || (glu->src[1] == node && glu->src[0] == graph->nodes[i + 1]))) {
                    bool overlap = false;
                    const uintptr_t begin = uintptr_t(glu->data), end = begin + ggml_nbytes(glu);
                    for (const auto * input : {glu->src[0]->src[0], glu->src[1]->src[0], glu->src[0]->src[1], glu->src[0]->src[2]}) {
                        const uintptr_t start = uintptr_t(input->data);
                        overlap |= begin < start + ggml_nbytes(input) && start < end;
                    }
                    if (!overlap) {
                        ctx->compute_vulkan(glu, true);
                        ++ctx->gpu_joint_calls;
                        ++ctx->gpu_group_calls;
                        previous = nullptr;
                        i += 2;
                        continue;
                    }
                }
            }
            if (amdxdna_is_modmac_op(node)) {
                ggml_map_custom3_op_params params{};
                std::memcpy(&params, node->op_params, sizeof(params));

                if (amdxdna_modmac_async_available() &&
                    amdxdna_shared_tensor(node->src[0]) && amdxdna_shared_tensor(node->src[1]) &&
                    amdxdna_shared_tensor(node->src[2]) && amdxdna_shared_tensor(node)) {
                    auto make_view = [&](const ggml_tensor * t) {
                        auto buf = ctx->dmabuf.buffer(t);
                        return amdxdna_modmac_view{
                            ctx->dmabuf.buffer_fd(buf),
                            buf->size,
                            uintptr_t(t->data) - uintptr_t(ggml_backend_buffer_get_base(buf)),
                            ggml_nbytes(t),
                        };
                    };
                    std::vector<int> incoming;
                    for (auto & f : ctx->dependencies) {
                        if (f && f->fd >= 0) incoming.push_back(f->fd);
                    }
                    const int il = int(reinterpret_cast<intptr_t>(params.userdata));
                    const int n_tokens = int(node->src[0]->ne[1]);
                    const int done_fd = amdxdna_modmac_async_submit(
                        il, n_tokens,
                        make_view(node->src[0]), make_view(node->src[1]),
                        make_view(node->src[2]), make_view(node),
                        incoming);
                    ctx->dependencies.clear();
                    if (done_fd >= 0) {
                        ctx->dependencies.push_back(std::make_shared<amdxdna_fd>(done_fd));
                    }
                    previous = nullptr;
                    continue;
                }

                // Synchronous fallback when GGML_AMDXDNA_MODMAC_ASYNC != 1
                for (auto & job : ctx->jobs) { job->finish(); }
                ctx->jobs.clear();
                for (auto & fence : ctx->dependencies) { amdxdna_wait_fence(fence->fd); }
                ctx->dependencies.clear();

                auto sync_dmabuf = [&](const ggml_tensor * t, uint64_t flags) {
                    if (!t || !amdxdna_shared_tensor(t)) return;
                    auto buf = t->view_src ? t->view_src->buffer : t->buffer;
                    if (!buf) return;
                    const int fd = ctx->dmabuf.buffer_fd(buf);
                    if (fd >= 0) {
                        dma_buf_sync s{flags};
                        amdxdna_ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
                    }
                };

                // Handle either zero-copy DMA_BUF tensors or tiny Vulkan device-local tensors (8 KB)
                ggml_tensor a_local = *node->src[0];
                ggml_tensor b_local = *node->src[1];
                ggml_tensor c_local = *node->src[2];
                ggml_tensor d_local = *node;
                std::vector<uint8_t> a_buf, b_buf, c_buf, d_buf;

                auto stage_in = [&](const ggml_tensor * src, ggml_tensor & dst_t, std::vector<uint8_t> & tmp) {
                    if (amdxdna_shared_tensor(src) && src->data) {
                        sync_dmabuf(src, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
                    } else {
                        tmp.resize(ggml_nbytes(src));
                        ggml_backend_tensor_get(src, tmp.data(), 0, tmp.size());
                        dst_t.data = tmp.data();
                    }
                };
                stage_in(node->src[0], a_local, a_buf);
                stage_in(node->src[1], b_local, b_buf);
                stage_in(node->src[2], c_local, c_buf);

                const bool d_dmabuf = amdxdna_shared_tensor(node) && node->data;
                if (d_dmabuf) {
                    sync_dmabuf(node, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
                } else {
                    d_buf.resize(ggml_nbytes(node));
                    d_local.data = d_buf.data();
                }

                ggml_amdxdna_modmac_moe_op(&d_local, &a_local, &b_local, &c_local, 0, 1, params.userdata);

                if (d_dmabuf) {
                    sync_dmabuf(node, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
                } else {
                    ggml_backend_tensor_set(node, d_buf.data(), 0, d_buf.size());
                }
                if (amdxdna_shared_tensor(node->src[0])) sync_dmabuf(node->src[0], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
                if (amdxdna_shared_tensor(node->src[1])) sync_dmabuf(node->src[1], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
                if (amdxdna_shared_tensor(node->src[2])) sync_dmabuf(node->src[2], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
                previous = nullptr;
                continue;
            }
            const auto * selected = ctx->config.select(node);
            if (selected && selected->q2_version == 4) {
                ctx->compute_vulkan(node);
                if (node->op == GGML_OP_GLU) ++ctx->gpu_joint_calls;
                previous = nullptr;
                continue;
            }
            if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && !ggml_is_empty(node)) {
                const bool same_input = previous && node->op == GGML_OP_MUL_MAT_ID && previous->op == node->op &&
                    previous->src[1] == node->src[1] && previous->src[2] == node->src[2] && ctx->config.select(previous) == ctx->config.select(node);
                ctx->compute(node, same_input);
                previous = node;
            }
        }
        return GGML_STATUS_SUCCESS;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AMDXDNA: %s\n", e.what());
        return GGML_STATUS_FAILED;
    }
}

static void amdxdna_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * ctx = static_cast<amdxdna_context *>(backend->context);
    auto * recorded = static_cast<amdxdna_event *>(event->context);
    recorded->exported.reset();
    recorded->jobs = ctx->jobs;
    recorded->dependencies = ctx->dependencies;
    for (auto & job : recorded->jobs) {
        if (job->gpu_fence) recorded->dependencies.push_back(job->gpu_fence);
    }
}

static ggml_backend_fence_t amdxdna_event_export_fence(ggml_backend_t, ggml_backend_event_t event) {
    try {
        auto * recorded = static_cast<amdxdna_event *>(event->context);
        if (!recorded->exported) {
            auto result = std::make_unique<amdxdna_fd>(-1);
            auto merge = [&](int fd) {
                if (fd < 0) {
                    return;
                }
                if (result->fd < 0) {
                    result->fd = dup(fd);
                    amdxdna_require(result->fd >= 0, "cannot duplicate completion fence");
                } else {
                    sync_merge_data data = {};
                    strcpy(data.name, "AMDXDNA");
                    data.fd2 = fd;
                    amdxdna_ioctl(result->fd, SYNC_IOC_MERGE, &data);
                    close(result->fd);
                    result->fd = data.fence;
                }
            };
            for (auto & job : recorded->jobs) {
                amdxdna_require(job->fence != nullptr, "command has no completion fence");
                merge(job->fence->fd);
            }
            for (auto & fence : recorded->dependencies) {
                merge(fence->fd);
            }
            recorded->exported = std::move(result);
        }
        const int fd = recorded->exported->fd >= 0 ? dup(recorded->exported->fd) : -1;
        amdxdna_require(recorded->exported->fd < 0 || fd >= 0, "cannot duplicate completion fence");
        return ggml_backend_fence_init(fd);
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AMDXDNA: %s\n", e.what());
        return nullptr;
    }
}

static bool amdxdna_fence_wait(ggml_backend_t backend, ggml_backend_fence_t fence) {
    if (fence->type != GGML_BACKEND_FENCE_SYNC_FILE) {
        return false;
    }
    try {
        auto * ctx = static_cast<amdxdna_context *>(backend->context);
        const int fd = ggml_backend_fence_fd(fence);
        if (fd < 0) {
            return true;
        }
        auto dependency = std::make_shared<amdxdna_fd>(-1);
        dependency->fd = dup(fd);
        amdxdna_require(dependency->fd >= 0, "cannot duplicate incoming fence");
        ctx->dependencies.push_back(std::move(dependency));
        return true;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AMDXDNA: %s\n", e.what());
        return false;
    }
}

static void amdxdna_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    if (event->device != backend->device) {
        ggml_backend_event_synchronize(event);
        return;
    }
    try {
        auto * ctx = static_cast<amdxdna_context *>(backend->context);
        auto * recorded = static_cast<amdxdna_event *>(event->context);
        for (auto & job : recorded->jobs) {
            amdxdna_require(job->fence != nullptr, "command has no completion fence");
        }
        ctx->dependencies.reserve(ctx->dependencies.size() + recorded->jobs.size() + recorded->dependencies.size());
        for (auto & job : recorded->jobs) {
            ctx->dependencies.push_back(job->fence);
        }
        ctx->dependencies.insert(ctx->dependencies.end(), recorded->dependencies.begin(), recorded->dependencies.end());
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AMDXDNA: %s\n", e.what());
        ggml_backend_event_synchronize(event);
    }
}

static const ggml_backend_i amdxdna_backend_i = {
    /* .get_name           = */ amdxdna_name,
    /* .free               = */ amdxdna_free,
    /* .set_tensor_async   = */ nullptr,
    /* .get_tensor_async   = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async   = */ nullptr,
    /* .synchronize        = */ amdxdna_synchronize,
    /* .graph_plan_create  = */ nullptr,
    /* .graph_plan_free    = */ nullptr,
    /* .graph_plan_update  = */ nullptr,
    /* .graph_plan_compute = */ nullptr,
    /* .graph_compute      = */ amdxdna_graph_compute,
    /* .event_record       = */ amdxdna_event_record,
    /* .event_wait         = */ amdxdna_event_wait,
    /* .graph_optimize     = */ nullptr,
    /* .event_export_fence = */ amdxdna_event_export_fence,
    /* .fence_wait         = */ amdxdna_fence_wait,
};

static const char * amdxdna_device_name(ggml_backend_dev_t) { return "AMDXDNA0"; }
static const char * amdxdna_device_description(ggml_backend_dev_t) {
    return "AMD XDNA (INI kernel assignments)";
}
static void amdxdna_device_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = 0; }
static enum ggml_backend_dev_type amdxdna_device_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }

static void amdxdna_device_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name = amdxdna_device_name(dev);
    props->description = amdxdna_device_description(dev);
    props->type = amdxdna_device_type(dev);
    props->caps.events = true;
    props->caps.async = true;
}

static ggml_backend_t amdxdna_device_init(ggml_backend_dev_t dev, const char * params) {
    try {
        amdxdna_require(!params || !*params, "use GGML_AMDXDNA_KERNELS_DIR and GGML_AMDXDNA_CONFIG");
        const auto * config = amdxdna_configuration();
        amdxdna_require(config != nullptr, "no kernel registry configured");
        std::unique_ptr<amdxdna_context> ctx(new amdxdna_context(*config));
        static ggml_guid guid = { 0xc1, 0x94, 0x7f, 0x34, 0x92, 0x4d, 0x44, 0xb1, 0xac, 0x63, 0xf2, 0xaa, 0x82, 0xdc, 0x68, 0xb7 };
        auto * backend = new ggml_backend { &guid, amdxdna_backend_i, dev, ctx.get() };
        ctx.release();
        GGML_LOG_INFO("AMDXDNA: %zu kernels, %zu INI assignments\n", config->kernels.size(), config->assignments.size());
        return backend;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AMDXDNA: initialization failed: %s\n", e.what());
        return nullptr;
    }
}

static ggml_backend_buffer_type_t amdxdna_device_buft(ggml_backend_dev_t) {
    try {
        // Register Vulkan's DMA-BUF importer before activation buffers are allocated.
        if (auto device = ggml_backend_dev_by_name("Vulkan0")) ggml_backend_dev_buffer_type(device);
        return amdxdna_dmabuf().buft;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AMDXDNA: %s\n", e.what());
        return nullptr;
    }
}

static bool amdxdna_device_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    const auto * config = amdxdna_configuration();
    // view/metadata ops follow the backend of their source tensor; claiming them here would
    // split the graph at every reshape and serialize the GPU and NPU
    return config && !amdxdna_metadata_op(op) && config->supports(op);
}

static bool amdxdna_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (!buft) return false;
    if (buft == amdxdna_device_buft(dev)) return true;
    // In pure MOD-MAC mode, require DMA_BUF so Vulkan0 writes cur/ids/weights directly into
    // shared zero-copy DMA_BUF instead of forcing 160 blocking ggml_backend_tensor_get/set stalls!
    if (ggml_amdxdna_modmac_available() && (!getenv("GGML_AMDXDNA_CONFIG") || !*getenv("GGML_AMDXDNA_CONFIG"))) {
        return false;
    }
    auto vulkan = ggml_backend_dev_by_name("Vulkan0");
    return vulkan && buft == ggml_backend_dev_buffer_type(vulkan);
}

static ggml_backend_event_t amdxdna_event_new(ggml_backend_dev_t dev) {
    return new ggml_backend_event { dev, new amdxdna_event };
}

static void amdxdna_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    delete static_cast<amdxdna_event *>(event->context);
    delete event;
}

static void amdxdna_event_synchronize(ggml_backend_dev_t, ggml_backend_event_t event) {
    try {
        static_cast<amdxdna_event *>(event->context)->synchronize();
    } catch (const std::exception & e) {
        GGML_ABORT("AMDXDNA: event synchronization failed: %s", e.what());
    }
}

static const ggml_backend_device_i amdxdna_device_i = {
    /* .get_name             = */ amdxdna_device_name,
    /* .get_description      = */ amdxdna_device_description,
    /* .get_memory           = */ amdxdna_device_memory,
    /* .get_type             = */ amdxdna_device_type,
    /* .get_props            = */ amdxdna_device_props,
    /* .init_backend         = */ amdxdna_device_init,
    /* .get_buffer_type      = */ amdxdna_device_buft,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ amdxdna_device_supports_op,
    /* .supports_buft        = */ amdxdna_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ amdxdna_event_new,
    /* .event_free           = */ amdxdna_event_free,
    /* .event_synchronize    = */ amdxdna_event_synchronize,
};

static const char * amdxdna_reg_name(ggml_backend_reg_t) { return "AMDXDNA"; }
static size_t amdxdna_device_count(ggml_backend_reg_t) {
    return amdxdna_configuration() && access("/dev/accel/accel0", R_OK | W_OK) == 0 ? 1 : 0;
}

static ggml_backend_dev_t amdxdna_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device device = { amdxdna_device_i, reg, nullptr };
    return &device;
}

ggml_backend_reg_t ggml_backend_amdxdna_reg(void) {
    static ggml_backend_reg reg = { GGML_BACKEND_API_VERSION, { amdxdna_reg_name, amdxdna_device_count, amdxdna_device, nullptr }, nullptr };
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_amdxdna_reg)
