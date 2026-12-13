#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct amdxdna_q2_view {
    int fd;
    size_t allocation_bytes, offset, bytes;
};

struct amdxdna_q2_packet;

struct amdxdna_q2 : std::enable_shared_from_this<amdxdna_q2> {
    struct impl;
    std::unique_ptr<impl> state;

    amdxdna_q2(const std::string & base, unsigned groups, unsigned rows, unsigned columns, unsigned threshold, unsigned ids_stride,
               unsigned input_width, unsigned output_width, unsigned input_groups, unsigned version, unsigned small_rows, unsigned vector_subgroup, bool dense_bf16 = false, unsigned tokens = 512, int routing_fd = -1, size_t routing_bytes = 0);
    ~amdxdna_q2();
    int fd() const;
    std::array<size_t, 3> offsets() const;
    std::array<size_t, 3> sizes() const;
    size_t ids_offset() const;
    void release(int fd);
    std::shared_ptr<amdxdna_q2_packet> bind(const std::array<amdxdna_q2_view, 4> & tensors, const char * name, bool reuse_input, const amdxdna_q2_view * up = nullptr);
};

struct amdxdna_q2_packet {
    struct impl;
    std::unique_ptr<impl> state;

    explicit amdxdna_q2_packet(std::shared_ptr<amdxdna_q2> context, const std::array<amdxdna_q2_view, 4> & tensors, const char * name, bool reuse_input, const amdxdna_q2_view * up = nullptr);
    ~amdxdna_q2_packet();
    int prepare(const std::vector<int> & dependencies);
    int finish(int npu_fence, int gpu_fence = -1);
    void profile_host(const std::array<int64_t, 7> & times);
};
