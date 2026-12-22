#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace dr {

enum class GgmlType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30
};

std::string_view type_name(GgmlType type);
float fp16_to_float(uint16_t bits);
size_t row_bytes(GgmlType type, size_t columns);
void dequantize_row(GgmlType type, const void* src, float* dst, size_t columns);

// ne[0] is the contiguous column count. Absent dimensions equal 1.
// Non-owning views remain valid for the lifetime of their ModelIndex.
struct TensorView {
    std::string name;
    GgmlType type{};
    uint32_t ndim{};
    uint64_t ne[4]{1, 1, 1, 1};
    const std::byte* data{};
    size_t bytes{};
    size_t row_size{};
    uint32_t shard{};
    size_t cols() const { return ne[0]; }
    size_t rows() const { return ne[1] * ne[2] * ne[3]; }
    const std::byte* row(size_t i) const;
    void dequantize(size_t i, float* dst) const;
};

class ModelIndex {
public:
    using Resolve = std::function<std::filesystem::path(const std::filesystem::path&)>;
    explicit ModelIndex(const std::filesystem::path& file, const Resolve& resolve = {});
    std::string architecture() const;
    uint64_t file_size() const;
    const std::vector<TensorView>& tensors() const;
    const TensorView* find(std::string_view name) const;
    const TensorView& tensor(std::string_view name) const;
    bool has(std::string_view key) const;
    int64_t integer(std::string_view key, int64_t fallback = 0) const;
    double number(std::string_view key, double fallback = 0) const;
    bool boolean(std::string_view key, bool fallback = false) const;
    std::string str(std::string_view key, std::string_view fallback = {}) const;
    std::vector<std::string_view> strings(std::string_view key) const;
    std::vector<int64_t> integers(std::string_view key) const;
    std::vector<double> numbers(std::string_view key) const;
private:
    ModelIndex(const std::filesystem::path& file, bool load_siblings, const Resolve& resolve);
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

class Tokenizer {
public:
    explicit Tokenizer(const ModelIndex& model);
    // Byte-level Qwen2 BPE for checkpoints shipped without GGUF metadata.
    Tokenizer(std::vector<std::string> vocab, std::vector<std::string> merges,
              std::vector<int> control_ids);
    size_t vocab_size() const;
    int bos_id() const;
    int eos_id() const;
    bool is_eog(int id) const;
    std::vector<int> encode(std::string_view text, bool add_special = true,
                            bool parse_special = false) const;
    std::string piece(int id, bool render_special = false) const;
    std::string decode(std::span<const int> ids, bool render_special = false) const;
    std::vector<int> chat(std::string_view user, std::string_view system = {},
                          bool thinking = false) const;
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace dr
