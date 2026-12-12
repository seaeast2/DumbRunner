#pragma once
#include "tensor/tensor.h"

#include <filesystem>
#include <string>
#include <unordered_map>

namespace dr::safetensors {

struct Entry {
    std::string name;
    tensor::View view;
    uint32_t shard;
};

// Reads one .safetensors or a sibling-shard .index.json. Only weight files
// count toward file_size(). A copied view retains its own mapping.
class ModelIndex {
public:
    explicit ModelIndex(const std::filesystem::path& path);
    const std::vector<Entry>& tensors() const { return entries_; }
    const Entry& tensor(std::string_view name) const;
    uint64_t file_size() const { return bytes_; }
    uint32_t shard_count() const { return shards_; }
private:
    std::vector<Entry> entries_;
    std::unordered_map<std::string, size_t> index_;
    uint64_t bytes_ = 0;
    uint32_t shards_ = 0;
};

} // namespace dr::safetensors
