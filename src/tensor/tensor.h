#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace dr::tensor {

enum class DType { F32, F16, BF16, I64 };
enum class Memory { Cpu, Cuda };
using Shape = std::vector<uint64_t>;

std::string_view type_name(DType type);
uint64_t storage_bytes(DType type, const Shape& shape);

// An allocation or read-only mapping survives as long as any view references it.
class Buffer {
public:
    static Buffer allocate(uint64_t bytes);
    static Buffer mapped(std::shared_ptr<const std::byte> data, uint64_t bytes);
    static Buffer wrap(std::shared_ptr<std::byte> data, uint64_t bytes, Memory location);
    uint64_t size() const { return size_; }
    Memory location() const { return location_; }
    const std::byte* data() const { return base_.get(); }
    std::byte* writable_data() const;
private:
    Buffer(std::shared_ptr<const std::byte> data, uint64_t bytes, Memory location, bool writable);
    std::shared_ptr<const std::byte> base_;
    uint64_t size_;
    Memory location_;
    bool writable_;
};

class View {
public:
    View(Buffer storage, DType type, Shape dimensions, uint64_t offset = 0, Shape strides = {});
    const DType dtype;
    const Shape shape;
    const uint64_t offset;
    const Shape byte_strides;
    uint64_t bytes() const { return bytes_; } // logical size, excluding stride gaps
    Memory location() const { return storage_.location(); }
    bool contiguous() const;
    const std::byte* data() const { return storage_.data() + offset; }
    std::span<const float> floats() const;
    std::span<float> writable_floats() const;
    // Handles unaligned memory-mapped weights, arbitrary positive strides and dtype conversion.
    std::vector<float> to_f32() const;
    // Integer metadata (e.g. CLIP position_ids), never accepted as floating weights.
    std::vector<int64_t> integers() const;
private:
    Buffer storage_;
    uint64_t bytes_;
};

} // namespace dr::tensor
