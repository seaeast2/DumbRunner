#include "tensor.h"
#include "gguf/gguf.h"

#include <bit>
#include <cstring>
#include <new>
#include <stdexcept>
#include <utility>

namespace dr::tensor {
namespace {
uint64_t width(DType dtype) {
    switch (dtype) {
    case DType::F32: return 4;
    case DType::I64: return 8;
    case DType::F16: case DType::BF16: return 2;
    }
    throw std::invalid_argument("unknown tensor dtype");
}

uint64_t multiply(uint64_t a, uint64_t b) {
    if (b && a > UINT64_MAX / b) throw std::overflow_error("tensor size overflow");
    return a * b;
}

Shape dense(DType dtype, const Shape& shape) {
    Shape strides(shape.size());
    uint64_t stride = width(dtype);
    for (size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride = multiply(stride, shape[i]);
    }
    return strides;
}
} // namespace

std::string_view type_name(DType type) {
    switch (type) {
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::BF16: return "BF16";
    case DType::I64: return "I64";
    }
    throw std::invalid_argument("unknown tensor dtype");
}

uint64_t storage_bytes(DType type, const Shape& shape) {
    uint64_t n = width(type);
    for (uint64_t dim : shape) n = multiply(n, dim);
    return n;
}

Buffer::Buffer(std::shared_ptr<const std::byte> data, uint64_t size, Memory location, bool writable)
    : base_(std::move(data)), size_(size), location_(location), writable_(writable) {
    if (!base_) throw std::invalid_argument("missing tensor buffer");
}

Buffer Buffer::allocate(uint64_t bytes) {
    auto* p = static_cast<std::byte*>(::operator new(bytes, std::align_val_t{64}));
    return wrap({p, [](std::byte* b) { ::operator delete(b, std::align_val_t{64}); }}, bytes, Memory::Cpu);
}

Buffer Buffer::mapped(std::shared_ptr<const std::byte> data, uint64_t bytes) {
    return {std::move(data), bytes, Memory::Cpu, false};
}

Buffer Buffer::wrap(std::shared_ptr<std::byte> data, uint64_t bytes, Memory location) {
    return {std::move(data), bytes, location, true};
}

std::byte* Buffer::writable_data() const {
    if (!writable_) throw std::logic_error("tensor storage is read-only");
    return const_cast<std::byte*>(base_.get());
}

View::View(Buffer storage, DType type, Shape dimensions, uint64_t start, Shape strides)
    : dtype(type), shape(std::move(dimensions)), offset(start),
      byte_strides(strides.empty() ? dense(dtype, shape) : std::move(strides)),
      storage_(std::move(storage)), bytes_(storage_bytes(dtype, shape)) {
    if (byte_strides.size() != shape.size() || offset > storage_.size())
        throw std::invalid_argument("invalid tensor rank or offset");
    if (bytes_ == 0) return;
    uint64_t remaining = storage_.size() - offset;
    for (size_t i = 0; i < shape.size(); ++i) {
        const auto gap = multiply(shape[i] - 1, byte_strides[i]);
        if (gap > remaining) throw std::out_of_range("tensor stride exceeds buffer");
        remaining -= gap;
    }
    if (width(dtype) > remaining) throw std::out_of_range("tensor exceeds buffer");
}

bool View::contiguous() const { return byte_strides == dense(dtype, shape); }

std::span<const float> View::floats() const {
    if (location() != Memory::Cpu || dtype != DType::F32 || !contiguous() ||
        reinterpret_cast<uintptr_t>(data()) % alignof(float))
        throw std::logic_error("expected aligned contiguous CPU F32");
    return {reinterpret_cast<const float*>(data()), bytes_ / sizeof(float)};
}

std::span<float> View::writable_floats() const {
    const auto n = floats().size();
    return {reinterpret_cast<float*>(storage_.writable_data() + offset), n};
}

std::vector<float> View::to_f32() const {
    if (location() != Memory::Cpu) throw std::logic_error("cannot read device data on CPU");
    if (dtype == DType::I64) throw std::logic_error("expected floating point weights");
    std::vector<float> v(bytes_ / width(dtype));
    const bool packed = contiguous();
    for (size_t i = 0; i < v.size(); ++i) {
        uint64_t delta = i * width(dtype);
        if (!packed) {
            delta = 0;
            size_t index = i;
            for (size_t d = shape.size(); d-- > 0;) {
                delta += (index % shape[d]) * byte_strides[d];
                index /= shape[d];
            }
        }
        if (dtype == DType::F32) std::memcpy(&v[i], data() + delta, 4);
        else {
            uint16_t bits;
            std::memcpy(&bits, data() + delta, 2);
            v[i] = dtype == DType::F16 ? fp16_to_float(bits) : std::bit_cast<float>(uint32_t(bits) << 16);
        }
    }
    return v;
}

std::vector<int64_t> View::integers() const {
    if (location() != Memory::Cpu || dtype != DType::I64 || !contiguous())
        throw std::logic_error("expected contiguous CPU I64");
    std::vector<int64_t> v(bytes_ / sizeof(int64_t));
    if (!v.empty()) std::memcpy(v.data(), data(), bytes_);
    return v;
}

} // namespace dr::tensor
