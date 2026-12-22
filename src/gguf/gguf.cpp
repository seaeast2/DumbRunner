#include "gguf.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unordered_map>

namespace dr {
namespace {

static_assert(sizeof(size_t) == 8 && std::endian::native == std::endian::little);

[[noreturn]] void invalid(std::string msg) {
    throw std::runtime_error("GGUF: " + msg);
}

size_t checked_mul(size_t a, size_t b) {
    if (b != 0 && a > SIZE_MAX / b) invalid("size overflow");
    return a * b;
}

template<class T>
T read_value(const void* p) {
    T value;
    std::memcpy(&value, p, sizeof value);
    return value;
}

struct Layout {
    std::string_view name;
    size_t elements;
    size_t bytes;
};

Layout layout(GgmlType type) {
    using enum GgmlType;
    switch (type) {
    case F32:  return {"F32",    1,   4};
    case F16:  return {"F16",    1,   2};
    case BF16: return {"BF16",   1,   2};
    case Q4_0: return {"Q4_0",  32,  18};
    case Q4_1: return {"Q4_1",  32,  20};
    case Q5_0: return {"Q5_0",  32,  22};
    case Q5_1: return {"Q5_1",  32,  24};
    case Q8_0: return {"Q8_0",  32,  34};
    case Q2_K: return {"Q2_K", 256,  84};
    case Q3_K: return {"Q3_K", 256, 110};
    case Q4_K: return {"Q4_K", 256, 144};
    case Q5_K: return {"Q5_K", 256, 176};
    case Q6_K: return {"Q6_K", 256, 210};
    }
    invalid("unsupported tensor type " + std::to_string(static_cast<uint32_t>(type)));
}

float half_at(const uint8_t* p) {
    return fp16_to_float(read_value<uint16_t>(p));
}

// K-quants store groups of 16 or 32 weights, with separate bit planes.
// Positions here are byte offsets within a single 256-element superblock.
void unpack_k(GgmlType type, const uint8_t* b, float* out) {
    using enum GgmlType;
    if (type == Q4_K || type == Q5_K) {
        const float d = half_at(b), dm = half_at(b + 2);
        const auto* s = b + 4;
        const auto* low = b + (type == Q5_K ? 48 : 16);
        for (int g = 0; g < 8; ++g) {
            const int scale = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
            const int bias = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
            for (int j = 0; j < 32; ++j) {
                int q = (low[32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
                if (type == Q5_K) q |= ((b[16 + j] >> g) & 1) << 4;
                out[g * 32 + j] = d * scale * q - dm * bias;
            }
        }
    } else if (type == Q6_K) {
        const float d = half_at(b + 208);
        for (int i = 0; i < 256; ++i) {
            const int lo = (b[(i / 128) * 64 + i % 64] >> (4 * ((i / 64) % 2))) & 15;
            const int hi = (b[128 + (i / 128) * 32 + i % 32] >> (2 * ((i / 32) % 4))) & 3;
            const int scale = static_cast<int8_t>(b[192 + i / 16]);
            out[i] = d * scale * (lo + 16 * hi - 32);
        }
    } else {
        const auto* q = b + (type == Q2_K ? 16 : 32);
        const float d = half_at(b + (type == Q2_K ? 80 : 108));
        const float dm = type == Q2_K ? half_at(b + 82) : 0;
        for (int i = 0; i < 256; ++i) {
            const int g = i / 16;
            const int value = (q[(i / 128) * 32 + i % 32] >> (2 * ((i / 32) % 4))) & 3;
            if (type == Q2_K) {
                out[i] = d * (b[g] & 15) * value - dm * (b[g] >> 4);
            } else {
                const int lo = (b[96 + g % 8] >> (4 * (g / 8))) & 15;
                const int hi = (b[104 + g % 4] >> (2 * (g / 4))) & 3;
                const int offset = (b[i % 32] & (1 << (i / 32))) ? 0 : 4;
                out[i] = d * (lo + hi * 16 - 32) * (value - offset);
            }
        }
    }
}

struct Mapping {
#ifndef _WIN32
    int fd = -1;
    const std::byte* base = nullptr;
    size_t bytes = 0;

    ~Mapping() {
        if (base) munmap(const_cast<std::byte*>(base), bytes);
        if (fd >= 0) close(fd);
    }

    void open(const std::filesystem::path& path) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "Open GGUF");
        struct stat info{};
        if (fstat(fd, &info)) throw std::system_error(errno, std::generic_category(), "Get GGUF size");
        if (!S_ISREG(info.st_mode)) invalid("expected regular GGUF file");
        if (info.st_size < 24) invalid("truncated header");
        bytes = static_cast<size_t>(info.st_size);
        void* view = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (view == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "Map GGUF");
        base = static_cast<const std::byte*>(view);
    }
#else
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
    const std::byte* base = nullptr;
    size_t bytes = 0;

    ~Mapping() {
        if (base) UnmapViewOfFile(base);
        if (mapping) CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }

    static void fail(const char* msg) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), msg);
    }

    void open(const std::filesystem::path& path) {
        file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) fail("Open GGUF");
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file, &size)) fail("Get GGUF size");
        if (size.QuadPart < 24) invalid("truncated header");
        bytes = static_cast<size_t>(size.QuadPart);
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) fail("Create GGUF mapping");
        base = static_cast<const std::byte*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!base) fail("Map GGUF");
    }
#endif
};

struct Reader {
    const std::byte* data;
    size_t remaining;

    const std::byte* take(size_t n) {
        if (remaining < n) invalid("truncated file");
        const auto* p = data;
        data += n;
        remaining -= n;
        return p;
    }

    template<class T> T get() { return read_value<T>(take(sizeof(T))); }

    std::string_view text() {
        const auto n = get<uint64_t>();
        return {reinterpret_cast<const char*>(take(n)), n};
    }

    std::string name() {
        const auto s = text();
        if (s.empty() || s.size() > 65535 || s.find('\0') != s.npos)
            invalid("bad metadata key or tensor name");
        return std::string(s);
    }
};

enum class Kind : uint32_t {
    U8, I8, U16, I16, U32, I32, F32, Bool, String, Array, U64, I64, F64
};

struct Field {
    Kind kind{};
    bool array{};
    size_t count = 1;
    Reader values{};

    explicit Field(Reader& in) {
        kind = in.get<Kind>();
        if (kind == Kind::Array) {
            array = true;
            kind = in.get<Kind>();
            count = in.get<uint64_t>();
            if (count > (1u << 26)) invalid("metadata array too large");
        }
        values = in;
        switch (kind) {
        case Kind::String:
            for (size_t i = 0; i < count; ++i) in.text();
            break;
        case Kind::Bool:
            for (size_t i = 0; i < count; ++i)
                if (in.get<uint8_t>() > 1) invalid("invalid bool");
            break;
        case Kind::U8: case Kind::I8: in.take(count); break;
        case Kind::U16: case Kind::I16: in.take(count * 2); break;
        case Kind::U32: case Kind::I32: case Kind::F32: in.take(count * 4); break;
        case Kind::U64: case Kind::I64: case Kind::F64: in.take(count * 8); break;
        default: invalid("unsupported metadata type or nested array");
        }
        values.remaining -= in.remaining;
    }

    int64_t as_int(Reader& r) const {
        switch (kind) {
        case Kind::Bool: case Kind::U8: return r.get<uint8_t>();
        case Kind::I8: return r.get<int8_t>();
        case Kind::U16: return r.get<uint16_t>();
        case Kind::I16: return r.get<int16_t>();
        case Kind::U32: return r.get<uint32_t>();
        case Kind::I32: return r.get<int32_t>();
        case Kind::U64: {
            auto v = r.get<uint64_t>();
            if (v > INT64_MAX) invalid("metadata integer out of range");
            return static_cast<int64_t>(v);
        }
        case Kind::I64: return r.get<int64_t>();
        default: invalid("expected integer metadata");
        }
    }

    double as_number(Reader& r) const {
        if (kind == Kind::F32) return r.get<float>();
        if (kind == Kind::F64) return r.get<double>();
        return static_cast<double>(as_int(r));
    }
};

} // namespace

std::string_view type_name(GgmlType type) { return layout(type).name; }

size_t row_bytes(GgmlType type, size_t columns) {
    const auto l = layout(type);
    if (!columns || columns % l.elements != 0)
        invalid("incorrect row width for " + std::string(l.name));
    return checked_mul(columns / l.elements, l.bytes);
}

float fp16_to_float(uint16_t bits) {
    const uint32_t sign = uint32_t(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 31;
    const uint32_t frac = bits & 1023;
    if (exp == 0) return (sign ? -0x1p-24f : 0x1p-24f) * frac;
    const uint32_t e = exp == 31 ? 255 : exp + 112;
    return std::bit_cast<float>(sign | (e << 23) | (frac << 13));
}

void dequantize_row(GgmlType type, const void* src, float* dst, size_t columns) {
    using enum GgmlType;
    const auto bytes = row_bytes(type, columns);
    if (type == F32) {
        std::memcpy(dst, src, bytes);
        return;
    }
    const auto* b = static_cast<const uint8_t*>(src);
    if (type == F16 || type == BF16) {
        for (size_t i = 0; i < columns; ++i) {
            const auto v = read_value<uint16_t>(b + i * 2);
            dst[i] = type == F16 ? fp16_to_float(v) : std::bit_cast<float>(uint32_t(v) << 16);
        }
        return;
    }
    const auto l = layout(type);
    for (size_t i = 0; i < columns; i += l.elements, b += l.bytes) {
        if (l.elements == 256) {
            unpack_k(type, b, dst + i);
            continue;
        }
        const float d = half_at(b);
        if (type == Q8_0) {
            for (int j = 0; j < 32; ++j) dst[i+j] = d * static_cast<int8_t>(b[2+j]);
            continue;
        }
        const bool five = type == Q5_0 || type == Q5_1;
        const bool affine = type == Q4_1 || type == Q5_1;
        const float bias = affine ? half_at(b + 2) : 0;
        const auto* q = b + l.bytes - 16;
        const uint32_t high = five ? read_value<uint32_t>(q - 4) : 0;
        const int zero = affine ? 0 : (five ? 16 : 8);
        for (int j = 0; j < 32; ++j) {
            const int lo = (q[j % 16] >> (4 * (j / 16))) & 15;
            const int hi = (high >> j) & 1;
            dst[i+j] = d * (lo + 16 * hi - zero) + bias;
        }
    }
}

const std::byte* TensorView::row(size_t i) const {
    if (i >= rows()) invalid("row out of range: " + name);
    return data + i * row_size;
}

void TensorView::dequantize(size_t i, float* dst) const {
    dequantize_row(type, row(i), dst, cols());
}

struct ModelIndex::Impl {
    Mapping mapping;
    uint64_t total_bytes{};
    std::vector<std::shared_ptr<Impl>> siblings;
    std::unordered_map<std::string, Field> metadata;
    std::vector<TensorView> views;
    std::unordered_map<std::string, size_t> index;

    const Field* lookup(std::string_view key, bool array = false) const {
        const auto it = metadata.find(std::string(key));
        if (it == metadata.end()) return nullptr;
        if (it->second.array != array)
            invalid("expected " + std::string(array ? "array: " : "scalar: ") + it->first);
        return &it->second;
    }
};

ModelIndex::ModelIndex(const std::filesystem::path& path, const Resolve& resolve) : ModelIndex(path, true, resolve) {}

ModelIndex::ModelIndex(const std::filesystem::path& path, bool load_siblings, const Resolve& resolve)
    : impl_(std::make_shared<Impl>()) {
    auto& f = impl_->mapping;
    f.open(resolve ? resolve(path) : path);
    impl_->total_bytes = f.bytes;
    Reader r{f.base, f.bytes};
    if (r.get<uint32_t>() != 0x46554747) invalid("bad magic");
    if (r.get<uint32_t>() != 3) invalid("expected little-endian GGUF v3");
    const auto nt = r.get<uint64_t>(), nk = r.get<uint64_t>();
    if (nt > 1000000 || nk > 1000000 || nt * 33 + nk * 14 > r.remaining)
        invalid("invalid tensor or metadata count");
    for (size_t i = 0; i < nk; ++i) {
        const auto key = r.name();
        if (!impl_->metadata.emplace(key, Field(r)).second)
            invalid("duplicate key: " + key);
    }
    auto count = integer("split.count", 1);
    // Some single-file exports retain zeroed split fields. Require a complete tensor table.
    if (count == 0 && nt && integer("split.no", -1) == 0 &&
        integer("split.tensors.count", -1) == static_cast<int64_t>(nt))
        count = 1;
    const auto shard = integer("split.no", count > 1 ? -1 : 0);
    if (count < 1 || count > 65535 || shard < 0 || shard >= count)
        invalid("invalid split metadata");
    if (load_siblings && shard != 0) invalid("open the first GGUF shard (-00001-of-...)");
    if (count > 1 && !nt) invalid("empty GGUF shard");
    const auto align = integer("general.alignment", 32);
    if (align <= 0 || align % 8 != 0) invalid("invalid alignment");
    std::vector<size_t> offsets;
    for (size_t i = 0; i < nt; ++i) {
        auto& t = impl_->views.emplace_back();
        t.shard = static_cast<uint32_t>(shard);
        t.name = r.name();
        if (!impl_->index.emplace(t.name, i).second) invalid("duplicate tensor: " + t.name);
        t.ndim = r.get<uint32_t>();
        if (!t.ndim || t.ndim > 4) invalid("invalid rank: " + t.name);
        size_t elements = 1;
        for (uint32_t dim = 0; dim < t.ndim; ++dim) {
            t.ne[dim] = r.get<uint64_t>();
            if (!t.ne[dim]) invalid("zero dimension: " + t.name);
            elements = checked_mul(elements, t.ne[dim]);
        }
        t.type = r.get<GgmlType>();
        t.row_size = row_bytes(t.type, t.cols());
        t.bytes = checked_mul(t.row_size, elements / t.cols());
        const size_t off = r.get<uint64_t>();
        if (off % align) invalid("misaligned tensor: " + t.name);
        offsets.push_back(off);
    }
    if (!nt) return;
    const size_t mod = (f.bytes - r.remaining) % align;
    if (mod) r.take(align - mod);
    std::vector<std::pair<size_t, size_t>> ranges;
    for (size_t i = 0; i < nt; ++i) {
        auto& t = impl_->views[i];
        const size_t off = offsets[i];
        if (off > r.remaining || t.bytes > r.remaining - off)
            invalid("tensor outside file: " + t.name);
        t.data = r.data + off;
        ranges.emplace_back(off, off + t.bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i-1].second) invalid("overlapping tensors");

    if (!load_siblings || count == 1) return;
    const auto total = integer("split.tensors.count", -1);
    if (total < count || total > 1000000) invalid("bad split.tensors.count");
    const auto suffix = [count](int64_t n) {
        const auto digits = [](int64_t v) { return std::to_string(100000 + v).substr(1); };
        return "-" + digits(n) + "-of-" + digits(count) + ".gguf";
    };
    auto prefix = path.filename().u8string();
    if (!std::string(prefix.begin(), prefix.end()).ends_with(suffix(1))) invalid("filename disagrees with split.count");
    prefix.resize(prefix.size() - suffix(1).size());
    for (int64_t n = 1; n < count; ++n) {
        auto tail = suffix(n + 1);
        ModelIndex part(path.parent_path() / (prefix + std::u8string(tail.begin(), tail.end())), false, resolve);
        if (part.integer("split.no", -1) != n || part.integer("split.count", -1) != count ||
            part.integer("split.tensors.count", -1) != total ||
            (part.has("general.architecture") && part.architecture() != architecture()))
            invalid("inconsistent metadata for shard " + std::to_string(n + 1));
        if (part.file_size() > UINT64_MAX - impl_->total_bytes) invalid("model too large");
        impl_->total_bytes += part.file_size();
        for (const auto& t : part.tensors()) {
            if (!impl_->index.emplace(t.name, impl_->views.size()).second)
                invalid("duplicate tensor across shards: " + t.name);
            impl_->views.push_back(t);
        }
        impl_->siblings.push_back(part.impl_);
    }
    if (impl_->views.size() != static_cast<size_t>(total)) invalid("wrong combined tensor count");
}

uint64_t ModelIndex::file_size() const { return impl_->total_bytes; }
std::string ModelIndex::architecture() const { return str("general.architecture"); }
const std::vector<TensorView>& ModelIndex::tensors() const { return impl_->views; }

const TensorView* ModelIndex::find(std::string_view name) const {
    auto it = impl_->index.find(std::string(name));
    return it == impl_->index.end() ? nullptr : &impl_->views[it->second];
}

const TensorView& ModelIndex::tensor(std::string_view name) const {
    if (auto* t = find(name)) return *t;
    invalid("missing tensor: " + std::string(name));
}

bool ModelIndex::has(std::string_view key) const {
    return impl_->metadata.contains(std::string(key));
}

int64_t ModelIndex::integer(std::string_view key, int64_t fallback) const {
    auto* f = impl_->lookup(key);
    if (!f) return fallback;
    auto r = f->values;
    return f->as_int(r);
}

double ModelIndex::number(std::string_view key, double fallback) const {
    auto* f = impl_->lookup(key);
    if (!f) return fallback;
    auto r = f->values;
    return f->as_number(r);
}

bool ModelIndex::boolean(std::string_view key, bool fallback) const {
    auto n = integer(key, fallback);
    if (n != 0 && n != 1) invalid("expected boolean: " + std::string(key));
    return n != 0;
}

std::string ModelIndex::str(std::string_view key, std::string_view fallback) const {
    auto* f = impl_->lookup(key);
    if (!f) return std::string(fallback);
    if (f->kind != Kind::String) invalid("expected string: " + std::string(key));
    auto r = f->values;
    return std::string(r.text());
}

std::vector<std::string_view> ModelIndex::strings(std::string_view key) const {
    std::vector<std::string_view> values;
    if (auto* f = impl_->lookup(key, true)) {
        if (f->kind != Kind::String) invalid("expected string array: " + std::string(key));
        auto r = f->values;
        values.reserve(f->count);
        for (size_t i = 0; i < f->count; ++i) values.push_back(r.text());
    }
    return values;
}

std::vector<int64_t> ModelIndex::integers(std::string_view key) const {
    std::vector<int64_t> values;
    if (auto* f = impl_->lookup(key, true)) {
        auto r = f->values;
        values.reserve(f->count);
        for (size_t i = 0; i < f->count; ++i) values.push_back(f->as_int(r));
    }
    return values;
}

std::vector<double> ModelIndex::numbers(std::string_view key) const {
    std::vector<double> values;
    if (auto* f = impl_->lookup(key, true)) {
        auto r = f->values;
        values.reserve(f->count);
        for (size_t i = 0; i < f->count; ++i) values.push_back(f->as_number(r));
    }
    return values;
}

} // namespace dr
