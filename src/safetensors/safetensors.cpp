#include "safetensors.h"
#include <json.hpp>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <system_error>

namespace dr::safetensors {
namespace {
using Json = nlohmann::json;
using namespace dr::tensor;
namespace fs = std::filesystem;
constexpr uint64_t max_header = 100000000;

[[noreturn]] void invalid(const std::string& message) {
    throw std::runtime_error("Safetensors: " + message);
}
void require(bool condition, const std::string& message) {
    if (!condition) invalid(message);
}

#ifdef _WIN32
struct Mapping {
    HANDLE file = INVALID_HANDLE_VALUE, section = nullptr;
    const std::byte* data = nullptr;
    ~Mapping() {
        if (data) UnmapViewOfFile(data);
        if (section) CloseHandle(section);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
};

Buffer load(const fs::path& path, bool shard) {
    auto m = std::make_shared<Mapping>();
    auto fail = [] {
        throw std::system_error(int(GetLastError()), std::system_category(), "map Safetensors");
    };
    // Open the shard itself without following a final symlink (including
    // Windows junction/reparse points). Paths in an index have no directories.
    m->file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          shard ? FILE_FLAG_OPEN_REPARSE_POINT : FILE_ATTRIBUTE_NORMAL, nullptr);
    if (m->file == INVALID_HANDLE_VALUE) fail();
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(m->file, &info)) fail();
    if (shard) require(!(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT), "indirect shard path");
    const uint64_t bytes = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
    require(bytes > 0 && GetFileType(m->file) == FILE_TYPE_DISK, "expected nonempty regular file");
    m->section = CreateFileMappingW(m->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m->section) fail();
    m->data = static_cast<const std::byte*>(MapViewOfFile(m->section, FILE_MAP_READ, 0, 0, 0));
    if (!m->data) fail();
    return Buffer::mapped(std::shared_ptr<const std::byte>(m, m->data), bytes);
}

#else
Buffer load(const fs::path& path, bool shard) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | (shard ? O_NOFOLLOW : 0));
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "open Safetensors");
    struct stat info{};
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_size <= 0) {
        close(fd);
        invalid("expected nonempty regular file");
    }
    const size_t bytes = info.st_size;
    void* ptr = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    const int error = errno;
    close(fd);
    if (ptr == MAP_FAILED) throw std::system_error(error, std::generic_category(), "map Safetensors");
    return Buffer::mapped(std::shared_ptr<const std::byte>(static_cast<const std::byte*>(ptr),
        [bytes](const std::byte* p) { munmap(const_cast<std::byte*>(p), bytes); }), bytes);
}
#endif

Json parse(const std::byte* bytes, uint64_t length) {
    const char* text = reinterpret_cast<const char*>(bytes);
    require(length && length <= max_header && !std::memchr(text, 0, length), "invalid JSON size or NUL");
    // A default JSON object parser silently keeps the last duplicate field.
    std::vector<std::set<std::string>> keys;
    auto callback = [&](int depth, Json::parse_event_t event, Json& item) {
        using Event = Json::parse_event_t;
        require(depth < 16, "too many nested JSON containers");
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::object_end) keys.pop_back();
        if (event == Event::key && !keys.back().insert(item.get<std::string>()).second)
            invalid("duplicate JSON key");
        return true;
    };
    auto json = Json::parse(text, text + length, callback);
    require(json.is_object(), "expected JSON object");
    return json;
}

uint64_t integer(const Json& value) {
    require(value.is_number_unsigned(), "expected unsigned integer");
    return value.get<uint64_t>();
}

DType dtype(const Json& value) {
    if (value == "F32") return DType::F32;
    if (value == "F16") return DType::F16;
    if (value == "BF16") return DType::BF16;
    if (value == "I64") return DType::I64;
    invalid("unsupported dtype (expected F32, F16, BF16 or I64)");
}

uint64_t read_weights(const Buffer& storage, uint32_t shard, std::vector<Entry>& entries) {
    require(storage.size() >= 10, "truncated header");
    uint64_t length;
    std::memcpy(&length, storage.data(), 8);
    require(length <= storage.size() - 8 && storage.data()[8] == std::byte{'{'}, "invalid header");
    const Json header = parse(storage.data() + 8, length);
    const uint64_t start = 8 + length, bytes = storage.size() - start;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& [name, desc] : header.items()) {
        if (name == "__metadata__") {
            require(desc.is_object(), "invalid metadata");
            for (const auto& value : desc) require(value.is_string(), "non-string metadata");
            continue;
        }
        require(!name.empty() && desc.is_object() && desc.size() == 3, "invalid tensor descriptor");
        auto type = dtype(desc.at("dtype"));
        const auto& dims = desc.at("shape");
        require(dims.is_array() && dims.size() <= 64, "invalid tensor rank");
        Shape shape;
        for (const auto& dim : dims) shape.push_back(integer(dim));
        const auto& offsets = desc.at("data_offsets");
        require(offsets.is_array() && offsets.size() == 2, "invalid data offsets");
        const uint64_t a = integer(offsets[0]), b = integer(offsets[1]);
        require(a <= b && b <= bytes && storage_bytes(type, shape) == b - a,
                "tensor length or range mismatch: " + name);
        ranges.emplace_back(a, b);
        entries.push_back({name, View(storage, type, std::move(shape), start + a), shard});
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t end = 0;
    for (const auto& [a, b] : ranges) {
        require(a == end, "overlapping tensors or gap in payload");
        end = b;
    }
    require(end == bytes, "unindexed data after last tensor");
    return bytes;
}
} // namespace

ModelIndex::ModelIndex(const fs::path& path) {
    const auto input = load(path, false);
    if (path.extension() == L".json") {
        const Json index = parse(input.data(), input.size());
        const auto& weights = index.at("weight_map");
        require(weights.is_object() && !weights.empty(), "empty shard index");
        std::map<std::string, std::set<std::string>> files;
        for (const auto& [name, value] : weights.items()) {
            auto file = value.get<std::string>();
            require(!name.empty() && !file.empty() && file.find_first_of("/\\:") == std::string::npos &&
                    file.find('\0') == std::string::npos && file.ends_with(".safetensors"),
                    "expected a sibling .safetensors filename");
            files[file].insert(name);
        }
        require(files.size() <= 65535, "too many weight shards");
        uint64_t payload = 0;
        for (auto& [name, expected] : files) {
            const auto file = path.parent_path() / fs::path(std::u8string(name.begin(), name.end()));
            const auto data = load(file, true);
            require(data.size() <= UINT64_MAX - bytes_, "combined file size overflow");
            bytes_ += data.size();
            const size_t first = entries_.size();
            payload += read_weights(data, shards_++, entries_);
            for (size_t i = first; i < entries_.size(); ++i)
                require(expected.erase(entries_[i].name) == 1, "unexpected tensor in shard: " + name);
            require(expected.empty(), "missing tensor in shard: " + name);
        }
        if (index.contains("metadata")) {
            const auto& metadata = index.at("metadata");
            require(metadata.is_object(), "invalid index metadata");
            if (metadata.contains("total_size"))
                require(integer(metadata.at("total_size")) == payload, "index total_size mismatch");
        }
    } else {
        bytes_ = input.size();
        read_weights(input, shards_++, entries_);
    }
    for (size_t i = 0; i < entries_.size(); ++i)
        require(index_.emplace(entries_[i].name, i).second, "duplicate tensor");
}

const Entry& ModelIndex::tensor(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    if (it == index_.end()) invalid("missing tensor: " + std::string(name));
    return entries_[it->second];
}
} // namespace dr::safetensors
