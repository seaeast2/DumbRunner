#include "safetensors/safetensors.h"
#include "tensor/graph.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#ifdef _WIN32
#include <process.h>
constexpr auto process_id = _getpid;
#else
#include <unistd.h>
constexpr auto process_id = getpid;
#endif
#include <stdexcept>

namespace fs = std::filesystem;
using dr::safetensors::ModelIndex;
using namespace dr::tensor;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template<class F> void rejects(F fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid input unexpectedly accepted");
}

struct Fixture {
    fs::path root = fs::temp_directory_path() / ("dr-safetensors-" + std::to_string(process_id()));
    fs::path a = root / "a.safetensors", b = root / "b.safetensors";
    fs::path index = root / "model.safetensors.index.json";
    Fixture() { require(fs::create_directory(root), "cannot create test directory"); }
    ~Fixture() {
        std::error_code ignored;
        for (const auto& path : {a, b, index, root}) fs::remove(path, ignored);
    }
    static void write(const fs::path& path, std::string header,
                      std::vector<uint16_t> payload = {}, uint64_t override_size = 0) {
        header.resize((header.size() + 7) / 8 * 8, ' ');
        const uint64_t size = override_size ? override_size : header.size();
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&size), sizeof size);
        out << header;
        if (!payload.empty())
            out.write(reinterpret_cast<const char*>(payload.data()), payload.size() * sizeof(uint16_t));
        require(bool(out), "write test model");
    }
    void json(std::string text) const {
        std::ofstream out(index, std::ios::binary);
        out << text;
        require(bool(out), "write test shard index");
    }
};

void weights() {
    Fixture f;
    f.write(f.a, R"({
        "__metadata__":{"producer":"fixture"},
        "half":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},
        "bias":{"dtype":"BF16","shape":[],"data_offsets":[4,6]},
        "empty":{"dtype":"F32","shape":[0,3],"data_offsets":[6,6]},
        "patch":{"dtype":"F32","shape":[1,1,2,1,1],"data_offsets":[6,14]}
    })", {0x3c00, 0xc000, 0x3fc0, 0, 0x4040, 0, 0x4080});
    f.write(f.b, R"({"other":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})", {0, 0x40a0});
    f.json(R"({"metadata":{"total_size":18},"weight_map":{
        "half":"a.safetensors","bias":"a.safetensors","patch":"a.safetensors",
        "empty":"a.safetensors","other":"b.safetensors"}})");
    {
        ModelIndex m(f.index);
        require(m.tensors().size() == 5 && m.shard_count() == 2, "shard count");
        require(m.file_size() == fs::file_size(f.a) + fs::file_size(f.b), "file bytes");
        require(m.tensor("half").view.to_f32() == std::vector<float>{1, -2}, "F16");
        require(m.tensor("bias").view.to_f32() == std::vector<float>{1.5f}, "BF16 scalar");
        require(m.tensor("empty").view.bytes() == 0, "zero extent");
        require(m.tensor("patch").view.to_f32() == std::vector<float>{3, 4}, "unaligned F32");
        require(m.tensor("patch").view.shape.size() == 5, "5-axis convolution");
        require(m.tensor("other").view.floats()[0] == 5, "F32 mapping");
        rejects([&] { m.tensor("patch").view.floats(); });
        rejects([&] { m.tensor("other").view.writable_floats(); });
        rejects([&] { m.tensor("unknown"); });
    }
    {
        const auto v = ModelIndex(f.a).tensor("half").view;
        require(v.to_f32()[1] == -2, "mapping lifetime");
        rejects([&] { v.integers(); });
    }
    for (const auto* index : {
        R"({"weight_map":{"other":"missing.safetensors"}})",
        R"({"weight_map":{"missing":"b.safetensors"}})",
        R"({"weight_map":{"half":"a.safetensors"}})",
        R"({"weight_map":{"other":"b.safetensors","other":"b.safetensors"}})",
        R"({"weight_map":{"other":"../b.safetensors"}})",
        R"({"weight_map":{"other":"./b.safetensors"}})",
        R"({"weight_map":{"other":"C:b.safetensors"}})",
        R"({"metadata":{"total_size":3},"weight_map":{"other":"b.safetensors"}})"}) {
        f.json(index);
        rejects([&] { ModelIndex invalid(f.index); });
    }
    {
        f.write(f.a, R"({"position_ids":{"dtype":"I64","shape":[1,2],"data_offsets":[0,16]}})",
                {65535,65535,65535,65535,76,0,0,0});
        const auto ids = ModelIndex(f.a).tensor("position_ids").view;
        require(ids.integers() == std::vector<int64_t>{-1, 76}, "I64 position IDs");
        rejects([&] { ids.to_f32(); });
    }
    for (const auto* header : {
        R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
        R"({"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})",
        R"({"x":{"dtype":"F16","shape":[1],"data_offsets":[2,4]}})",
        R"({"x":{"dtype":"F16","shape":[-1],"data_offsets":[0,6]}})",
        R"({"x":{"dtype":"F16","shape":[3.0],"data_offsets":[0,6]}})",
        R"({"x":{"dtype":"F16","shape":[1],"data_offsets":[4,2]}})",
        R"({"x":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}})",
        R"({"x":{"dtype":"F16","shape":[18446744073709551615,2],"data_offsets":[0,6]}})",
        R"({"x":{"dtype":"F16","dtype":"F16","shape":[3],"data_offsets":[0,6]}})",
        R"({"x":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"y":{"dtype":"F16","shape":[2],"data_offsets":[2,6]}})",
        R"({"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"y":{"dtype":"F16","shape":[1],"data_offsets":[4,6]}})",
        R"({"x":{"dtype":"U16","shape":[3],"data_offsets":[0,6]}})",
        R"({"__metadata__":{"invalid":false},"x":{"dtype":"F16","shape":[3],"data_offsets":[0,6]}})",
        R"({"x":{"dtype":"F16","shape":[3],"data_offsets":[0,6]})"}) {
        f.write(f.a, header, {0, 0, 0});
        rejects([&] { ModelIndex invalid(f.a); });
    }
    f.write(f.a, "{}", {}, UINT64_MAX);
    rejects([&] { ModelIndex invalid(f.a); });
}

void views() {
    Buffer buffer = Buffer::allocate(24);
    View x(buffer, DType::F32, {2, 3});
    auto data = x.writable_floats();
    for (size_t i = 0; i < data.size(); ++i) data[i] = float(i);
    View transpose(buffer, DType::F32, {3, 2}, 0, {4, 12});
    require(transpose.to_f32() == std::vector<float>{0, 3, 1, 4, 2, 5}, "strided view");
    rejects([&] { transpose.floats(); });
    rejects([&] { View(buffer, DType::F32, {3, 2}, 4, {4, 12}); });
    rejects([&] { View(buffer, DType::F32, {3, 2}, 0, {UINT64_MAX, 4}); });
    rejects([&] { View(buffer, DType::F32, {UINT64_MAX, 3}); });
    rejects([&] { View(buffer, DType::F32, {3, 2}, 0, {4}); });
    rejects([&] { View(buffer, DType::F32, {}, UINT64_MAX); });
}

void graph_execution() {
    Graph g;
    auto init = [](std::span<const View>, const View& out) {
        std::fill_n(out.writable_floats().data(), 16, 2.f);
    };
    rejects([&] { g.run(); });
    rejects([&] { g.add("missing", {16}, {0}, init); });
    const auto a = g.add("input", {16}, {}, init);
    auto sum = [](std::span<const View> inputs, const View& out) {
        auto dst = out.writable_floats();
        for (size_t i = 0; i < dst.size(); ++i)
            dst[i] = inputs[0].floats()[i] + inputs[1].floats()[i];
    };
    const auto b = g.add("double", {16}, {a, a}, sum);
    const auto c = g.add("add skip", {16}, {a, b}, sum);
    const auto d = g.add("result", {16}, {c, b}, sum);
    const auto layout = g.plan();
    require(layout.slots[a].last_consumer == c && layout.slots[b].last_consumer == d, "last use");
    require(layout.workspace_bytes == 192 && layout.slots[d].offset == layout.slots[a].offset,
            "workspace lifetime reuse");
    rejects([&] { g.run({}, 191); });
    rejects([&] { g.run([] { throw std::runtime_error("cancelled"); }); });
    const View result = g.run({}, 192);
    for (float x : result.floats()) require(x == 10, "graph result");
    Graph overflow;
    overflow.add("huge", {UINT64_MAX / 4}, {}, init);
    rejects([&] { overflow.plan(); });
}
} // namespace

int main() {
    try {
        views();
        graph_execution();
        weights();
        std::cout << "Safetensors and graph tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
