#include "model/diffusion/internal.h"
#include "tensor/ops.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace dr::gen::sd;
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void close(float value, float expected, const char* message) {
    require(std::abs(value - expected) <= 1e-5f + 1e-4f * std::abs(expected), message);
}

void math() {
    auto schedule = normal_schedule(24);
    require(schedule.size() == 25 && schedule.back().sigma == 0, "Euler end");
    close(schedule[0].sigma, 14.61464f, "initial sigma");
    close(schedule[23].sigma, 0.02916716f, "last sigma");
    require(schedule[0].timestep == 999 && schedule[1].timestep == 956 &&
            schedule[12].timestep == 478 && schedule[23].timestep == 0, "normal timesteps");
    for (int i = 0; i < 24; ++i)
        require(schedule[i].sigma > schedule[i + 1].sigma, "decreasing sigmas");
    Vec x{1, 2};
    euler(x, {3, 4}, {-1, 3}, 6, -0.5f);
    close(x[0], 11.5f, "CFG 0");
    close(x[1], 3.f, "CFG 1");

    Map map(2, 2, 2);
    map.data = {1,10,2,20,3,30,4,40};
    Progress progress;
    Vec kernel(18);
    kernel[4] = 2;
    kernel[5] = 1;
    kernel[9 + 1] = 3;
    auto y = conv(map, kernel, Vec{1}, 3, 1, progress);
    require(y.data == Vec{5,5,41,69}, "OIHW convolution and padding");
    auto stride = conv(map, kernel, Vec{1}, 3, 2, progress);
    require(stride.w == 1 && stride.h == 1 && stride.data[0] == 5, "stride 2 convolution");
    auto point = conv(map, Vec{1,2,-1,1}, Vec{1,-1}, 1, 1, progress);
    require(point.data == Vec{22,8,43,17,64,26,85,35}, "1x1 projection");
    group_norm(map, Vec{1,2}, Vec{2,-1}, 2, 1e-5f);
    for (int i = 0; i < 4; ++i) {
        close(map.pixel(i)[0], 2.f + (i - 1.5f) / std::sqrt(1.25001f), "GroupNorm 0");
        close(map.pixel(i)[1], -1.f + 20.f * (i - 1.5f) / std::sqrt(125.00001f), "GroupNorm 1");
    }
    Map latent(9, 13, 4);
    for (int i = 0; i < latent.rows(); ++i) latent.pixel(i)[0] = float(i);
    auto decoded = tiled_decode(latent, 8, 2, progress, [](Map region) {
        Map chunk(region.h * 8, region.w * 8, 3);
        for (int i = 0; i < chunk.rows(); ++i)
            chunk.pixel(i)[1] = region.pixel(i / chunk.w / 8 * region.w + i % chunk.w / 8)[0];
        return chunk;
    });
    for (int i = 0; i < decoded.rows(); ++i)
        close(decoded.pixel(i)[1], float(i / decoded.w / 8 * latent.w + i % decoded.w / 8), "tile overlap");
    progress.cancel = true;
    try { conv(map, kernel, Vec{0}, 3, 1, progress); }
    catch (const dr::service::Error& err) {
        require(err.code == "cancelled", "wrong cancellation error");
        return;
    }
    throw std::runtime_error("failed to cancel");
}

void tokenizer(const Path& root) {
    const Tokenizer t(root / "tokenizer");
    auto empty = t.encode("");
    require(empty.ids.front() == 49406 && empty.ids.back() == 49407 && !empty.truncated, "padding");
    require(t.encode("  A  yellow TRAIN  ").ids == t.encode("a yellow train").ids, "CLIP case");
    require(t.encode(std::string(76, '7')).truncated == 1, "digit split and truncation");
    auto text = t.encode("a photo of a cat");
    constexpr int expected[] = {49406,320,1125,539,320,2368,49407};
    require(std::equal(std::begin(expected), std::end(expected), text.ids.begin()), "CLIP BPE IDs");
}

// Optional, offline-only entrypoint for scripts/reference_image.py. No file
// paths, tensor dumps or step overrides are exposed through the server.
void compare(const Path& root, const Path& dir) {
    auto config = Json::parse(std::ifstream(dir / "request.json"));
    dr::tensor::configure(config.at("device") == "cuda" ? dr::tensor::Device::Cuda : dr::tensor::Device::Cpu);
    int width = config.at("width"), height = config.at("height");
    require(width >= 64 && height >= 64 && width <= 1024 && height <= 1024, "comparison resolution");
    const Tokenizer t(root / "tokenizer");
    for (const char* key : {"prompt", "negative_prompt"}) {
        auto ids = t.encode(config.at(key).get<std::string>());
        if (config.contains("tokens")) require(config.at("tokens").at(key) == ids.ids, "reference token IDs");
    }
    Vec noise;
    if (std::filesystem::exists(dir / "noise.f32")) {
        noise.resize(size_t(width) * height / 16);
        std::ifstream input(dir / "noise.f32", std::ios::binary);
        input.read(reinterpret_cast<char*>(noise.data()), noise.size() * sizeof(float));
        require(input && input.peek() == EOF, "invalid noise length");
    }
    Comparison options{noise, config.at("steps").get<int>(), [&](const std::string& name, const Map& x) {
        std::ofstream out(dir / ("native_" + name + ".f32"), std::ios::binary);
        out.write(reinterpret_cast<const char*>(x.data.data()), x.data.size() * sizeof(float));
        require(bool(out), "cannot write comparison trace");
        std::cout << name << ' ' << x.h << 'x' << x.w << 'x' << x.c << std::endl;
    }};
    options.vae_tile = config.value("vae_tile", 0);
    Json metadata;
    Progress progress;
    dr::tensor::Workspace workspace([&] { progress.check(); });
    auto rgb = generate(root, config, width, height, progress, metadata, options);
    require(rgb.size() == size_t(width) * height * 3, "RGB output shape");
    std::ofstream(dir / "native.json") << metadata.dump(2);
    std::ofstream(dir / "native.rgb", std::ios::binary).write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
    std::cout << metadata.dump(2) << std::endl;
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    try {
        math();
        if (argc >= 2) tokenizer(argv[1]);
        if (argc == 3) compare(argv[1], argv[2]);
        std::cout << "SD1.5 tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
