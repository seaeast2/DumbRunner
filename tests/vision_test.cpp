#include "model/qwen35_vision/vision.h"
#include "runtime/session.h"
#include "tensor/ops.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

using namespace dr;
namespace {

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
template<class Fn> void rejects(Fn fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid image accepted");
}

std::vector<uint8_t> pixels(int w, int h) {
    std::vector<uint8_t> rgb;
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        rgb.push_back(uint8_t(11 * x + y));
        rgb.push_back(uint8_t(5 * y + x / 7));
        rgb.push_back(uint8_t(x ^ y));
    }
    return rgb;
}

void preprocessing() {
    const auto rgb = pixels(64, 32);
    const auto p = vision::preprocess(rgb, 64, 32, 2048);
    require(p.rows == 2 && p.cols == 4 && p.width == 768 && p.values.size() == rgb.size(), "patch shape");
    size_t i = 0;
    for (int group : {0, 32}) for (int y0 : {0, 16}) for (int x0 : {0, 16})
        for (int c = 0; c < 3; ++c) for (int y = y0; y < y0 + 16; ++y)
            for (int x = x0 + group; x < x0 + group + 16; ++x) {
                float ref = rgb[((64 * y + x) * 3) + c] * (2.f / 255) - 1.f;
                require(std::abs(p.values[i++] - ref) < 2e-7f, "patch ordering or normalization");
            }
    const std::vector<uint8_t> white(3, 255);
    const auto resized = vision::preprocess(white, 1, 1, 1024);
    require(resized.rows == 2 && resized.cols == 2 &&
            std::all_of(resized.values.begin(), resized.values.end(), [](float x) {return x == 1.f;}),
            "constant image resampling");
    rejects([&] { vision::preprocess(rgb, 63, 32, 2048); });
    rejects([&] { vision::preprocess(rgb, 64, 32, 1023); });
    rejects([&] { vision::preprocess(rgb, 64, 0, 2048); });
    rejects([&] { vision::preprocess(rgb, 64, 32, 2048, [] { throw std::invalid_argument("cancelled"); }); });
}

// Optional trace for verify_vision.py. This does not run in model-free CTest.
void real_model(const std::filesystem::path& file, const std::filesystem::path& directory, bool cuda) {
    tensor::configure(cuda ? tensor::Device::Cuda : tensor::Device::Cpu);
    const vision::Encoder encoder(file);
    const auto rgb = pixels(192, 128);
    int polls = 0;
    rejects([&] {
        encoder.encode(rgb, 192, 128, 6144, [&] {
            if (++polls == 12) throw std::invalid_argument("cancelled");
        });
    });
    const auto output = encoder.encode(rgb, 192, 128, 6144, {},
        [&](std::string_view stage, std::span<const float> data) {
            const auto path = directory / (std::string(stage) + ".f32");
            require(!std::filesystem::exists(path), "refusing to overwrite trace");
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(data.data()), data.size_bytes());
            require(bool(f), "cannot write trace");
        });
    require(output.rows == 2 && output.cols == 3 && output.width == 1024 &&
            output.values.size() == 6 * 1024, "vision output shape");
    const auto c = tensor::counters();
    require((cuda ? c.gpu_linear : c.cpu_linear) >= 51, "wrong vision linear backend");
}

using Scores = std::vector<float>;

void compare_scores(const char* stage, const Scores& reference, const Scores& candidate) {
    require(reference.size() >= 5 && reference.size() == candidate.size(), "visual logit count");
    double peak = 0, total = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double error = std::abs(double(reference[i]) - candidate[i]);
        require(std::isfinite(error), "nonfinite visual logits");
        peak = std::max(peak, error);
        total += error;
    }
    auto top = [](const Scores& values) {
        std::vector<size_t> order(values.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](size_t a, size_t b) {
            return values[a] == values[b] ? a < b : values[a] > values[b];
        });
        for (int i = 0; i < 5; ++i) std::cout << ' ' << order[i];
        return order.front();
    };
    std::cout << stage << " vocab=" << reference.size() << " max_abs=" << peak
              << " mean_abs=" << total / reference.size() << " cpu_top5=";
    const auto winner = top(reference);
    std::cout << " auto_top5=";
    const auto actual = top(candidate);
    std::cout << '\n';
    require(peak < 0.01 && total / reference.size() < 0.001, "CPU/auto visual logit mismatch");
    require(winner == actual, "CPU/auto visual winner mismatch");
}

// Optional real-model gate. From the repository root, using a CUDA build:
// build/multi/vision_test.exe --logits models/Qwen3.5-0.8B-Q4_K_M.gguf models/mmproj-Qwen3.5-0.8B-F16.gguf
void visual_logits(const std::filesystem::path& text, const std::filesystem::path& projector) {
    // Reuse verify_vision.py's rectangular fixture. Compute features just once
    // so the CPU/CUDA comparison isolates the language and M-RoPE paths.
    tensor::configure(tensor::Device::Cpu);
    const auto image = vision::Encoder(projector).encode(pixels(192, 128), 192, 128, 6144, {});
    const Model model{ModelIndex(text)};
    require(model.arch == "qwen35" && model.rotary == 64 && model.width == image.width &&
            image.rows == 2 && image.cols == 3, "expected Qwen3.5-0.8B and 2x3 image grid");
    const Tokenizer tok(model.index);
    auto ids = tok.chat("그림을 한 문장으로 설명하세요.");
    const auto prefix = tok.encode("<|im_start|>user\n", false, true);
    require(ids.size() > prefix.size() && std::equal(prefix.begin(), prefix.end(), ids.begin()),
            "unexpected image user prefix");
    auto marker = [&](std::string_view name) {
        const auto encoded = tok.encode(name, false, true);
        require(encoded.size() == 1 && tok.piece(encoded.front(), true) == name, "unknown visual marker");
        return encoded.front();
    };
    const int start = marker("<|vision_start|>"), pad = marker("<|image_pad|>"), end = marker("<|vision_end|>");
    const int offset = int(prefix.size()) + 1;
    const int count = image.rows * image.cols;
    std::vector<int> visual(count + 2, pad);
    visual.front() = start;
    visual.back() = end;
    ids.insert(ids.begin() + prefix.size(), visual.begin(), visual.end());
    require(ids[offset - 1] == start && ids[offset + count] == end &&
            std::count(ids.begin(), ids.end(), pad) == count, "visual marker placement");

    Settings settings;
    settings.mode = cpu::has_avx2() ? cpu::Mode::Avx2 : cpu::Mode::Scalar;
    settings.ctx = 512;
    settings.half = false; // FP32 caches isolate numerical differences from KV rounding.
    settings.chunk = 32;
    Session reference(model, settings);
    settings.gpu_layers = -1;
    settings.chunk = 3; // Split inside the image at a different boundary.
    Session automatic(model, settings);
    const int gpu_layers = int(model.layers.size()) - automatic.placement().split;
    require(gpu_layers > 0, "--logits requires a CUDA build and room for GPU layers");
    std::cout << "visual input_tokens=" << ids.size() << " image_start=" << offset << " pad=" << pad
              << " gpu_layers=" << gpu_layers << " kv=f32\n";
    Scores cpu_first, gpu_first, cpu_next, gpu_next;
    const int token = reference.prefill(ids, offset, image.rows, image.cols, image.values, &cpu_first);
    const int picked = automatic.prefill(ids, offset, image.rows, image.cols, image.values, &gpu_first, []{});
    require(cpu_first.size() == size_t(model.vocab) && automatic.stats().gpu_calls, "missing vision scores or CUDA work");
    compare_scores("first", cpu_first, gpu_first);
    require(token == picked, "first-token selection differs");
    // Feed the same token to both paths to exercise the post-image position delta.
    reference.forward(std::span(&token, 1), &cpu_next);
    automatic.forward(std::span(&token, 1), &gpu_next);
    compare_scores("decode", cpu_next, gpu_next);

    // Same IDs and same vector bytes, different grid. Only the spatial
    // coordinates change. A text-only fallback must not pass this check.
    reference.reset();
    automatic.reset();
    Scores cpu_swapped, gpu_swapped;
    reference.prefill(ids, offset, image.cols, image.rows, image.values, &cpu_swapped);
    automatic.prefill(ids, offset, image.cols, image.rows, image.values, &gpu_swapped);
    compare_scores("grid_3x2", cpu_swapped, gpu_swapped);
    require(cpu_swapped != cpu_first && gpu_swapped != gpu_first, "visual coordinates ignored");
    // Keep the grid too, replacing only the supplied vectors with the
    // normal text embedding for the padding marker at each position.
    automatic.reset();
    std::vector<float> placeholders(image.values.size());
    for (int i = 0; i < count; ++i) model.embed->dequantize(pad, placeholders.data() + i * model.width);
    Scores missing;
    automatic.prefill(ids, offset, image.rows, image.cols, placeholders, &missing);
    require(missing != gpu_first, "visual embeddings ignored");
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        preprocessing();
        if (argc > 1 && std::filesystem::path(argv[1]) == "--logits") {
            require(argc == 4, "usage: vision_test --logits TEXT_GGUF VISION_GGUF");
            visual_logits(argv[2], argv[3]);
        } else if (argc > 1) {
            const bool cuda = argc == 4 && std::filesystem::path(argv[3]) == "--cuda";
            require(argc == 3 || cuda, "usage: vision_test [MODEL OUTPUT_DIRECTORY [--cuda]]");
            real_model(argv[1], argv[2], cuda);
        }
        std::cout << "vision tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
