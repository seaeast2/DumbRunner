#pragma once
#include "image.h"
#include <array>
#include <span>
#include <unordered_map>

namespace dr::gen::sd {
using Vec = std::vector<float>;
using Path = std::filesystem::path;
using service::Json;
using service::Progress;

struct Tokens {
    std::array<int, 77> ids;
    int truncated = 0;
};

struct Tokenizer {
    std::unordered_map<std::string, int> vocabulary, ranks;
    explicit Tokenizer(const Path& dir);
    Tokens encode(std::string_view text) const;
};

struct Step {
    float sigma;
    int timestep;
};

std::vector<Step> normal_schedule(int steps);
void euler(Vec& x, const Vec& negative, const Vec& positive, float guidance, float dt);

// Row-major HWC. Pointwise projections and attention share the same layout.
struct Map {
    int h, w, c;
    Vec data;
    Map(int height, int width, int channels);
    int rows() const { return h * w; }
    float* pixel(int p) { return data.data() + size_t(p) * c; }
    const float* pixel(int p) const { return data.data() + size_t(p) * c; }
};

using Span = std::span<const float>;
struct Timings {
    double linear = 0, attention = 0, im2col = 0, convolution = 0;
    Json report() const {
        return {{"linear_ms", linear}, {"attention_ms", attention}, {"im2col_ms", im2col},
                {"conv_linear_ms", convolution}};
    }
};
Map conv(const Map& x, Span weights, Span bias, int kernel, int stride, const Progress& progress,
         Timings* timings = nullptr);
void group_norm(Map& x, Span weights, Span bias, int groups, float eps);
Map tiled_decode(const Map& x, int tile, int overlap, const Progress& progress,
                 const std::function<Map(Map)>& decode);

// Direct comparison harness only. These inputs never originate in a service request.
struct Comparison {
    Span initial_noise;
    int steps = 24;
    std::function<void(const std::string&, const Map&)> trace;
    int vae_tile = 0; // latent pixels, experimental comparison with full-frame decode
};
std::vector<uint8_t> generate(const Path& root, const Json& fields, int width, int height,
                              Progress& progress, Json& metadata, const Comparison& comparison);
} // namespace dr::gen::sd
