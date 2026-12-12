#include "model/qwen35_vision/vision.h"
#include "gguf/gguf.h"
#include "safetensors/safetensors.h"
#include "tensor/graph.h"
#include "tensor/ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace dr::vision {
namespace {

// Qwen3.5-0.8B. Reject other profiles instead of pairing a different
// projector with the text model merely because the file is a CLIP GGUF.
constexpr int patch = 16, merge = 2, stride = patch * merge;
constexpr int channels = 3 * patch * patch, hidden = 768, heads = 12;
constexpr int head_dim = hidden / heads, feed_forward = 3072, layers = 12;
constexpr int positions = 48, merged = hidden * merge * merge, output = 1024;
using Vec = std::vector<float>;

void poll(const Check& check) {
    if (check) check();
}

std::pair<int, int> image_size(int w, int h, int max_pixels) {
    if (w < 1 || h < 1 || w > 32768 || h > 32768 || int64_t(w) * h > 67108864 ||
        std::max(w, h) > 200 * std::min(w, h))
        throw std::invalid_argument("unsupported image dimensions");
    if (max_pixels < stride * stride || max_pixels > 1048576)
        throw std::invalid_argument("vision pixel budget must be 1024..1048576");
    const int budget = max_pixels / (stride * stride);
    const int minimum = std::min(budget, 64);
    int x = int(std::nearbyint(double(w) / stride)), y = int(std::nearbyint(double(h) / stride));
    if (x * y < minimum) {
        const double scale = std::sqrt(double(minimum) / (double(w) * h));
        x = int(std::ceil(w * scale));
        y = int(std::ceil(h * scale));
    }
    // The local memory limit takes precedence if rounding up exceeds it.
    if (x * y > budget) {
        const double scale = std::sqrt(double(budget) / (double(w) * h));
        x = std::clamp(int(std::floor(w * scale)), 1, budget);
        y = std::clamp(int(std::floor(h * scale)), 1, budget / x);
    }
    return {x * stride, y * stride};
}

// Separable antialiased bicubic resampling at pixel centers. Round after
// each pass, as in the uint8 reference image processor.
struct Filter {
    int begin;
    std::vector<double> weights;
};

std::vector<Filter> filters(int in, int out) {
    const double step = double(in) / out, support = std::max(step, 1.0);
    std::vector<Filter> result;
    for (int i = 0; i < out; ++i) {
        const double center = (i + 0.5) * step - 0.5;
        Filter f{std::max(0, int(std::ceil(center - 2 * support))), {}};
        const int end = std::min(in, int(std::floor(center + 2 * support)) + 1);
        double total = 0;
        for (int j = f.begin; j < end; ++j) {
            const double t = std::abs(j - center) / support;
            const double weight = t <= 1 ? (1.5 * t - 2.5) * t * t + 1
                                         : ((-0.5 * t + 2.5) * t - 4) * t + 2;
            total += weight;
            f.weights.push_back(weight);
        }
        for (double& a : f.weights) a /= total;
        result.push_back(std::move(f));
    }
    return result;
}

void sample(const uint8_t* src, int step, const Filter& f, uint8_t* dst) {
    double rgb[3]{};
    size_t offset = size_t(f.begin) * step;
    for (double weight : f.weights) {
        for (int c = 0; c < 3; ++c) rgb[c] += weight * src[offset + c];
        offset += step;
    }
    for (int c = 0; c < 3; ++c) dst[c] = uint8_t(std::clamp(int(rgb[c] + 0.5), 0, 255));
}

std::vector<uint8_t> resize(std::span<const uint8_t> rgb, int w, int h, int ow, int oh, const Check& check) {
    const auto fx = filters(w, ow), fy = filters(h, oh);
    std::vector<uint8_t> tmp(size_t(ow) * h * 3), result(size_t(ow) * oh * 3);
    for (int y = 0; y < h; ++y) {
        if (y % 32 == 0) poll(check);
        for (int x = 0; x < ow; ++x)
            sample(rgb.data() + size_t(y) * w * 3, 3, fx[x], tmp.data() + (size_t(y) * ow + x) * 3);
    }
    for (int y = 0; y < oh; ++y) {
        if (y % 32 == 0) poll(check);
        for (int x = 0; x < ow; ++x)
            sample(tmp.data() + x * 3, ow * 3, fy[y], result.data() + (size_t(y) * ow + x) * 3);
    }
    return result;
}

std::pair<int, int> coordinates(int i, int cols) {
    const int group = i / 4;
    return {2 * (group / (cols / 2)) + i / 2 % 2, 2 * (group % (cols / 2)) + i % 2};
}

void validate_weights(const Vec& weights, const std::string& name) {
    if (!std::all_of(weights.begin(), weights.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("nonfinite Qwen vision weights: " + name);
}

// Shape arguments list the fastest-varying dimension first, as in GGUF.
Vec unpack(const ModelIndex& m, const std::string& name, std::initializer_list<int> shape) {
    const TensorView& t = m.tensor(name);
    if (t.ndim != shape.size() || !std::equal(shape.begin(), shape.end(), t.ne,
        [](int a, uint64_t b) { return uint64_t(a) == b; }))
        throw std::runtime_error("wrong Qwen vision tensor shape: " + name);
    if (t.type != GgmlType::F32 && t.type != GgmlType::F16 && t.type != GgmlType::BF16)
        throw std::runtime_error("expected floating point Qwen vision tensor: " + name);
    Vec out(t.cols() * t.rows());
    dequantize_row(t.type, t.data, out.data(), out.size());
    validate_weights(out, name);
    return out;
}

Vec unpack(const safetensors::ModelIndex& m, const std::string& name, std::initializer_list<int> shape) {
    const auto& t = m.tensor("model.visual." + name).view;
    const tensor::Shape expected(std::rbegin(shape), std::rend(shape));
    if (t.shape != expected) throw std::runtime_error("wrong Qwen vision tensor shape: " + name);
    auto out = t.to_f32();
    validate_weights(out, name);
    return out;
}

Vec temporal_projection(const safetensors::ModelIndex& m) {
    // Conv3d layout [hidden, RGB, time, height, width]. A still contributes
    // identical pixels to both frames, so their weights can be summed once.
    const auto kernel = unpack(m, "patch_embed.proj.weight", {patch, patch, 2, 3, hidden});
    Vec out(hidden * channels);
    constexpr int plane = patch * patch;
    for (int i = 0; i < hidden * 3; ++i)
        for (int j = 0; j < plane; ++j)
            out[i * plane + j] = kernel[2 * i * plane + j] + kernel[(2 * i + 1) * plane + j];
    return out;
}

struct Linear {
    int in, out;
    Vec w, b;

    template<typename Source>
    Linear(const Source& m, const std::string& name, int inputs, int outputs)
        : in(inputs), out(outputs), w(unpack(m, name + ".weight", {in, out})),
          b(unpack(m, name + ".bias", {out})) {}

    void apply(std::span<const float> x, std::span<float> y) const {
        const int n = int(x.size() / in);
        if (x.size() != size_t(n) * in || y.size() != size_t(n) * out)
            throw std::logic_error("vision linear shape mismatch");
        tensor::linear(x.data(), w.data(), b.data(), y.data(), n, in, out);
    }
};

struct Norm {
    Vec w, b;
    template<typename Source>
    Norm(const Source& m, const std::string& name)
        : w(unpack(m, name + ".weight", {hidden})), b(unpack(m, name + ".bias", {hidden})) {}
    void apply(std::span<const float> x, std::span<float> y, float eps) const {
        if (x.size() != y.size() || x.size() % hidden)
            throw std::logic_error("vision norm shape mismatch");
        tensor::layer_norm(x.data(), w.data(), b.data(), y.data(), int(x.size() / hidden), hidden, eps);
    }
};

struct Block {
    Norm norm1, norm2;
    Linear qkv, proj, up, down;
    Block(const ModelIndex& m, const std::string& p)
        : norm1(m, p + "ln1"), norm2(m, p + "ln2"),
          qkv(m, p + "attn_qkv", hidden, 3 * hidden), proj(m, p + "attn_out", hidden, hidden),
          up(m, p + "ffn_up", hidden, feed_forward), down(m, p + "ffn_down", feed_forward, hidden) {}
    Block(const safetensors::ModelIndex& m, const std::string& p)
        : norm1(m, p + "norm1"), norm2(m, p + "norm2"),
          qkv(m, p + "attn.qkv", hidden, 3 * hidden), proj(m, p + "attn.proj", hidden, hidden),
          up(m, p + "mlp.linear_fc1", hidden, feed_forward),
          down(m, p + "mlp.linear_fc2", feed_forward, hidden) {}
};

// The learned grid uses bilinear interpolation with both corners aligned.
// Rotary positions instead use integer (row, column) coordinates.
struct Grid {
    static constexpr int half = head_dim / 2, quarter = half / 2;
    Vec cosine, sine;

    void initialize(int rows, int cols, const Vec& table, std::span<float> x) {
        cosine.resize(size_t(rows) * cols * half);
        sine.resize(cosine.size());
        for (int i = 0; i < rows * cols; ++i) {
            const auto [r, c] = coordinates(i, cols);
            const float y = float(r * (positions - 1)) / (rows - 1);
            const float z = float(c * (positions - 1)) / (cols - 1);
            const int top = std::min(int(y), positions - 2), left = std::min(int(z), positions - 2);
            const float* a = table.data() + (top * positions + left) * hidden;
            const float* b = a + positions * hidden;
            for (int j = 0; j < hidden; ++j) {
                const float u = std::lerp(a[j], a[j + hidden], z - left);
                const float v = std::lerp(b[j], b[j + hidden], z - left);
                x[i * hidden + j] += std::lerp(u, v, y - top);
            }
            for (int d = 0; d < half; ++d) {
                const float angle = (d < quarter ? r : c) * std::pow(10000.f, -float(d % quarter) / quarter);
                cosine[i * half + d] = std::cos(angle);
                sine[i * half + d] = std::sin(angle);
            }
        }
    }

    void rotate(int i, const float* src, float* dst) const {
        for (int h = 0; h < hidden; h += head_dim) {
            for (int d = 0; d < half; ++d) {
                const float c = cosine[i * half + d], s = sine[i * half + d];
                const float a = src[h + d], b = src[h + d + half];
                dst[h + d] = a * c - b * s;
                dst[h + d + half] = b * c + a * s;
            }
        }
    }
};
} // namespace

Features preprocess(std::span<const uint8_t> rgb, int width, int height, int max_pixels, const Check& check) {
    poll(check);
    const auto [w, h] = image_size(width, height, max_pixels);
    if (rgb.size() != size_t(width) * height * 3)
        throw std::invalid_argument("expected tightly packed RGB24 image");
    std::vector<uint8_t> resized;
    if (w != width || h != height) {
        resized = resize(rgb, width, height, w, h, check);
        rgb = resized;
    }
    Features patches{h / patch, w / patch, channels, Vec(size_t(w) * h * 3)};
    float* dst = patches.values.data();
    for (int i = 0; i < patches.rows * patches.cols; ++i) {
        const auto [r, c] = coordinates(i, patches.cols);
        for (int k = 0; k < 3; ++k)
            for (int y = 0; y < patch; ++y)
                for (int x = 0; x < patch; ++x) {
                    const int pixel = (r * patch + y) * w + c * patch + x;
                    *dst++ = float(rgb[3 * pixel + k]) / 127.5f - 1.f;
                }
    }
    return patches;
}

struct Encoder::Weights {
    float eps;
    Vec patch_w, patch_b, pos;
    std::vector<Block> blocks;
    Norm post;
    Linear fc1, fc2;

    static const ModelIndex& validate(const ModelIndex& m) {
        if (m.architecture() != "clip" || !m.boolean("clip.has_vision_encoder") ||
            m.str("clip.projector_type") != "qwen3vl_merger" ||
            m.integer("clip.vision.projection_dim") != output ||
            m.integer("clip.vision.patch_size") != patch ||
            m.integer("clip.vision.spatial_merge_size") != merge ||
            m.integer("clip.vision.embedding_length") != hidden ||
            m.integer("clip.vision.feed_forward_length") != feed_forward ||
            m.integer("clip.vision.block_count") != layers ||
            m.integer("clip.vision.attention.head_count") != heads ||
            m.numbers("clip.vision.image_mean") != std::vector<double>(3, 0.5) ||
            m.numbers("clip.vision.image_std") != std::vector<double>(3, 0.5))
            throw std::runtime_error("expected Qwen3.5-0.8B vision projector");
        for (auto flag : m.integers("clip.vision.is_deepstack_layers"))
            if (flag) throw std::runtime_error("unsupported vision deepstack projection");
        return m;
    }

    explicit Weights(const ModelIndex& m)
        : eps(float(validate(m).number("clip.vision.attention.layer_norm_epsilon", 1e-6))),
          patch_w(unpack(m, "v.patch_embd.weight", {patch, patch, 3, hidden})),
          patch_b(unpack(m, "v.patch_embd.bias", {hidden})),
          pos(unpack(m, "v.position_embd.weight", {hidden, positions * positions})),
          post(m, "v.post_ln"), fc1(m, "mm.0", merged, merged), fc2(m, "mm.2", merged, output) {
        if (!std::isfinite(eps) || eps <= 0) throw std::runtime_error("invalid vision LayerNorm epsilon");
        const Vec second = unpack(m, "v.patch_embd.weight.1", {patch, patch, 3, hidden});
        for (size_t i = 0; i < patch_w.size(); ++i) patch_w[i] += second[i];
        blocks.reserve(layers);
        for (int i = 0; i < layers; ++i) blocks.emplace_back(m, "v.blk." + std::to_string(i) + ".");
    }

    explicit Weights(const safetensors::ModelIndex& m)
        : eps(1e-6f), patch_w(temporal_projection(m)), patch_b(unpack(m, "patch_embed.proj.bias", {hidden})),
          pos(unpack(m, "pos_embed.weight", {hidden, positions * positions})),
          post(m, "merger.norm"), fc1(m, "merger.linear_fc1", merged, merged),
          fc2(m, "merger.linear_fc2", merged, output) {
        // A full checkpoint may include language weights alongside this subtree.
        const auto count = std::count_if(m.tensors().begin(), m.tensors().end(),
            [](const auto& t) { return t.name.starts_with("model.visual."); });
        if (count != 9 + 12 * layers) throw std::runtime_error("expected Qwen3.5-0.8B visual tensors");
        blocks.reserve(layers);
        for (int i = 0; i < layers; ++i) blocks.emplace_back(m, "blocks." + std::to_string(i) + ".");
    }
};

Encoder::Encoder(const std::filesystem::path& file) {
    if (file.extension() == L".safetensors" || file.extension() == L".json")
        weights_ = std::make_shared<Weights>(safetensors::ModelIndex(file));
    else
        weights_ = std::make_shared<Weights>(ModelIndex(file));
}

Features Encoder::encode(std::span<const uint8_t> rgb, int width, int height, int max_pixels,
                         const Check& check, const Trace& trace) const {
    const auto& w = *weights_;
    const auto patches = preprocess(rgb, width, height, max_pixels, check);
    if (trace) trace("patches", patches.values);
    const int n = patches.rows * patches.cols;
    using Inputs = std::span<const tensor::View>;
    using Output = const tensor::View&;
    tensor::Graph graph;
    const tensor::Shape shape{size_t(n), hidden};
    Grid grid;
    auto x = graph.add("patches", shape, {}, [&](Inputs, Output dest) {
        const auto out = dest.writable_floats();
        tensor::linear(patches.values.data(), w.patch_w.data(), w.patch_b.data(), out.data(),
                       n, channels, hidden);
        grid.initialize(patches.rows, patches.cols, w.pos, out);
        if (trace) trace("positions", out);
    });
    auto norm = [&](tensor::Graph::Id input, const Norm& op) {
        return graph.add("layer_norm", shape, {input}, [&](Inputs src, Output dest) {
            op.apply(src[0].floats(), dest.writable_floats(), w.eps);
        });
    };
    auto residual = [&](tensor::Graph::Id input, tensor::Graph::Id skip, const Linear& op, int layer) {
        return graph.add("linear + residual", shape, {input, skip}, [&, layer](Inputs src, Output dest) {
            const auto out = dest.writable_floats();
            const auto previous = src[1].floats();
            op.apply(src[0].floats(), out);
            for (size_t j = 0; j < out.size(); ++j) out[j] += previous[j];
            if (trace && layer >= 0) trace("block" + std::to_string(layer), out);
        });
    };
    for (int i = 0; i < layers; ++i) {
        const Block& block = w.blocks[i];
        auto qkv = graph.add("QKV", {size_t(n), 3, hidden}, {norm(x, block.norm1)},
            [&](Inputs src, Output dest) { block.qkv.apply(src[0].floats(), dest.writable_floats()); });
        auto rotated = graph.add("vision RoPE", {3, size_t(n), hidden}, {qkv}, [&](Inputs src, Output dest) {
            const auto in = src[0].floats();
            float* q = dest.writable_floats().data();
            float* k = q + n * hidden;
            float* v = k + n * hidden;
            for (int t = 0; t < n; ++t) {
                const float* row = in.data() + t * hidden * 3;
                grid.rotate(t, row, q + t * hidden);
                grid.rotate(t, row + hidden, k + t * hidden);
                std::copy_n(row + 2 * hidden, hidden, v + t * hidden);
            }
        });
        auto attn = graph.add("attention", shape, {rotated}, [&](Inputs src, Output dest) {
            const float* q = src[0].floats().data();
            tensor::attention(q, q + n * hidden, q + 2 * n * hidden, dest.writable_floats().data(),
                              n, n, heads, head_dim, 1.f / std::sqrt(float(head_dim)));
        });
        x = residual(attn, x, block.proj, -1);
        auto up = graph.add("up + GELU", {size_t(n), feed_forward}, {norm(x, block.norm2)},
            [&](Inputs src, Output dest) {
                const auto out = dest.writable_floats();
                block.up.apply(src[0].floats(), out);
                // The ViT uses GELU(tanh); the final merger uses exact GELU.
                for (float& z : out)
                    z *= 0.5f * (1.f + std::tanh(0.79788456f * z * (1.f + 0.044715f * z * z)));
            });
        x = residual(up, x, block.down, i);
    }
    const auto tokens = size_t(n) / (merge * merge);
    auto pooled = graph.add("spatial merge", {tokens, merged}, {norm(x, w.post)}, [&](Inputs src, Output dest) {
        const auto out = dest.writable_floats();
        w.fc1.apply(src[0].floats(), out);
        for (float& z : out) z *= 0.5f * (1.f + std::erf(0.70710678f * z));
    });
    graph.add("image projection", {tokens, output}, {pooled}, [&](Inputs src, Output dest) {
        w.fc2.apply(src[0].floats(), dest.writable_floats());
    });
    const auto projected = graph.run(check);
    const auto values = projected.floats();
    Features result{patches.rows / merge, patches.cols / merge, output, Vec(values.begin(), values.end())};
    if (!std::all_of(result.values.begin(), result.values.end(), [](float z) { return std::isfinite(z); }))
        throw std::runtime_error("nonfinite Qwen vision features");
    if (trace) trace("features", result.values);
    return result;
}

} // namespace dr::vision
