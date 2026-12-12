#include "network.h"
#include "tensor/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace dr::gen::sd {
using std::string;
using std::to_string;
namespace {
void add(Map& x, const Map& skip) {
    if (x.c != skip.c || x.h != skip.h || x.w != skip.w) throw std::logic_error("SD1.5 skip dimensions");
    for (size_t i = 0; i < x.data.size(); ++i) x.data[i] += skip.data[i];
}

Map concat(const Map& x, const Map& skip) {
    if (x.h != skip.h || x.w != skip.w) throw std::logic_error("SD1.5 skip resolution");
    Map out(x.h, x.w, x.c + skip.c);
    for (int i = 0; i < x.rows(); ++i) {
        std::copy_n(x.pixel(i), x.c, out.pixel(i));
        std::copy_n(skip.pixel(i), skip.c, out.pixel(i) + x.c);
    }
    return out;
}

Map upsample(const Map& x) {
    Map y(x.h * 2, x.w * 2, x.c);
    for (int i = 0; i < y.rows(); ++i)
        std::copy_n(x.pixel(i / y.w / 2 * x.w + i % y.w / 2), x.c, y.pixel(i));
    return y;
}

void silu(Map& x) {
    for (float& v : x.data) v /= 1.f + std::exp(-v);
}
} // namespace

// The pinned CLIP checkpoint starts its F32 payload at an unaligned offset.
// Copy just that layer. The U-Net and VAE matrices can stay memory-mapped.
Network::Weight::Weight(const tensor::View& view, tensor::Shape shape, const string& name) {
    if (view.shape != shape || view.dtype != tensor::DType::F32 || !view.contiguous())
        throw std::runtime_error("SD1.5 expected F32 and matching axes for " + name);
    if (reinterpret_cast<uintptr_t>(view.data()) % alignof(float)) {
        copy.resize(view.bytes() / sizeof(float));
        std::memcpy(copy.data(), view.data(), view.bytes());
        values = copy;
    } else values = view.floats();
}

Network::Weight Network::weight(const string& name, tensor::Shape shape) const {
    return Weight(model.tensor(name).view, std::move(shape), name);
}

Map Network::linear(const Map& x, const string& name, int out, bool bias) const {
    progress.check();
    const auto w = weight(name + ".weight", {size_t(out), size_t(x.c)});
    Map y(x.h, x.w, out);
    auto start = service::Clock::now();
    tensor::linear(x.data.data(), w.values.data(),
                   bias ? weight(name + ".bias", {size_t(out)}).values.data() : nullptr,
                   y.data.data(), x.rows(), x.c, out);
    timings.linear += service::elapsed(start);
    return y;
}

Map Network::convolution(const Map& x, const string& name, int out, int kernel, int stride) const {
    return conv(x, weight(name + ".weight", {size_t(out), size_t(x.c), size_t(kernel), size_t(kernel)}).values,
                weight(name + ".bias", {size_t(out)}).values, kernel, stride, progress, &timings);
}

Map Network::normalized(Map x, const string& name, float eps, bool groups) const {
    progress.check();
    auto w = weight(name + ".weight", {size_t(x.c)});
    auto b = weight(name + ".bias", {size_t(x.c)});
    if (groups) group_norm(x, w.values, b.values, 32, eps);
    else tensor::layer_norm(x.data.data(), w.values.data(), b.values.data(), x.data.data(), x.rows(), x.c, eps);
    return x;
}

Map Network::attention(const Map& q, const Map& k, const Map& v, int heads, bool causal) const {
    Map result(q.h, q.w, q.c);
    auto start = service::Clock::now();
    const int dim = q.c / heads;
    const float scale = 1.f / std::sqrt(float(dim));
    if (causal) {
        // Only CLIP is triangular. Compute its short rows in one pass without
        // re-dispatching a thread pool / copying K,V to the GPU for each token.
        Vec scores(k.rows());
        for (int i = 0; i < q.rows(); ++i) {
            progress.check();
            for (int h = 0; h < q.c; h += dim) {
                const auto* query = q.pixel(i) + h;
                for (int j = 0; j <= i; ++j) {
                    const auto* key = k.pixel(j) + h;
                    float dot = 0;
                    for (int d = 0; d < dim; ++d) dot += query[d] * key[d];
                    scores[j] = dot * scale;
                }
                tensor::softmax(scores.data(), i + 1);
                auto* dst = result.pixel(i) + h;
                for (int j = 0; j <= i; ++j) {
                    const auto* value = v.pixel(j) + h;
                    for (int d = 0; d < dim; ++d) dst[d] += scores[j] * value[d];
                }
            }
        }
        timings.attention += service::elapsed(start);
        return result;
    }
    // The CUDA backend tiles queries internally and uploads K,V once. On
    // CPU, slice queries here for cancellation while preserving all keys.
    const int block = tensor::device_attention() ? q.rows() : 256;
    for (int i = 0; i < q.rows(); i += block) {
        progress.check();
        tensor::attention(q.pixel(i), k.data.data(), v.data.data(), result.pixel(i),
                          std::min(q.rows() - i, block), k.rows(), heads, dim, scale);
    }
    timings.attention += service::elapsed(start);
    return result;
}

Map Network::clip(const Tokens& tokens) const {
    Map x(1, 77, 768);
    {
        const auto& positions = model.tensor("text_model.embeddings.position_ids").view;
        if (positions.shape != tensor::Shape{1, 77}) throw std::runtime_error("invalid CLIP position shape");
        auto ids = positions.integers();
        const auto pos = weight("text_model.embeddings.position_embedding.weight", {77, 768});
        const auto& vocab = model.tensor("text_model.embeddings.token_embedding.weight").view;
        if (vocab.shape != tensor::Shape{49408, 768} || vocab.dtype != tensor::DType::F32 || !vocab.contiguous())
            throw std::runtime_error("invalid CLIP embedding");
        for (int i = 0; i < 77; ++i) {
            if (ids[i] != i || tokens.ids[i] < 0 || tokens.ids[i] >= 49408)
                throw std::runtime_error("invalid CLIP position or token");
            std::memcpy(x.pixel(i), vocab.data() + size_t(tokens.ids[i]) * 768 * sizeof(float), 768 * sizeof(float));
        }
        for (size_t i = 0; i < x.data.size(); ++i) x.data[i] += pos.values[i];
    }
    for (int layer = 0; layer < 12; ++layer) {
        const string p = "text_model.encoder.layers." + to_string(layer) + ".";
        Map y = normalized(x, p + "layer_norm1", 1e-5f, false);
        y = attention(linear(y, p + "self_attn.q_proj", 768),
                      linear(y, p + "self_attn.k_proj", 768),
                      linear(y, p + "self_attn.v_proj", 768), 12, true);
        add(x, linear(y, p + "self_attn.out_proj", 768));
        y = linear(normalized(x, p + "layer_norm2", 1e-5f, false), p + "mlp.fc1", 3072);
        for (float& v : y.data) v /= 1.f + std::exp(-1.702f * v);  // QuickGELU
        add(x, linear(y, p + "mlp.fc2", 768));
    }
    return normalized(std::move(x), "text_model.final_layer_norm", 1e-5f, false);
}

Map Network::residual(Map x, const string& name, int out, const Map* time) const {
    const float eps = time ? 1e-5f : 1e-6f;
    Map y = normalized(x, name + ".norm1", eps, true);
    silu(y);
    y = convolution(y, name + ".conv1", out);
    if (time) {
        Map t = linear(*time, name + ".time_emb_proj", out);
        for (int r = 0; r < y.rows(); ++r)
            for (int c = 0; c < out; ++c) y.pixel(r)[c] += t.data[c];
    }
    y = normalized(std::move(y), name + ".norm2", eps, true);
    silu(y);
    y = convolution(y, name + ".conv2", out);
    if (out != x.c) x = convolution(x, name + ".conv_shortcut", out, 1);
    add(y, x);
    return y;
}

Map Network::spatial(Map x, const string& name, const Map& context) const {
    const int c = x.c;
    Map y = convolution(normalized(x, name + ".norm", 1e-6f, true), name + ".proj_in", c, 1);
    const auto p = name + ".transformer_blocks.0.";
    for (int i = 1; i <= 2; ++i) {
        const auto attn = p + "attn" + to_string(i) + ".";
        const auto q = normalized(y, p + "norm" + to_string(i), 1e-5f, false);
        const Map& source = i == 1 ? q : context;
        auto result = attention(linear(q, attn + "to_q", c, false),
                                linear(source, attn + "to_k", c, false),
                                linear(source, attn + "to_v", c, false), 8);
        add(y, linear(result, attn + "to_out.0", c));
    }
    {
        Map pair = linear(normalized(y, p + "norm3", 1e-5f, false), p + "ff.net.0.proj", c * 8);
        Map gated(y.h, y.w, c * 4);
        for (int r = 0; r < pair.rows(); ++r) {
            const float* src = pair.pixel(r);
            for (int j = 0; j < gated.c; ++j) {
                const float gate = src[j + gated.c];
                gated.pixel(r)[j] = src[j] * (0.5f * gate * (1.f + std::erf(0.70710678f * gate)));
            }
        }
        add(y, linear(gated, p + "ff.net.2", c));
    }
    add(x, convolution(y, name + ".proj_out", c, 1));
    return x;
}

Map Network::unet(const Map& input, int timestep, const Map& context) const {
    Map time(1, 1, 320);
    for (int i = 0; i < 160; ++i) {
        const float theta = timestep * std::exp(-std::log(10000.f) * i / 160.f);
        time.data[i] = std::cos(theta);
        time.data[i + 160] = std::sin(theta);
    }
    time = linear(time, "time_embedding.linear_1", 1280);
    silu(time);
    time = linear(time, "time_embedding.linear_2", 1280);
    silu(time); // Each residual block applies the same nonlinearity before time_emb_proj.
    constexpr int channels[] = {320, 640, 1280, 1280};
    Map x = convolution(input, "conv_in", 320);
    std::vector<Map> skips;
    skips.reserve(12);
    skips.push_back(x);
    for (int i = 0; i < 4; ++i) {
        const string p = "down_blocks." + to_string(i) + ".";
        for (int j = 0; j < 2; ++j) {
            x = residual(std::move(x), p + "resnets." + to_string(j), channels[i], &time);
            if (i != 3) x = spatial(std::move(x), p + "attentions." + to_string(j), context);
            skips.push_back(x);
        }
        if (i != 3) {
            x = convolution(x, p + "downsamplers.0.conv", channels[i], 3, 2);
            skips.push_back(x);
        }
    }
    x = residual(std::move(x), "mid_block.resnets.0", 1280, &time);
    x = spatial(std::move(x), "mid_block.attentions.0", context);
    x = residual(std::move(x), "mid_block.resnets.1", 1280, &time);
    for (int i = 0; i < 4; ++i) {
        const string p = "up_blocks." + to_string(i) + ".";
        for (int j = 0; j < 3; ++j) {
            x = concat(x, skips.back());
            skips.pop_back();
            x = residual(std::move(x), p + "resnets." + to_string(j), channels[3 - i], &time);
            if (i != 0) x = spatial(std::move(x), p + "attentions." + to_string(j), context);
        }
        if (i != 3) x = convolution(upsample(x), p + "upsamplers.0.conv", channels[3 - i]);
    }
    x = normalized(std::move(x), "conv_norm_out", 1e-5f, true);
    silu(x);
    return convolution(x, "conv_out", 4);
}

Map Network::decode(Map latent) const {
    for (float& v : latent.data) v /= 0.18215f;
    Map x = convolution(latent, "post_quant_conv", 4, 1);
    x = convolution(x, "decoder.conv_in", 512);
    x = residual(std::move(x), "decoder.mid_block.resnets.0", 512, nullptr);
    {
        const string p = "decoder.mid_block.attentions.0.";
        auto y = normalized(x, p + "group_norm", 1e-6f, true);
        y = attention(linear(y, p + "query", 512), linear(y, p + "key", 512),
                      linear(y, p + "value", 512), 1);
        add(x, linear(y, p + "proj_attn", 512));
    }
    x = residual(std::move(x), "decoder.mid_block.resnets.1", 512, nullptr);
    constexpr int channels[] = {512, 512, 256, 128};
    for (int i = 0; i < 4; ++i) {
        const string p = "decoder.up_blocks." + to_string(i) + ".";
        for (int j = 0; j < 3; ++j)
            x = residual(std::move(x), p + "resnets." + to_string(j), channels[i], nullptr);
        if (i != 3) x = convolution(upsample(x), p + "upsamplers.0.conv", channels[i]);
    }
    x = normalized(std::move(x), "decoder.conv_norm_out", 1e-6f, true);
    silu(x);
    return convolution(x, "decoder.conv_out", 3);
}
} // namespace dr::gen::sd
