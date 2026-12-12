#include "internal.h"
#include "tensor/ops.h"
#include "tensor/spatial.h"
#include <algorithm>
#include <cmath>

namespace dr::gen::sd {
Map::Map(int height, int width, int channels) : h(height), w(width), c(channels) {
    if (h < 1 || w < 1 || c < 1 || h > 1024 || w > 1024 || c > 10240)
        throw std::invalid_argument("invalid SD1.5 feature map");
    data.resize(size_t(h) * w * c);
}

Map conv(const Map& x, Span weights, Span bias, int kernel, int stride, const Progress& progress, Timings* timings) {
    if ((kernel != 1 && kernel != 3) || (stride != 1 && (stride != 2 || kernel != 3)) ||
        bias.empty() || bias.size() > 1280 || weights.size() != bias.size() * x.c * kernel * kernel)
        throw std::invalid_argument("SD1.5 convolution shape");
    progress.check();
    Map y((x.h + stride - 1) / stride, (x.w + stride - 1) / stride, int(bias.size()));
    if (kernel == 1) {
        auto start = service::Clock::now();
        tensor::linear(x.data.data(), weights.data(), bias.data(), y.data.data(), y.rows(), x.c, y.c);
        if (timings) timings->convolution += service::elapsed(start);
        return y;
    }

    // Match OIHW in the checkpoint without rearranging multi-gigabyte weights.
    const tensor::Spatial shape{x.w,x.h,x.c,y.c,1,kernel,stride,1,false,false};
    const auto begin=service::Clock::now();
    if(tensor::try_spatial(shape,x.data.data(),nullptr,nullptr,weights.data(),bias.data(),y.data.data())) {
        if(timings) timings->convolution+=service::elapsed(begin);
        return y;
    }
    // Only the current strip of im2col rows is materialized, with its real halo.
    const int cols = x.c * 9;
    const int tile = std::min(y.rows(), (64 << 20) / (4 * cols));
    Vec patches(size_t(tile) * cols), zeros(x.c);
    for (int first = 0; first < y.rows(); first += tile) {
        progress.check();
        const int count = std::min(tile, y.rows() - first);
        auto start = service::Clock::now();
        for (int p = 0; p < count; ++p) {
            const int sy = (p + first) / y.w * stride - 1;
            const int sx = (p + first) % y.w * stride - 1;
            const float* source[9];
            for (int k = 0; k < 9; ++k) {
                const int r = sy + k / 3, j = sx + k % 3;
                source[k] = r >= 0 && r < x.h && j >= 0 && j < x.w ? x.pixel(r * x.w + j) : zeros.data();
            }
            float* dst = patches.data() + size_t(p) * cols;
            for (int c = 0; c < x.c; ++c)
                for (int k = 0; k < 9; ++k) *dst++ = source[k][c];
        }
        if (timings) timings->im2col += service::elapsed(start);
        start = service::Clock::now();
        tensor::linear(patches.data(), weights.data(), bias.data(), y.pixel(first), count, cols, y.c);
        if (timings) timings->convolution += service::elapsed(start);
    }
    return y;
}

void group_norm(Map& x, Span weights, Span bias, int groups, float eps) {
    if (groups < 1 || x.c % groups || weights.size() != size_t(x.c) || bias.size() != size_t(x.c) ||
        !(eps > 0)) throw std::invalid_argument("SD1.5 GroupNorm shape");
    const int width = x.c / groups;
    const double count = double(width) * x.rows();
    std::vector<double> sum(groups), squares(groups);
    for (int p = 0; p < x.rows(); ++p) {
        const float* src = x.pixel(p);
        for (int g = 0; g < groups; ++g) {
            double s = 0, sq = 0;
            for (int c = 0; c < width; ++c) {
                const double v = *src++;
                s += v;
                sq += v * v;
            }
            sum[g] += s;
            squares[g] += sq;
        }
    }
    Vec mean(x.c), inv(x.c);
    for (int g = 0; g < groups; ++g) {
        const double m = sum[g] / count;
        const double variance = std::max(0.0, squares[g] / count - m * m);
        const auto scale = float(1.0 / std::sqrt(variance + eps));
        for (int j = g * width; j < (g + 1) * width; ++j) {
            mean[j] = float(m);
            inv[j] = scale * weights[j];
        }
    }
    for (int p = 0; p < x.rows(); ++p) {
        float* pixel = x.pixel(p);
        for (int c = 0; c < x.c; ++c) pixel[c] = (pixel[c] - mean[c]) * inv[c] + bias[c];
    }
}

std::vector<Step> normal_schedule(int steps) {
    if (steps < 1 || steps > 1000) throw std::invalid_argument("invalid step count");
    // Comfy normal interpolates *log* sigma over the scaled-linear training
    // schedule. The discrete epsilon model receives the nearest training step.
    float logs[1000];
    double alpha = 1.0;
    for (int i = 0; i < 1000; ++i) {
        const double root = std::lerp(std::sqrt(0.00085), std::sqrt(0.012), i / 999.);
        alpha *= 1.0 - root * root;
        logs[i] = float(0.5 * std::log((1.0 - alpha) / alpha));
    }
    std::vector<Step> out;
    for (int i = 0; i < steps; ++i) {
        const float t = 999.f - i * 999.f / std::max(steps - 1, 1);
        const int a = int(t), b = std::min(a + 1, 999);
        out.push_back({std::exp(std::lerp(logs[a], logs[b], t - a)), t - a > 0.5f ? b : a});
    }
    out.push_back({0, 0});
    return out;
}

void euler(Vec& x, const Vec& negative, const Vec& positive, float guidance, float dt) {
    if (x.empty() || x.size() != negative.size() || x.size() != positive.size() || !(dt < 0))
        throw std::invalid_argument("SD1.5 latent shape or delta");
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] += dt * (negative[i] + guidance * (positive[i] - negative[i]));
        if (!std::isfinite(x[i])) throw std::runtime_error("nonfinite SD1.5 latent");
    }
}

Map tiled_decode(const Map& x, int tile, int overlap, const Progress& progress,
                 const std::function<Map(Map)>& decode) {
    if (tile <= 0 || overlap <= 0 || tile < 2 * overlap || tile > 128 || x.c != 4)
        throw std::invalid_argument("invalid VAE tile size");
    const int stride = tile - overlap;
    Map result(x.h * 8, x.w * 8, 3);
    Vec weights(result.rows());
    for (int top = 0; top < x.h; top += stride) {
        for (int left = 0; left < x.w; left += stride) {
            progress.check();
            Map region(std::min(tile, x.h - top), std::min(tile, x.w - left), x.c);
            for (int r = 0; r < region.h; ++r)
                std::copy_n(x.pixel((top + r) * x.w + left), region.w * x.c, region.pixel(r * region.w));
            auto chunk = decode(std::move(region));
            if (chunk.h != std::min(tile, x.h - top) * 8 || chunk.w != std::min(tile, x.w - left) * 8 ||
                chunk.c != 3) throw std::runtime_error("wrong VAE tile shape");
            // Complementary linear ramps in each overlap. The normalization
            // keeps even the corners and final partial strip at unit gain.
            auto ramp = [&](int pos, int size, bool before, bool after) {
                int n = overlap * 8 + 1;
                if (before) n = std::min(n, pos + 1);
                if (after) n = std::min(n, size - pos);
                return float(n) / (overlap * 8 + 1);
            };
            for (int r = 0; r < chunk.h; ++r) {
                const float a = ramp(r, chunk.h, top > 0, top + tile < x.h);
                for (int col = 0; col < chunk.w; ++col) {
                    const float w = a * ramp(col, chunk.w, left > 0, left + tile < x.w);
                    const int p = (top * 8 + r) * result.w + left * 8 + col;
                    weights[p] += w;
                    for (int c = 0; c < 3; ++c)
                        result.pixel(p)[c] += w * chunk.pixel(r * chunk.w + col)[c];
                }
            }
            if (left + tile >= x.w) break;
        }
        if (top + tile >= x.h) break;
    }
    for (int p = 0; p < result.rows(); ++p)
        for (int c = 0; c < 3; ++c) result.pixel(p)[c] /= weights[p];
    return result;
}
} // namespace dr::gen::sd
