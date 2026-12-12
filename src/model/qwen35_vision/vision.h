#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace dr::vision {

struct Features {
    int rows, cols, width;
    std::vector<float> values;
};

using Check = std::function<void()>;
using Trace = std::function<void(std::string_view, std::span<const float>)>;

// 16x16 patches in 2x2 merge-group order. The identical temporal slices
// for a still image are folded into the patch projection weights.
Features preprocess(std::span<const uint8_t> rgb, int width, int height,
                    int max_pixels, const Check& check = {});

class Encoder {
public:
    explicit Encoder(const std::filesystem::path& file);
    // Each row-major output vector is one image token, after spatial merging.
    Features encode(std::span<const uint8_t> rgb, int width, int height, int max_pixels,
                    const Check& check, const Trace& trace = {}) const;
private:
    struct Weights;
    std::shared_ptr<const Weights> weights_;
};

} // namespace dr::vision
