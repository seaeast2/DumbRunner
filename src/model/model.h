#pragma once
#include "gguf/gguf.h"
#include <vector>
#include <deque>
#include <string>

namespace dr {
using Weight = const TensorView*;
struct Layer {
    Weight norm{}, post{}, gate{}, up{}, down{};
    Weight q{}, k{}, v{}, qbias{}, kbias{}, vbias{}, qnorm{}, knorm{}, out{};
    Weight qkv{}, z{}, conv{}, dt{}, a{}, alpha{}, beta{}, ssm_norm{};
    bool recurrent() const { return conv != nullptr; }
    std::vector<Weight> matrices() const;
    std::vector<Weight> vectors() const;
    uint64_t weight_bytes() const;
};

struct Model {
    ModelIndex index;
    // Non-owning row slices keep a stable address for packed projection matrices.
    std::deque<TensorView> slices;
    std::string arch;
    int width{}, hidden{}, vocab{}, context{}, heads{}, kv_heads{}, dim{}, rotary{};
    int sk{}, sv{}, sd{}, kernel{}, channels{};
    float eps{}, scale{}, rope_scale{1}, temp{};
    int original_ctx{};
    bool neox{}, gated{};
    std::vector<float> frequencies;
    Weight embed{}, output{}, norm{};
    std::vector<Layer> layers;
    explicit Model(const ModelIndex& file);
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    uint64_t cache(const Layer& layer, int ctx, bool half) const;
    float attention_scale(int pos) const;
};
}
