#pragma once
#include "internal.h"
#include "safetensors/safetensors.h"
#include "tensor/ops.h"

namespace dr::gen::sd {
class Network {
    const safetensors::ModelIndex model;
    tensor::WeightCache cache{model};
    const Progress& progress;

    struct Weight {
        Vec copy;
        Span values;
        Weight(const tensor::View& view, tensor::Shape shape, const std::string& name);
    };
    Weight weight(const std::string& name, tensor::Shape shape) const;
    Map linear(const Map& x, const std::string& name, int out, bool bias = true) const;
    Map convolution(const Map& x, const std::string& name, int out, int kernel = 3, int stride = 1) const;
    Map normalized(Map x, const std::string& name, float eps, bool groups) const;
    Map residual(Map x, const std::string& name, int out, const Map* time) const;
    Map spatial(Map x, const std::string& name, const Map& context) const;
    Map attention(const Map& q, const Map& k, const Map& v, int heads, bool causal = false) const;
public:
    mutable Timings timings;
    Network(const Path& file, const Progress& progress_) : model(file), progress(progress_) {}
    Map clip(const Tokens& tokens) const;
    Map unet(const Map& x, int timestep, const Map& context) const;
    Map decode(Map latent) const;
};
} // namespace dr::gen::sd
