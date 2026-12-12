#pragma once
#include "tts.h"
#include "safetensors/safetensors.h"
#include <array>
#include <span>

namespace dr::gen::tts {
using Vec=std::vector<float>;
using Frame=std::array<int,16>;
using service::Json;
using service::Progress;
using Weights=safetensors::ModelIndex;
using tensor::Shape;

const tensor::View& checked(const Weights& weights,const std::string& name,const Shape& shape);
Vec dense(const Weights& weights,const std::string& name,const Vec& x,int in,int out,bool bias=false);
void silu(Vec& x);
void add(Vec& x,const Vec& y);

struct Cache {
    Vec keys,values;
};
// Each of the three causal decoders has independent positional and KV state.
class Decoder {
    const Weights& weights;
    const std::string prefix;
    const int width,ffn,heads,kv_heads,dim,window;
    const float epsilon;
    int offset=0;
    Vec frequencies;
    std::vector<Cache> caches;
    void attention(Vec& q,Vec& k,const Vec& v,Cache& cache,int rows) const;
public:
    Decoder(const Weights&,std::string prefix,const Json& config);
    Vec forward(Vec x,Progress& progress);
};

// Time-major causal conv1d / transposed conv1d. Used by all synthesis stages.
Vec convolution(const Vec& x,std::span<const float> w,std::span<const float> bias,
                int in,int kernel,int dilation,int stride,Progress& progress);
Vec decode(const Weights& codec,const Json& config,std::span<const Frame> frames,Progress& progress);
Tokenizer tokenizer(const std::filesystem::path& root);
// Teacher-forced verification with the same codec prefix as the reference.
Vec prefix_scores(const std::filesystem::path&,const Json& fields,
                  std::span<const Frame> prefix,Progress&);
}
