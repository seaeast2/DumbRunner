#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <functional>

namespace dr::safetensors { class ModelIndex; }
namespace dr::tensor {
enum class Device { Scalar, Cpu, Auto, Cuda };
struct Counters {
    uint64_t cpu_linear{}, gpu_linear{}, h2d{}, d2h{}, peak_workspace{}, gpu_attention{}, allocations{};
};
// Per-calling-thread execution policy. Workers never share request state.
void configure(Device device, int threads=4, uint64_t reserve=512ull<<20);
Counters counters();
// Reuse GPU scratch within one generation, never across unrelated requests.
struct Workspace {
    explicit Workspace(std::function<void()> check);
    Workspace(const Workspace&)=delete;
    Workspace& operator=(const Workspace&)=delete;
    ~Workspace();
};
// Opt-in for immutable projections. Mappings must outlive this scope.
struct WeightCache {
    explicit WeightCache(size_t bf16_bytes);
    explicit WeightCache(const safetensors::ModelIndex& model);
    WeightCache(const WeightCache&)=delete;
    WeightCache& operator=(const WeightCache&)=delete;
    ~WeightCache();
};
using Bf16Cache=WeightCache;
bool device_attention();
// All shapes are row major. W[out,in], x[rows,in], y[rows,out].
void linear(const float* x, const float* w, const float* bias, float* y, int rows,int in,int out);
// W1[hidden,width], W2[width,hidden]. Keeps the expanded GELU tile on device.
bool try_gelu_ffn(const float* x,const float* w1,const float* b1,const float* w2,const float* b2,
                  float* y,int rows,int width,int hidden);
// BF16 little-endian W[out,in]. Activations and accumulation stay in FP32.
void linear_bf16(const float* x, const std::byte* w, const float* bias, float* y, int rows,int in,int out);
void layer_norm(const float* x, const float* weight,const float* bias,float* y,int rows,int width,float eps=1e-5f);
void softmax(float* x,int n);
// q[nq,heads,dim], k,v[nk,heads,dim], y[nq,heads,dim]. Full, noncausal attention.
void attention(const float* q,const float* k,const float* v,float* y,int nq,int nk,int heads,int dim,float scale);
}
