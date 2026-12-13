#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <functional>
#include <array>
#include <map>
#include <string>
#include <json.hpp>

namespace dr::safetensors { class ModelIndex; }
namespace dr::tensor {
enum class Device { Scalar, Cpu, Auto, Cuda };
enum class Payload { Weight, Bias, Activation, ConditionKV, Result };
struct Transfers {
    uint64_t h2d{},d2h{},h2d_calls{},d2h_calls{};
};
struct Timing {
    uint64_t calls{};
    double ms{};
};
struct Counters {
    uint64_t cpu_linear{}, gpu_linear{}, h2d{}, d2h{}, peak_workspace{}, gpu_attention{}, allocations{};
    uint64_t cpu_attention{}, frees{}, allocated{}, freed{}, live{};
    uint64_t cache_reserved{}, peak_cache_reserved{}, cache_used{}, peak_cache_used{};
    uint64_t cache_hits{}, cache_misses{}, cache_hit_bytes{}, cache_miss_bytes{};
    uint64_t timer_errors{};
    double gpu_copy_ms{},gpu_kernel_ms{};
    std::array<Transfers,5> copies{};
    std::map<std::string,uint64_t> cache_reasons, fallback_reasons;
    std::map<std::string,Timing> gpu_events,cpu_ops;
};
// Per-calling-thread execution policy. Workers never share request state.
void configure(Device device, int threads=4, uint64_t reserve=512ull<<20,bool summarize=false);
Counters counters();
nlohmann::json stats_json();
// Count deltas with absolute gauges at end and request high-water marks.
nlohmann::json stats_json(const Counters& before,const Counters& after);
Device configured_device();
uint64_t reserve_bytes();
bool profiling();
void record_copy(Payload kind,bool h2d,uint64_t bytes);
void record_cache(uint64_t bytes,bool hit,const char* reason="hit");
void record_allocation(uint64_t bytes,bool cache=false);
void record_free(uint64_t bytes,bool cache=false);
void record_cache_use(uint64_t bytes,bool added=true);
void record_fallback(const char* reason);
void record_linear(int count=1);
void record_attention();
// Call only between operations. No outstanding views of scratch are legal.
void release_scratch();
// Missing labels inherit their parent. Labels must never contain user input.
struct ProfileScope {
    struct State;
    explicit ProfileScope(const char* stage=nullptr,int step=-1,int block=-1,const char* condition=nullptr);
    ProfileScope(const ProfileScope&)=delete;
    ProfileScope& operator=(const ProfileScope&)=delete;
    ~ProfileScope();
private:
    State* state=nullptr;
};
// Default-stream CUDA events are only recorded when DR_PROFILE=1.
struct GpuTimer {
    explicit GpuTimer(const char* operation,bool copy=false);
    GpuTimer(const GpuTimer&)=delete;
    GpuTimer& operator=(const GpuTimer&)=delete;
    ~GpuTimer();
private:
    const char* name=nullptr;
    bool transfer=false;
};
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
    explicit WeightCache(const safetensors::ModelIndex& model,size_t max_bytes=SIZE_MAX);
    WeightCache(const WeightCache&)=delete;
    WeightCache& operator=(const WeightCache&)=delete;
    ~WeightCache();
};
using Bf16Cache=WeightCache;
bool device_attention();
// All shapes are row major. W[out,in], x[rows,in], y[rows,out].
void linear(const float* x, const float* w, const float* bias, float* y, int rows,int in,int out);
// Last row is an independent one-token sequence. Preserve routing and
// the CPU reduction order used by projecting each sequence separately.
void linear_with_single(const float* x,const float* w,float* y,int rows,int in,int out);
// W1[hidden,width], W2[width,hidden]. Keeps the expanded GELU tile on device.
bool try_gelu_ffn(const float* x,const float* w1,const float* b1,const float* w2,const float* b2,
                  float* y,int rows,int width,int hidden);
// BF16 little-endian W[out,in]. Activations and accumulation stay in FP32.
void linear_bf16(const float* x, const std::byte* w, const float* bias, float* y, int rows,int in,int out);
void layer_norm(const float* x, const float* weight,const float* bias,float* y,int rows,int width,float eps=1e-5f);
void softmax(float* x,int n);
// q[nq,heads,dim], k,v[nk,heads,dim], y[nq,heads,dim]. Full, noncausal attention.
void attention(const float* q,const float* k,const float* v,float* y,int nq,int nk,int heads,int dim,float scale,
               Payload kv_kind=Payload::Activation);
}
