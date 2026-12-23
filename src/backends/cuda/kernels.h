#pragma once

// All pointers below refer to device allocations. Operations enqueue on the
// calling thread's default stream. The caller owns memory and synchronization.
namespace dr::gpu {

// type is the numeric GGML tensor type. Matrices use GGUF's native row layout.
void gemv(int type, const void* weight, const float* x, float* y, int rows, int n);
// Input/output vectors have the same stride (in floats). Preserve the
// per-vector accumulation order of gemv for deterministic greedy inference.
inline constexpr int prefill_tile = 8;
void gemv_batch(int type, const void* weight, const float* x, float* y,
                int rows, int n, int count, int stride);
void linear(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out);
void generation_linear(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out);
void gelu_tanh(float* values,int count);
void spatial_rows(float* rows,const float* now,const float* older,const float* previous,int start,int count,
                  int width,int height,int channels,int out_width,int time,int kernel,int stride,int pad,
                  bool upsample,bool channels_last);
// Non-causal attention. Scratch is [queries,heads,keys], no KV cache.
void full_attention(const float* q,const float* k,const float* v,float* y,float* scratch,
                    int queries,int keys,int heads,int dim,float scale);
void attention_scores(const float* q,const float* k,float* scores,int nq,int nk,int heads,int dim);
void attention_values(const float* scores,const float* v,float* y,int nq,int nk,int heads,int dim);
void normalize_scores(float* scores,int nq,int nk,int heads,float scale);
// Internal ActI8x32 mode for quantized matrices. workspace holds 9*n/32
// floats (one scale and eight packed words per group of 32 activations).
void gemv_i8(int type, const void* weight, const float* x, float* y,
             int rows, int n, float* workspace);
void embedding(int type, const void* weight, int token, float* out, int n);
void add(float* dst, const float* src, int n);
void silu_mul(float* gate, const float* up, int n);  // gate = SiLU(gate) * up
void rmsnorm(const float* x, const float* w, float* y, int n, float eps, int heads = 1);
void argmax(const float* x, int n, int* token);

// q: [heads, gated ? 2 : 1, dim], k/v: [kv_heads, dim], out: [heads, dim].
// Modifies q and k in place. qnorm and knorm can be null. inv_freq[nrot/2].
// Cache is [context,kv_heads,dim]. Scratch is heads*(pos+1) floats or larger.
// scale is the full QK multiplier (usually 1/sqrt(dim)); rope_scale multiplies
// rotated Q and K components, e.g. YaRN's attention scaling factor.
void attention(float* q, float* k, const float* v, float* out,
               const float* qnorm, const float* knorm, const float* inv_freq,
               void* keys, void* values, float* scratch,
               int heads, int kv_heads, int dim, int nrot, int pos,
               float eps, float scale, bool neox, bool gated, bool fp16,
               float rope_scale = 1.0f,int rope_t=-1,int rope_h=-1,int rope_w=-1);

// In-place on qkv. History is [(width-1),channels], weights [channels,width].
void conv1d(float* qkv, const float* weight, float* history, int channels, int width);

// qkv concatenates Q, K and V after conv1d. alpha/beta are raw projections.
// A contains the already negative exponential GGUF coefficients. State layout
// [v_heads, dim_v, dim_k] with dim_v == dim_k. out includes RMSNorm and SiLU(z).
void gdn(const float* qkv, const float* z, const float* alpha, const float* beta,
         const float* dt, const float* a, const float* norm, float* state, float* out,
         int k_heads, int v_heads, int dim, float eps);

} // namespace dr::gpu
