#pragma once

namespace dr::gpu::sky {
// All inputs point to device buffers. Interleaved [row, head, dim] layout.
void norm(const float* x,float* y,const float* scale,const float* bias,
          int rows,int d,bool modulated);
void residual_norm(float* x,const float* delta,const float* gate,float* y,
                   const float* scale,const float* bias,int rows,int d);
void rms_rotate(float* x,const float* scale,const float* trig,int rows,int d);
void residual(float* dst,const float* delta,const float* gate,int n,int d);
void bias_gelu(float* x,const float* bias,int n,int d,bool gelu);
void split_qkv(const float* rows,float* q,float* k,float* v,int n,int d);
// Store (running maximum, running sum, previous-output coefficient, tile
// coefficient) per query/head. Each PV tile is combined before overwriting it.
void update_scores(float* scores,float* state,int rows,int keys,float scale,bool first);
void combine(float* dst,const float* tile,const float* state,int rows,int dim,bool first);
// Weight-only compression. Scales are per output channel for signed INT8.
void pack(const float* src,void* dst,float* scales,int rows,int cols,int bits,int* invalid);
void unpack(const void* src,float* dst,const float* scales,int rows,int cols,int bits);
}
