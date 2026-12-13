#include "sky.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>

namespace dr::gpu::sky {
namespace {
constexpr int threads=256;
template<class T, bool Maximum=false>
__device__ T reduce(T val,T* shared) {
    const int i=threadIdx.x;
    shared[i]=val;
    __syncthreads();
    for(int stride=threads/2;stride;stride>>=1) {
        if(i<stride) {
            if constexpr(Maximum) shared[i]=fmaxf(shared[i],shared[i+stride]);
            else shared[i]+=shared[i+stride];
        }
        __syncthreads();
    }
    T sum=shared[0];
    __syncthreads();
    return sum;
}

__global__ void layer(const float* x,float* y,const float* scale,const float* bias,int d,bool mod,
                      float* residual,const float* delta,const float* gate) {
    __shared__ double acc[threads];
    x+=blockIdx.x*d;
    y+=blockIdx.x*d;
    double sum=0;
    for(int j=threadIdx.x;j<d;j+=threads) {
        float v=x[j];
        if(residual) {
            int index=blockIdx.x*d+j;
            v+=__fmul_rn(delta[index],gate[j]);
            residual[index]=v;
        }
        sum+=v;
    }
    float mean=float(reduce(sum,acc)/d);
    sum=0;
    for(int j=threadIdx.x;j<d;j+=threads) {
        float a=x[j]-mean;
        sum+=double(a)*a;
    }
    float inv=1.f/sqrtf(float(reduce(sum,acc)/d)+1e-6f);
    for(int j=threadIdx.x;j<d;j+=threads) {
        float s=mod?scale[j]+1.f:scale[j];
        y[j]=__fadd_rn(__fmul_rn((x[j]-mean)*inv,s),bias[j]);
    }
}

// RMS runs across the full model width. The 128 precomputed sine/cosine
// entries for one patch are shared across all attention heads.
__global__ void root(float* x,const float* scale,const float* trig,int d) {
    __shared__ double acc[threads];
    x+=blockIdx.x*d;
    double ss=0;
    for(int j=threadIdx.x;j<d;j+=threads) ss+=double(x[j])*x[j];
    float inv=1.f/sqrtf(float(reduce(ss,acc)/d)+1e-6f);
    if(trig) trig+=blockIdx.x*128;
    for(int j=threadIdx.x*2;j<d;j+=threads*2) {
        float a=x[j]*(scale[j]*inv),b=x[j+1]*(scale[j+1]*inv);
        if(trig) {
            int z=j%128;
            float c=trig[z],s=trig[z+1];
            x[j]=__fsub_rn(__fmul_rn(a,c),__fmul_rn(b,s));
            x[j+1]=__fadd_rn(__fmul_rn(a,s),__fmul_rn(b,c));
        } else {x[j]=a;x[j+1]=b;}
    }
}
__global__ void skip(float* x,const float* delta,const float* gate,int count,int d) {
    int i=int(blockIdx.x)*threads+threadIdx.x;
    if(i<count) x[i]+=gate?__fmul_rn(delta[i],gate[i%d]):delta[i];
}
__global__ void split(const float* rows,float* q,float* k,float* v,int count,int d) {
    int i=int(blockIdx.x)*threads+threadIdx.x;
    if(i<count) {
        const float* p=rows+(i/d)*3*d+i%d;
        q[i]=p[0];k[i]=p[d];v[i]=p[2*d];
    }
}
__global__ void post(float* x,const float* bias,int count,int d,bool gelu) {
    int i=int(blockIdx.x)*threads+threadIdx.x;
    if(i<count) {
        float z=x[i]+bias[i%d];
        x[i]=gelu?z*(.5f*(1.f+tanhf(.79788456f*z*(1.f+.044715f*z*z)))):z;
    }
}

__global__ void update(float* scores,float4* state,int keys,float scale,bool first) {
    __shared__ float acc[threads];
    const int row=blockIdx.x;
    scores+=size_t(row)*keys;
    float peak=-CUDART_INF_F;
    for(int i=threadIdx.x;i<keys;i+=threads) peak=fmaxf(peak,scores[i]*scale);
    peak=reduce<float,true>(peak,acc);
    float4 prev=first?make_float4(peak,0,0,0):state[row];
    peak=fmaxf(peak,prev.x);
    float prior=prev.y*expf(prev.x-peak);
    float sum=0;
    for(int i=threadIdx.x;i<keys;i+=threads) {
        float z=expf(scores[i]*scale-peak);
        scores[i]=z;
        sum+=z;
    }
    float denom=prior+reduce(sum,acc);
    if(!threadIdx.x) state[row]=make_float4(peak,denom,prior/denom,1.f/denom);
}
__global__ void merge(float* y,const float* tile,const float4* state,int count,int dim,bool first) {
    int i=int(blockIdx.x)*threads+threadIdx.x;
    if(i<count) {
        float4 s=state[i/dim];
        y[i]=(first?0.f:y[i]*s.z)+tile[i]*s.w;
    }
}
__global__ void compress(const float* x,void* dst,float* scales,int cols,int bits,int* invalid) {
    __shared__ float acc[threads];
    const size_t base=size_t(blockIdx.x)*cols;
    float peak=0;
    for(int i=threadIdx.x;i<cols;i+=threads) {
        float a=x[base+i];
        if(!isfinite(a) || (bits==16 && fabsf(a)>65504.f)) atomicExch(invalid,1);
        peak=fmaxf(peak,fabsf(a));
    }
    peak=reduce<float,true>(peak,acc);
    float s=peak>0?peak/127.f:1.f;
    if(bits==8 && threadIdx.x==0) scales[blockIdx.x]=s;
    for(int i=threadIdx.x;i<cols;i+=threads) {
        const size_t j=base+i;
        if(bits==16) static_cast<__half*>(dst)[j]=__float2half_rn(x[j]);
        else static_cast<int8_t*>(dst)[j]=int8_t(__float2int_rn(fminf(127.f,fmaxf(-127.f,x[j]/s))));
    }
}
__global__ void expand(const void* src,float* dst,const float* scales,int count,int cols,int bits) {
    int i=int(blockIdx.x)*threads+threadIdx.x;
    if(i<count) dst[i]=bits==16?__half2float(static_cast<const __half*>(src)[i]):
        float(static_cast<const int8_t*>(src)[i])*scales[i/cols];
}
}
void norm(const float* x,float* y,const float* scale,const float* bias,int rows,int d,bool mod) {
    layer<<<rows,threads>>>(x,y,scale,bias,d,mod,nullptr,nullptr,nullptr);
}
void residual_norm(float* x,const float* delta,const float* gate,float* y,
                   const float* scale,const float* bias,int rows,int d) {
    layer<<<rows,threads>>>(x,y,scale,bias,d,false,x,delta,gate);
}
void rms_rotate(float* x,const float* scale,const float* trig,int rows,int d) {
    root<<<rows,threads>>>(x,scale,trig,d);
}
void residual(float* dst,const float* delta,const float* gate,int n,int d) {
    skip<<<(n+threads-1)/threads,threads>>>(dst,delta,gate,n,d);
}
void bias_gelu(float* x,const float* bias,int n,int d,bool gelu) {
    post<<<(n+threads-1)/threads,threads>>>(x,bias,n,d,gelu);
}
void split_qkv(const float* rows,float* q,float* k,float* v,int n,int d) {
    split<<<(n*d+threads-1)/threads,threads>>>(rows,q,k,v,n*d,d);
}
void update_scores(float* scores,float* state,int rows,int keys,float scale,bool first) {
    update<<<rows,threads>>>(scores,reinterpret_cast<float4*>(state),keys,scale,first);
}
void combine(float* dst,const float* tile,const float* state,int rows,int dim,bool first) {
    int n=rows*dim;
    merge<<<(n+threads-1)/threads,threads>>>(dst,tile,reinterpret_cast<const float4*>(state),n,dim,first);
}
void pack(const float* src,void* dst,float* scales,int rows,int cols,int bits,int* invalid) {
    compress<<<rows,threads>>>(src,dst,scales,cols,bits,invalid);
}
void unpack(const void* src,float* dst,const float* scales,int rows,int cols,int bits) {
    int n=rows*cols;
    expand<<<(n+threads-1)/threads,threads>>>(src,dst,scales,n,cols,bits);
}
} // namespace dr::gpu::sky
