#include "ops.h"
#include "spatial.h"
#include "safetensors/safetensors.h"
#include "runtime/workers.h"
#include "runtime/budget.h"
#include "backends/cpu/cpu.h"
#include <bit>
#include <cstring>
#include <cmath>
#include <memory>
#include <stdexcept>
#ifdef DR_CUDA
#include <cuda_runtime_api.h>
#include <unordered_map>
#include "backends/cuda/kernels.h"
#endif

namespace dr::tensor {
void linear_avx(const float*,const float*,const float*,float*,int,int,int,int,int);
void linear_bf16_avx(const float*,const std::byte*,const float*,float*,int,int,int,int,int);
void attention_avx(const float*,const float*,const float*,float*,int,int,int,int,float,int,int);
namespace {
struct Execution {
    std::function<void()> check;
#ifdef DR_CUDA
    float* buffer=nullptr;
    size_t capacity=0;
    // Contiguous BF16 matrices followed by a small matvec I/O area.
    std::byte* cache=nullptr;
    bool mapped=false;
    size_t cache_bytes=0,used=0;
    struct Resident { size_t offset,bytes; };
    std::unordered_map<const std::byte*,Resident> resident;
#endif
    Device device=Device::Cpu;
    uint64_t reserve=512ull<<20;
    int threads=4;
    bool vectorized=cpu::has_avx2() && cpu::features().fma;
    Counters metrics;
    std::unique_ptr<Workers> pool;
    Workers& workers() {
        if(!pool) pool=std::make_unique<Workers>(threads);
        return *pool;
    }
};
thread_local Execution exec;
void valid(bool correct) { if(!correct) throw std::invalid_argument("invalid tensor shape or buffer"); }
#ifdef DR_CUDA
constexpr size_t io_bytes=256*1024;

bool cached_gemv(const float* x,const std::byte* w,const float* bias,float* y,int rows,int in,int out) {
    if(!exec.cache || exec.mapped || rows>3 || in%32 || 4ull*rows*(size_t(in)+out)>io_bytes) return false;
    if(exec.check) exec.check();
    auto check=[](cudaError_t status) {
        if(status!=cudaSuccess) throw std::runtime_error(std::string("BF16 CUDA: ")+cudaGetErrorString(status));
    };
    auto& c=exec.metrics;
    size_t bytes=2ull*in*out;
    auto found=exec.resident.find(w);
    if(found==exec.resident.end()) {
        if(bytes>exec.cache_bytes-io_bytes-exec.used) return false;
        check(cudaMemcpy(exec.cache+exec.used,w,bytes,cudaMemcpyHostToDevice));
        c.h2d+=bytes;
        found=exec.resident.emplace(w,Execution::Resident{exec.used,bytes}).first;
        exec.used+=bytes;
    }
    if(found->second.bytes!=bytes) return false;
    auto dx=reinterpret_cast<float*>(exec.cache+exec.cache_bytes-io_bytes);
    auto dy=dx+size_t(rows)*in;
    check(cudaMemcpy(dx,x,4ull*rows*in,cudaMemcpyHostToDevice));
    c.h2d+=4ull*rows*in;
    for(int r=0;r<rows;++r)
        gpu::gemv(30,exec.cache+found->second.offset,dx+size_t(r)*in,dy+size_t(r)*out,out,in);
    check(cudaGetLastError());
    check(cudaMemcpy(y,dy,4ull*rows*out,cudaMemcpyDeviceToHost));
    c.d2h+=4ull*rows*out;
    if(bias) for(int r=0;r<rows;++r)
        for(int j=0;j<out;++j) y[size_t(r)*out+j]+=bias[j];
    ++c.gpu_linear;
    return true;
}

struct CudaBuffer {
    float* p=nullptr;
    ~CudaBuffer(){ if(p && p!=exec.buffer) cudaFree(p); }
    cudaError_t allocate(size_t bytes) {
        if(exec.capacity>=bytes) {p=exec.buffer; return cudaSuccess;}
        if(exec.buffer) {
            cudaFree(exec.buffer);
            exec.buffer=nullptr;
            exec.capacity=0;
        }
        auto status=cudaMalloc(reinterpret_cast<void**>(&p),bytes);
        if(status==cudaSuccess) {
            ++exec.metrics.allocations;
            if(exec.check) {exec.buffer=p; exec.capacity=bytes;}
        }
        return status;
    }
};
const float* cached_matrix(const float* w,size_t bytes) {
    if(!exec.mapped) return nullptr;
    auto it=exec.resident.find(reinterpret_cast<const std::byte*>(w));
    if(it==exec.resident.end() || it->second.bytes!=bytes) return nullptr;
    auto& entry=it->second;
    if(entry.offset==SIZE_MAX) {
        if(bytes>exec.cache_bytes-exec.used) return nullptr;
        auto rc=cudaMemcpy(exec.cache+exec.used,w,bytes,cudaMemcpyHostToDevice);
        if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        exec.metrics.h2d+=bytes;
        entry.offset=exec.used;
        exec.used+=bytes;
    }
    return reinterpret_cast<const float*>(exec.cache+entry.offset);
}
// Split across output channels if all expanded weights cannot fit alongside the text session.
bool gpu_linear(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out) {
    const auto strict=exec.device==Device::Cuda;
    auto check=[&](cudaError_t status) {
        if(status!=cudaSuccess) throw std::runtime_error(std::string("encoder CUDA: ")+cudaGetErrorString(status));
    };
    size_t free=0,total=0;
    auto status=cudaMemGetInfo(&free,&total);
    if(status!=cudaSuccess) {
        if(strict) check(status);
        cudaGetLastError();
        return false;
    }
    const size_t xb=size_t(rows)*in;
    const float* cached=cached_matrix(w,4ull*in*out);
    free+=exec.capacity;
    size_t room=free>exec.reserve ? (free-exec.reserve)/4 : 0;
    size_t per=size_t(cached?0:in)+rows+1;
    size_t tile=room>xb ? std::min(size_t(out),(room-xb)/per) : 0;
    CudaBuffer buffer;
    for(;tile;tile/=2) {
        status=buffer.allocate(4*(xb+tile*per));
        if(status==cudaSuccess) break;
        if(status!=cudaErrorMemoryAllocation) check(status);
        cudaGetLastError();
    }
    if(!tile) {
        if(strict) throw BudgetExceeded("insufficient VRAM for encoder, minimum bytes including reserve "+
            std::to_string(4*(xb+per)+exec.reserve)+", available "+std::to_string(free));
        return false;
    }
    auto& c=exec.metrics;
    c.peak_workspace=std::max<uint64_t>(c.peak_workspace,exec.cache_bytes+4*(xb+tile*per));
    auto send=[&](float* dst,const float* src,size_t n){
        check(cudaMemcpy(dst,src,n*4,cudaMemcpyHostToDevice)); c.h2d+=4*n;
    };
    auto dx=buffer.p, dw=dx+xb, db=dw+tile*(cached?0:in), dy=db+tile;
    send(dx,x,xb);
    for(size_t offset=0;offset<size_t(out);offset+=tile) {
        size_t count=std::min(tile,size_t(out)-offset);
        if(!cached) send(dw,w+offset*in,count*in);
        if(bias) send(db,bias+offset,count);
        auto linear=exec.check?gpu::generation_linear:gpu::linear;
        linear(dx,cached?cached+offset*in:dw,bias?db:nullptr,dy,rows,in,int(count));
        check(cudaGetLastError());
        check(cudaMemcpy2D(y+offset,size_t(out)*4,dy,count*4,count*4,rows,cudaMemcpyDeviceToHost));
        c.d2h+=4*rows*count;
    }
    ++c.gpu_linear;
    return true;
}
bool gpu_attention(const float* q,const float* k,const float* v,float* y,
                   int nq,int nk,int heads,int dim,float scale) {
    auto check=[](cudaError_t status) {
        if(status!=cudaSuccess) throw std::runtime_error(std::string("attention CUDA: ")+cudaGetErrorString(status));
    };
    size_t free=0,total=0;
    if(cudaMemGetInfo(&free,&total)!=cudaSuccess) { cudaGetLastError(); free=0; }
    free+=exec.capacity;
    const size_t stride=size_t(heads)*dim, kv=size_t(nk)*stride;
    const size_t per=2*stride+size_t(heads)*nk;
    // Keep K/V resident and stream query tiles. Cap score storage at 64 MiB.
    size_t tile=std::min(size_t(nq),std::max<size_t>(1,(16ull<<20)/heads/nk));
    CudaBuffer buffer;
    for(;tile;tile/=2) {
        auto bytes=4*(kv*2+per*tile);
        if(bytes+exec.reserve>free) continue;
        auto rc=buffer.allocate(bytes);
        if(rc==cudaSuccess) break;
        if(rc!=cudaErrorMemoryAllocation) check(rc);
        cudaGetLastError();
    }
    if(!tile) {
        if(exec.device==Device::Cuda) throw BudgetExceeded("attention minimum bytes including reserve "+
            std::to_string(4*(kv*2+per)+exec.reserve)+", available "+std::to_string(free));
        return false;
    }
    auto& c=exec.metrics;
    c.peak_workspace=std::max<uint64_t>(c.peak_workspace,exec.cache_bytes+4*(kv*2+per*tile));
    auto dk=buffer.p,dv=dk+kv,dq=dv+kv,dy=dq+stride*tile,scratch=dy+stride*tile;
    check(cudaMemcpy(dk,k,kv*4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(dv,v,kv*4,cudaMemcpyHostToDevice));
    c.h2d+=kv*8;
    for(size_t i=0;i<size_t(nq);i+=tile) {
        exec.check();
        auto n=std::min(tile,size_t(nq)-i);
        check(cudaMemcpy(dq,q+i*stride,n*stride*4,cudaMemcpyHostToDevice));
        gpu::full_attention(dq,dk,dv,dy,scratch,int(n),nk,heads,dim,scale);
        check(cudaGetLastError());
        check(cudaMemcpy(y+i*stride,dy,n*stride*4,cudaMemcpyDeviceToHost));
        c.h2d+=n*stride*4;
        c.d2h+=n*stride*4;
    }
    ++c.gpu_attention;
    return true;
}
#endif
}
Workspace::Workspace(std::function<void()> check) {
    valid(check && !exec.check);
    exec.check=std::move(check);
}
Workspace::~Workspace() {
#ifdef DR_CUDA
    if(exec.buffer) cudaFree(exec.buffer);
    exec.buffer=nullptr;
    exec.capacity=0;
#endif
    exec.check={};
}
WeightCache::WeightCache(size_t weight_bytes) {
#ifdef DR_CUDA
    valid(!exec.cache);
    // Leave room for prefill and codec tiles beyond the configured reserve.
    // Smaller GPUs keep the existing tiled path.
    if((exec.device!=Device::Auto && exec.device!=Device::Cuda) || !weight_bytes ||
       weight_bytes%4 || weight_bytes>SIZE_MAX-io_bytes) return;
    size_t available=0,total=0;
    if(cudaMemGetInfo(&available,&total)!=cudaSuccess) {cudaGetLastError(); return;}
    const size_t bytes=weight_bytes+io_bytes;
    if(bytes>available || exec.reserve>available-bytes ||
       available-bytes-exec.reserve<(128ull<<20)) return;
    void* ptr=nullptr;
    auto status=cudaMalloc(&ptr,bytes);
    if(status==cudaErrorMemoryAllocation) {cudaGetLastError(); return;}
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    exec.cache=static_cast<std::byte*>(ptr);
    exec.cache_bytes=bytes;
    ++exec.metrics.allocations;
    exec.metrics.peak_workspace=std::max<uint64_t>(exec.metrics.peak_workspace,exec.capacity+bytes);
#else
    (void)weight_bytes;
#endif
}
WeightCache::WeightCache(const safetensors::ModelIndex& model) {
#ifdef DR_CUDA
    valid(!exec.cache);
    if(!device_attention()) return;
    size_t available=0,total=0;
    if(cudaMemGetInfo(&available,&total)!=cudaSuccess) {cudaGetLastError(); return;}
    // Retain headroom for attention, FFN tiles and the configured reserve.
    const size_t headroom=exec.reserve+(768ull<<20);
    if(available<=headroom) return;
    // Only original mapped matrices may be cached, never temporary copies.
    decltype(exec.resident) index;
    size_t desired=0;
    for(const auto& e:model.tensors()) {
        auto& t=e.view;
        if(t.shape.size()<2 || t.dtype!=DType::F32 || !t.contiguous()) continue;
        index.emplace(t.data(),Execution::Resident{SIZE_MAX,t.bytes()});
        desired+=t.bytes();
    }
    for(size_t bytes=std::min(desired,available-headroom);bytes>=1<<20;bytes/=2) {
        void* ptr=nullptr;
        auto rc=cudaMalloc(&ptr,bytes);
        if(rc==cudaErrorMemoryAllocation) {cudaGetLastError(); continue;}
        if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        exec.cache=static_cast<std::byte*>(ptr);
        exec.cache_bytes=bytes;
        exec.mapped=true;
        exec.resident.swap(index);
        ++exec.metrics.allocations;
        exec.metrics.peak_workspace=std::max<uint64_t>(exec.metrics.peak_workspace,exec.capacity+bytes);
        break;
    }
#else
    (void)model;
#endif
}
WeightCache::~WeightCache() {
#ifdef DR_CUDA
    if(exec.cache) cudaFree(exec.cache);
    exec.cache=nullptr;
    exec.mapped=false;
    exec.cache_bytes=exec.used=0;
    exec.resident.clear();
#endif
}
bool device_attention() {
#ifdef DR_CUDA
    return exec.check && (exec.device==Device::Cuda || exec.device==Device::Auto);
#else
    return false;
#endif
}
void configure(Device device,int threads,uint64_t reserve) {
    valid(threads>0 && threads<=64);
#ifndef DR_CUDA
    if(device==Device::Cuda) throw std::invalid_argument("CUDA requested in CPU build");
#endif
    if(exec.threads!=threads) exec.pool.reset();
    exec.threads=threads;
    exec.reserve=reserve;
    exec.device=device;
    exec.metrics={};
}
Counters counters(){ return exec.metrics; }
bool try_spatial(const Spatial& s,const float* x,const float* older,const float* previous,
                 const float* weights,const float* bias,float* y) {
    valid(x && weights && bias && y && s.width>0 && s.width<=1024 && s.height>0 && s.height<=1024 &&
          // SD up blocks concatenate two 1280-wide residual branches.
          s.channels>0 && s.channels<=2560 && size_t(s.width)*s.height*s.channels<=INT32_MAX &&
          s.output>0 && s.output<=2048 && (s.time==1 || s.time==3) &&
          (s.time==3 || (!older && !previous)) && (s.kernel==1 || s.kernel==3) &&
          (s.stride==1 || (s.stride==2 && !s.upsample)) && (s.pad==0 || s.pad==1));
#ifdef DR_CUDA
    if(!device_attention() || s.channels<32 || s.output<32) return false;
    exec.check();
    size_t free=0,total=0;
    if(cudaMemGetInfo(&free,&total)!=cudaSuccess) {cudaGetLastError(); return false;}
    const int cols=s.channels*s.time*s.kernel*s.kernel;
    const int pixels=s.out_width()*s.out_height();
    const size_t frame=size_t(s.width)*s.height*s.channels, matrix=size_t(s.output)*cols;
    const float* filter=cached_matrix(weights,4*matrix);
    const size_t fixed=frame*(1+int(older!=nullptr)+int(previous!=nullptr))+s.output+(filter?0:matrix);
    int tile=std::min(pixels,(8<<20)/cols);
    free+=exec.capacity;
    const size_t room=free>exec.reserve?(free-exec.reserve)/4:0;
    CudaBuffer buffer;
    auto check=[](cudaError_t status) {
        if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    for(;tile>0;tile/=2) {
        auto size=fixed+size_t(tile)*(cols+s.output);
        if(size>room) continue;
        auto rc=buffer.allocate(4*size);
        if(rc==cudaErrorMemoryAllocation) {cudaGetLastError(); continue;}
        check(rc);
        break;
    }
    if(!tile) return false;
    auto& stats=exec.metrics;
    stats.peak_workspace=std::max<uint64_t>(stats.peak_workspace,exec.cache_bytes+exec.capacity);
    auto next=buffer.p;
    auto send=[&](const float* ptr,size_t n)->float* {
        if(!ptr) return nullptr;
        auto dst=next;
        check(cudaMemcpy(dst,ptr,4*n,cudaMemcpyHostToDevice));
        stats.h2d+=4*n;
        next+=n;
        return dst;
    };
    if(!filter) filter=send(weights,matrix);
    auto db=send(bias,s.output),dx=send(x,frame),a=send(older,frame),b=send(previous,frame);
    auto out=next+size_t(tile)*cols;
    for(int start=0;start<pixels;start+=tile) {
        exec.check();
        const int count=std::min(tile,pixels-start);
        gpu::spatial_rows(next,dx,a,b,start,count,s.width,s.height,s.channels,s.out_width(),s.time,
                          s.kernel,s.stride,s.pad,s.upsample,s.channels_last);
        gpu::generation_linear(next,filter,db,out,count,cols,s.output);
        check(cudaGetLastError());
        auto bytes=4ull*count*s.output;
        check(cudaMemcpy(y+size_t(start)*s.output,out,bytes,cudaMemcpyDeviceToHost));
        stats.d2h+=bytes;
        ++stats.gpu_linear;
    }
    return true;
#else
    return false;
#endif
}
bool try_gelu_ffn(const float* x,const float* w1,const float* b1,const float* w2,const float* b2,
                  float* y,int rows,int width,int hidden) {
    valid(x && w1 && b1 && w2 && b2 && y && rows>0 && width>0 && hidden>0 &&
          rows<=65536 && width<=65536 && hidden<=65536 && int64_t(rows)*hidden<INT32_MAX-255);
#ifdef DR_CUDA
    if(!device_attention()) return false;
    exec.check();
    size_t free=0,total=0;
    if(cudaMemGetInfo(&free,&total)!=cudaSuccess) { cudaGetLastError(); return false; }
    const size_t matrix=size_t(width)*hidden,io=size_t(rows)*width,mid=size_t(rows)*hidden;
    auto first=cached_matrix(w1,4*matrix),second=cached_matrix(w2,4*matrix);
    // Reuse the input region for the final output after the first projection.
    size_t need=4*(io+mid+hidden+width+(size_t(!first)+size_t(!second))*matrix);
    free+=exec.capacity;
    if(free<=exec.reserve || need>free-exec.reserve) return false;
    CudaBuffer buffer;
    auto check=[](cudaError_t rc) {
        if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    };
    auto rc=buffer.allocate(need);
    if(rc==cudaErrorMemoryAllocation) { cudaGetLastError(); return false; }
    check(rc);
    auto& stats=exec.metrics;
    stats.peak_workspace=std::max<uint64_t>(stats.peak_workspace,exec.cache_bytes+exec.capacity);
    auto next=buffer.p;
    auto send=[&](const float* ptr,size_t n) {
        auto dst=next;
        check(cudaMemcpy(dst,ptr,4*n,cudaMemcpyHostToDevice));
        stats.h2d+=4*n;
        next+=n;
        return dst;
    };
    if(!first) first=send(w1,matrix);
    if(!second) second=send(w2,matrix);
    auto dx=send(x,io),db1=send(b1,hidden),db2=send(b2,width);
    gpu::generation_linear(dx,first,db1,next,rows,width,hidden);
    gpu::gelu_tanh(next,int(mid));
    gpu::generation_linear(next,second,db2,dx,rows,hidden,width);
    check(cudaGetLastError());
    check(cudaMemcpy(y,dx,io*4,cudaMemcpyDeviceToHost));
    stats.d2h+=io*4;
    stats.gpu_linear+=2;
    return true;
#else
    return false;
#endif
}
void linear(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out) {
    valid(x && w && y && rows>0 && in>0 && out>0 && out<=INT32_MAX-16);
#ifdef DR_CUDA
    if((exec.device==Device::Cuda || (exec.device==Device::Auto && rows>=32 && int64_t(rows)*out>=4096))
        && gpu_linear(x,w,bias,y,rows,in,out)) return;
#endif
    ++exec.metrics.cpu_linear;
    const bool fast=exec.vectorized && exec.device!=Device::Scalar;
    exec.workers().rows((out+15)/16,[&](int start,int end) {
        int a=start*16,b=std::min(end*16,out);
        if(fast) return linear_avx(x,w,bias,y,rows,in,out,a,b);
        for(int r=0;r<rows;++r) for(int j=a;j<b;++j) {
            float sum=bias?bias[j]:0;
            for(int i=0;i<in;++i) sum+=x[size_t(r)*in+i]*w[size_t(j)*in+i];
            y[size_t(r)*out+j]=sum;
        }
    });
}
void linear_bf16(const float* x,const std::byte* w,const float* bias,float* y,int rows,int in,int out) {
    valid(x && w && y && rows>0 && in>0 && out>0 && out<=INT32_MAX-16);
#ifdef DR_CUDA
    if(cached_gemv(x,w,bias,y,rows,in,out)) return;
#endif
    // Decode reads the mapped weights once, avoiding a full FP32 matrix copy per token.
    if(rows<=3 && exec.device!=Device::Cuda && exec.device!=Device::Scalar && exec.vectorized && in%8==0) {
        ++exec.metrics.cpu_linear;
        exec.workers().rows(out,[&](int a,int b) { linear_bf16_avx(x,w,bias,y,rows,in,out,a,b); });
        return;
    }
    std::vector<float> matrix(size_t(in)*out);
    for(size_t i=0;i<matrix.size();++i) {
        uint16_t bits;
        std::memcpy(&bits,w+2*i,2);
        matrix[i]=std::bit_cast<float>(uint32_t(bits)<<16);
    }
    linear(x,matrix.data(),bias,y,rows,in,out);
}
void layer_norm(const float* x,const float* weight,const float* bias,float* y,int rows,int width,float eps) {
    valid(x && weight && y && rows>0 && width>0 && eps>0);
    for(int r=0;r<rows;++r,x+=width,y+=width) {
        double sum=0,sq=0;
        for(int i=0;i<width;++i) sum+=x[i];
        float mean=float(sum/width);
        for(int i=0;i<width;++i) { float z=x[i]-mean; sq+=double(z)*z; }
        float inv=1.f/std::sqrt(float(sq/width)+eps);
        for(int i=0;i<width;++i) y[i]=(x[i]-mean)*inv*weight[i]+(bias?bias[i]:0);
    }
}
void softmax(float* x,int n) {
    valid(x && n>0);
    float peak=*std::max_element(x,x+n),sum=0;
    for(int i=0;i<n;++i) sum+=x[i]=std::exp(x[i]-peak);
    if(!(sum>0 && std::isfinite(sum))) throw std::runtime_error("invalid softmax scores");
    for(int i=0;i<n;++i) x[i]/=sum;
}
void attention(const float* q,const float* k,const float* v,float* y,int nq,int nk,int heads,int dim,float scale) {
    valid(q && k && v && y && nq>0 && nk>0 && heads>0 && dim>0 && dim<=INT32_MAX/heads &&
          nq<=INT32_MAX/heads && std::isfinite(scale));
    const int stride=heads*dim;
#ifdef DR_CUDA
    if(device_attention() && (exec.device==Device::Cuda || int64_t(nq)*nk*heads>=65536) &&
       gpu_attention(q,k,v,y,nq,nk,heads,dim,scale)) return;
#endif
    const bool fast=exec.vectorized && exec.device!=Device::Scalar && dim%8==0;
    exec.workers().rows(nq*heads,[&](int a,int b){
        if(fast) return attention_avx(q,k,v,y,nq,nk,heads,dim,scale,a,b);
        std::vector<float> p(nk);
        for(int s=a;s<b;++s) {
            auto src=q+size_t(s)*dim;
            auto dst=y+size_t(s)*dim;
            const int h=(s%heads)*dim;
            for(int j=0;j<nk;++j) {
                float sum=0;
                for(int d=0;d<dim;++d) sum+=src[d]*k[size_t(j)*stride+h+d];
                p[j]=sum*scale;
            }
            softmax(p.data(),nk);
            std::fill_n(dst,dim,0.f);
            for(int j=0;j<nk;++j)
                for(int d=0;d<dim;++d) dst[d]+=p[j]*v[size_t(j)*stride+h+d];
        }
    });
}
}
