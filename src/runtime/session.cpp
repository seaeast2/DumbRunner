#include "session.h"
#include "budget.h"
#include <unordered_map>
#include <algorithm>
#include "workers.h"
#ifdef _WIN32
#include <windows.h>
#include <DirectXPackedVector.h>
#else
#include <bit>
#include <fstream>
#endif
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#ifdef DR_CUDA
#include <cuda_runtime_api.h>
#include "backends/cuda/kernels.h"
#endif

namespace dr {
namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct HostMemory { size_t total{}, available{}; };
HostMemory host_memory() {
#ifdef _WIN32
    MEMORYSTATUSEX mem{sizeof(mem)};
    if (GlobalMemoryStatusEx(&mem)) return {mem.ullTotalPhys, mem.ullAvailPhys};
    return {};
#else
    std::ifstream input("/proc/meminfo");
    HostMemory mem;
    std::string key, unit;
    size_t value;
    while (input >> key >> value >> unit) {
        if (key == "MemTotal:") mem.total = value * 1024;
        if (key == "MemAvailable:") mem.available = value * 1024;
        if (mem.total && mem.available) break;
    }
    return mem;
#endif
}
constexpr size_t MiB=1ull<<20;
#ifdef DR_CUDA
void check(cudaError_t e) {
    if(e==cudaErrorMemoryAllocation) throw DeviceOOM(cudaGetErrorString(e));
    if(e!=cudaSuccess) throw std::runtime_error(std::string("CUDA: ")+cudaGetErrorString(e));
}
struct Event {
    cudaEvent_t handle{};
    void mark() {
        if (!handle) check(cudaEventCreate(&handle));
        check(cudaEventRecord(handle));
    }
    void wait() const { if(handle) check(cudaEventSynchronize(handle)); }
    float elapsed(const Event& start) const {
        float elapsed=0;
        check(cudaEventElapsedTime(&elapsed,start.handle,handle));
        return elapsed;
    }
    ~Event() { if(handle) cudaEventDestroy(handle); }
};
struct DeviceArena {
    std::byte* base=nullptr;
    size_t used=0, capacity=0;
    void init(size_t n) { check(cudaMalloc((void**)&base,n)); capacity=n; }
    float* allocate(size_t bytes,const void* source=nullptr) {
        used=(used+255)&~size_t(255);
        if(used>capacity || bytes>capacity-used) throw std::logic_error("device workspace estimate too small");
        auto out=base+used;
        used+=bytes;
        if(source) check(cudaMemcpy(out,source,bytes,cudaMemcpyHostToDevice));
        return reinterpret_cast<float*>(out);
    }
    ~DeviceArena() { if(base) cudaFree(base); }
};
struct Pinned {
    float* ptr=nullptr;
    void init(size_t size) { check(cudaMallocHost((void**)&ptr,size)); }
    ~Pinned() { if(ptr) cudaFreeHost(ptr); }
};
#endif
struct Scratch {
    float *h{}, *u{}, *q{}, *k{}, *v{}, *a{}, *b{}, *out{}, *scores{}, *logits{};
    size_t init(const Model& m,int ctx,float* p=nullptr,bool projections_only=false) {
        size_t offset=0;
        auto next=[&](size_t n){ auto x=p ? p+offset : nullptr; offset+=n; return x; };
        h=next(m.width);
        u=next(m.width);
        q=next(std::max({m.heads*m.dim*2,m.channels,m.hidden}));
        k=next(std::max({m.kv_heads*m.dim,m.sv*m.sd,m.hidden}));
        v=next(m.kv_heads*m.dim);
        a=next(m.sv);
        b=next(m.sv);
        out=next(std::max(m.sv*m.sd,m.heads*m.dim));
        if(projections_only) return offset;
        scores=next(size_t(m.heads)*ctx);
        logits=next(m.vocab);
        return offset;
    }
};
float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
float silu(float x) { return x*sigmoid(x); }
float dot(const float* a,const float* b,int n) {
    float sum=0;
    for(int i=0;i<n;i++) sum+=a[i]*b[i];
    return sum;
}
void rms(const float* x,const float* w,float* y,int n,float eps) {
    float s=1/std::sqrt(dot(x,x,n)/n+eps);
    for(int i=0;i<n;i++) y[i]=x[i]*s*w[i];
}
struct Coordinates { int t,h,w; };
void rotate(float* x,const Model& m,Coordinates pos) {
    for(int i=0;i<m.rotary/2;++i) {
        int coord=i%3==1 ? pos.h : i%3==2 ? pos.w : pos.t;
        float r=coord*m.frequencies[i], cs=std::cos(r)*m.rope_scale, sn=std::sin(r)*m.rope_scale;
        int a=m.neox ? i : 2*i, b=m.neox ? i+m.rotary/2 : a+1;
        float first=x[a];
        x[a]=first*cs-x[b]*sn;
        x[b]=first*sn+x[b]*cs;
    }
}
}

std::string device_info() {
#ifdef DR_CUDA
    int n=0;
    cudaError_t rc=cudaGetDeviceCount(&n);
    if(rc!=cudaSuccess || !n) return std::string("CUDA unavailable: ")+cudaGetErrorString(rc);
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    size_t free=0,total=0;
    check(cudaMemGetInfo(&free,&total));
    std::ostringstream s;
    s<<"CUDA "<<CUDART_VERSION<<" "<<prop.name<<" sm_"<<prop.major<<prop.minor
     <<" free="<<free/MiB<<" MiB total="<<total/MiB<<" MiB";
    return s.str();
#else
    return "CPU build (DR_CUDA=OFF)";
#endif
}

Plan plan(const Model& m,Settings s) {
    if (s.ctx<1 || s.ctx>m.context || s.threads<1 || s.threads>64 || s.chunk<1 || s.chunk>1024 ||
        s.gpu_layers < -1 || s.gpu_layers>int(m.layers.size()))
        throw std::invalid_argument("invalid context, threads, chunk or layer count");
    int count=int(m.layers.size());
    Plan p;
    p.split=count;
    p.cpu_weights=m.embed->bytes+4ull*m.width+(m.output==m.embed ? 0 : m.output->bytes);
    for(const Layer& l:m.layers){
        p.cpu_weights+=l.weight_bytes();
        p.cpu_cache+=m.cache(l,s.ctx,s.half);
    }
    if(!s.gpu_layers) return p;
#ifdef DR_CUDA
    size_t total=0;
    const auto init=cudaFree(nullptr);
    if(s.gpu_layers<0 && (init==cudaErrorNoDevice || init==cudaErrorInsufficientDriver ||
                         init==cudaErrorInitializationError)) {
        cudaGetLastError();
        return p;
    }
    check(init);
    check(cudaMemGetInfo(&p.available,&total));
    // Two staging buffers plus alignment gaps for all weight allocations.
    p.workspace=4*Scratch{}.init(m,s.ctx)+8ull*m.width*s.chunk+4*MiB;
    // Only the fully resident F32 activation path uses tiled prefill.
    // Do not evict a layer just to enable it.
    auto fits=[&](uint64_t n){ return n<=s.gpu_budget && n<=p.available && p.available-n>=s.reserve; };
    p.gpu_weights=m.output->bytes+4ull*m.width;
    p.cpu_weights-=4ull*m.width+(m.output==m.embed ? 0 : m.output->bytes);
    while(p.split && (s.gpu_layers<0 || count-p.split<s.gpu_layers)){
        const auto& l=m.layers[p.split-1];
        auto dc=m.cache(l,s.ctx,s.half), dw=l.weight_bytes();
        if(p.split==1 && m.embed!=m.output) dw+=m.embed->bytes;
        if(!fits(p.gpu_weights+p.gpu_cache+dw+dc+p.workspace) && s.gpu_layers==-1) break;
        p.gpu_weights+=dw;
        p.gpu_cache+=dc;
        p.cpu_weights-=dw;
        if(p.split==1 && m.embed==m.output) p.cpu_weights-=m.embed->bytes;
        p.cpu_cache-=dc;
        --p.split;
    }
    if(p.split==count) { s.gpu_layers=0; return plan(m,s); }
    if(!p.split && !s.i8 && s.chunk>1) {
        size_t extra=4*Scratch{}.init(m,s.ctx,nullptr,true)*gpu::prefill_tile;
        if(fits(p.gpu_weights+p.gpu_cache+p.workspace+extra)) {
            p.workspace+=extra;
            p.tiled_prefill=true;
        }
    }
    p.fits=fits(p.gpu_weights+p.gpu_cache+p.workspace);
    return p;
#else
    if(s.gpu_layers==-1) return p;
    throw std::runtime_error("CUDA requested in CPU build");
#endif
}
size_t available_host_memory() { return host_memory().available; }
std::string Plan::describe(const Model& m) const {
    std::ostringstream o;
    o<<std::fixed<<std::setprecision(2)<<"CPU layers="<<split<<" weights="<<double(cpu_weights)/MiB
     <<" MiB cache="<<double(cpu_cache)/MiB<<" MiB\nGPU layers="<<m.layers.size()-split
     <<" weights="<<double(gpu_weights)/MiB<<" MiB cache="<<double(gpu_cache)/MiB
     <<" MiB workspace="<<double(workspace)/MiB<<" MiB available="<<double(available)/MiB
     <<" MiB fits="<<(fits?"yes":"no");
    return o.str();
}

struct Session::Impl {
    const Model& m;
    Settings s;
    Plan p;
    Stats stats;
    Workers workers;
    int pos=0;
    int image_begin=0, image_rows=0, image_cols=0;
    Coordinates coordinates(int index) const {
        if(image_rows && index>=image_begin) {
            int delta=index-image_begin;
            if(delta<image_rows*image_cols)
                return {image_begin,image_begin+delta/image_cols,image_begin+delta%image_cols};
            index+=std::max(image_rows,image_cols)-image_rows*image_cols;
        }
        return {index,index,index};
    }
    Scratch host, dev;
    std::vector<float> memory;
    std::vector<cpu::ActI8x32> quant;
    struct Cache {
        std::vector<float> host;
        float *first{}, *second{};
    };
    std::vector<Cache> caches;
    std::unordered_map<Weight,std::vector<float>> vectors;
    bool gpu_enabled() const {return p.split<int(m.layers.size());}
#ifdef DR_CUDA
    DeviceArena arena;
    std::unordered_map<Weight,float*> device;
    float *freq{}, *staging[2]{}, *gpu_quant{};
    int* selected{};
    Scratch tile[gpu::prefill_tile];
    int stride=0;
    Pinned pinned[2];
    Event started[2],done[2];
#endif
    Impl(const Model& model,Settings cfg):m(model),s(cfg),p(plan(m,s)),workers(s.threads) {
        if(!p.fits) throw DeviceOOM("GPU budget exceeded, session limit "+std::to_string(s.gpu_budget)+
                ", required bytes including reserve "+
                std::to_string(p.gpu_weights+p.gpu_cache+p.workspace+s.reserve)+
                ", available "+std::to_string(p.available));
        auto start=Clock::now();
        const size_t work=Scratch{}.init(m,s.ctx);
        auto sys=host_memory();
        if(p.cpu_cache+4*work>sys.available || p.cpu_weights+p.cpu_cache+4*work>sys.total)
            throw BudgetExceeded("host RAM budget exceeded, minimum bytes for cache and workspace "+
                std::to_string(p.cpu_cache+4*work)+", available "+std::to_string(sys.available));
        memory.resize(work);
        host.init(m,s.ctx,memory.data());
        quant.resize((std::max({m.width,m.hidden,m.heads*m.dim,m.sv*m.sd})+31)/32);
        caches.resize(m.layers.size());
#ifdef DR_CUDA
        auto upload=[&](Weight w) {
            if(w && !device.contains(w)) device[w]=arena.allocate(w->bytes,w->data);
        };
        if(gpu_enabled()){
            arena.init(p.gpu_weights+p.gpu_cache+p.workspace);
            dev.init(m,s.ctx,arena.allocate(work*4));
            if(p.tiled_prefill) {
                stride=int(Scratch{}.init(m,s.ctx,nullptr,true));
                auto buf=arena.allocate(4ull*stride*gpu::prefill_tile);
                for(int j=0;j<gpu::prefill_tile;++j) {
                    tile[j].init(m,s.ctx,buf+j*stride,true);
                    tile[j].scores=dev.scores; // attention runs in token order
                }
            }
            selected=reinterpret_cast<int*>(arena.allocate(sizeof(int)));
            freq=arena.allocate(m.frequencies.size()*4,m.frequencies.data());
            if(s.i8) gpu_quant=arena.allocate(quant.size()*36);
            if(!p.split) upload(m.embed);
            else for(int i=0;i<2;++i) {
                size_t bytes=4ull*s.chunk*m.width;
                pinned[i].init(bytes);
                staging[i]=arena.allocate(bytes);
            }
            upload(m.output);
        }
#endif
        auto prepare_vector=[&](Weight w,bool on_gpu) {
            if(!w) return;
            std::vector<float> buf(w->cols()*w->rows());
            for(size_t r=0;r<w->rows();++r) w->dequantize(r,buf.data()+r*w->cols());
#ifdef DR_CUDA
            if(on_gpu) {device[w]=arena.allocate(buf.size()*4,buf.data());return;}
#else
            (void)on_gpu;
#endif
            vectors.emplace(w,std::move(buf));
        };
        prepare_vector(m.norm,gpu_enabled());
        for(int i=0;i<int(m.layers.size());i++){
            auto& l=m.layers[i];
            auto& c=caches[i];
            bool on_gpu=i>=p.split;
            for(auto w:l.vectors()) prepare_vector(w,on_gpu);
            size_t size=m.cache(l,s.ctx,s.half);
            if(!on_gpu) {
                c.host.resize((size+3)/4);
                c.first=c.host.data();
            }
#ifdef DR_CUDA
            else {
                for(auto w:l.matrices()) upload(w);
                c.first=arena.allocate(size);
            }
#endif
            auto offset=l.recurrent() ? 4ull*m.channels*(m.kernel-1) : size/2;
            c.second=reinterpret_cast<float*>(reinterpret_cast<std::byte*>(c.first)+offset);
        }
#ifdef DR_CUDA
        if(gpu_enabled()) {
            stats.resident=arena.capacity;
            size_t free=0,total=0;
            check(cudaMemGetInfo(&free,&total));
            stats.peak_gpu=total-free;
        }
#endif
        reset();
        stats.upload_ms=ms(start);
    }
    void reset() {
        pos=0;
        image_begin=image_rows=image_cols=0;
        for(int i=0;i<int(m.layers.size());++i) {
            if(!m.layers[i].recurrent()) continue; // KV is overwritten before each read.
            auto& c=caches[i];
            if(i<p.split) std::fill(c.host.begin(),c.host.end(),0.f);
#ifdef DR_CUDA
            else check(cudaMemset(c.first,0,m.cache(m.layers[i],s.ctx,s.half)));
#endif
        }
    }
    const float* vec(Weight w,bool gpu) const {
        if(!w) return nullptr;
#ifdef DR_CUDA
        if(gpu) return device.at(w);
#else
        (void)gpu;
#endif
        return vectors.at(w).data();
    }
    void mul(Weight w,const float* x,float* y,bool gpu) {
        int type=int(w->type), n=int(w->cols()), rows=int(w->rows());
#ifdef DR_CUDA
        if(gpu) {
            if(s.i8 && type!=0 && type!=1 && type!=30)
                gpu::gemv_i8(type,device.at(w),x,y,rows,n,gpu_quant);
            else gpu::gemv(type,device.at(w),x,y,rows,n);
            stats.gpu_calls++;
            return;
        }
#else
        (void)gpu;
#endif
        bool i8=s.i8 && n%32==0;
        auto mode=s.mode;
        if(!cpu::supports(mode,type,i8)){
            if(s.strict) throw std::runtime_error("no requested kernel for "+w->name);
            mode=cpu::has_avx2() ? cpu::Mode::Avx2 : cpu::Mode::Scalar;
            if(!cpu::supports(mode,type,i8)) mode=cpu::Mode::Scalar;
            stats.fallbacks++;
        }
        stats.cpu_calls++;
        if(mode==cpu::Mode::Generated) stats.generated_calls++;
        if(i8) cpu::quantize(x,n,quant.data());
        auto run=[&](int a,int b){
            cpu::gemv(type,w->row(a),x,y+a,b-a,n,mode,i8?quant.data():nullptr,s.tile);
        };
        if(size_t(rows)*n < 65536) run(0,rows);
        else workers.rows(rows,run);
    }
    void attention(const Layer& l,Cache& c,Scratch& t,int position,bool gpu) {
        int hd=m.dim, kv=m.kv_heads*hd;
        auto qn=vec(l.qnorm,gpu),kn=vec(l.knorm,gpu);
        const float scale=m.attention_scale(position);
        const auto rope=coordinates(position);
#ifdef DR_CUDA
        if(gpu) {
            gpu::attention(t.q,t.k,t.v,t.out,qn,kn,freq,c.first,c.second,t.scores,
                m.heads,m.kv_heads,hd,m.rotary,position,m.eps,scale,m.neox,m.gated,s.half,m.rope_scale,
                rope.t,rope.h,rope.w);
            return;
        }
#endif
        for(int h=0;h<m.kv_heads;h++){
            auto k=t.k+h*hd;
            if(kn) rms(k,kn,k,hd,m.eps);
            rotate(k,m,rope);
        }
        size_t offset=size_t(position)*kv;
        auto put=[&](float* dest,const float* x) {
            if(!s.half) std::copy_n(x,kv,dest+offset);
            else for(int i=0;i<kv;i++){
#ifdef _WIN32
                uint16_t half=DirectX::PackedVector::XMConvertFloatToHalf(x[i]);
#else
                auto half=std::bit_cast<uint16_t>(static_cast<_Float16>(x[i]));
#endif
                std::memcpy(reinterpret_cast<std::byte*>(dest)+(offset+i)*2,&half,2);
            }
        };
        put(c.first,t.k);
        put(c.second,t.v);
        auto load=[&](const float* src,size_t j) {
            if(!s.half) return src[j];
            uint16_t bits;
            std::memcpy(&bits,reinterpret_cast<const std::byte*>(src)+j*2,2);
            return fp16_to_float(bits);
        };
        workers.rows(m.heads,[&](int begin,int end){
            for(int h=begin;h<end;h++){
                float* query=t.q+h*hd*(m.gated ? 2:1);
                float* out=t.out+h*hd;
                if(qn) rms(query,qn,query,hd,m.eps);
                rotate(query,m,rope);
                float* scores=t.scores+size_t(h)*s.ctx;
                int kh=h/(m.heads/m.kv_heads);
                float mx=-INFINITY;
                for(int past=0;past<=position;past++){
                    size_t j=size_t(past)*kv+kh*hd;
                    float sum=0;
                    for(int a=0;a<hd;a++) sum+=query[a]*load(c.first,j+a);
                    scores[past]=sum*scale;
                    mx=std::max(mx,scores[past]);
                }
                float z=0;
                std::fill_n(out,hd,0.f);
                for(int past=0;past<=position;past++){
                    auto j=size_t(past)*kv+kh*hd;
                    float probability=std::exp(scores[past]-mx);
                    z+=probability;
                    for(int a=0;a<hd;a++) out[a]+=probability*load(c.second,j+a);
                }
                for(int a=0;a<hd;a++) out[a]=out[a]/z*(m.gated ? sigmoid(query[hd+a]) : 1.f);
            }
        });
    }
    void recurrent(const Layer& l,Cache& c,Scratch& t,bool gpu) {
        auto conv=vec(l.conv,gpu), dt=vec(l.dt,gpu), a=vec(l.a,gpu), norm=vec(l.ssm_norm,gpu);
#ifdef DR_CUDA
        if(gpu) {
            gpu::conv1d(t.q,conv,c.first,m.channels,m.kernel);
            gpu::gdn(t.q,t.k,t.a,t.b,dt,a,norm,c.second,t.out,m.sk,m.sv,m.sd,m.eps);
            return;
        }
#endif
        for(int i=0;i<m.channels;i++){
            auto w=conv+i*m.kernel;
            float sum=0;
            for(int j=0;j<m.kernel-1;j++) sum+=w[j]*c.first[j*m.channels+i];
            sum+=w[m.kernel-1]*t.q[i];
            for(int j=0;j<m.kernel-2;j++) c.first[j*m.channels+i]=c.first[(j+1)*m.channels+i];
            c.first[(m.kernel-2)*m.channels+i]=t.q[i];
            t.q[i]=silu(sum);
        }
        // GGUF packs replicated value heads by group; K and Q repeat cyclically.
        int d=m.sd;
        workers.rows(m.sv,[&](int first,int last){
            for(int h=first;h<last;++h) {
                float* q=t.q+(h%m.sk)*d;
                float* k=q+m.sk*d;
                float* v=t.q+(2*m.sk+h)*d;
                float* y=t.out+h*d;
                float iq=1/std::sqrt((dot(q,q,d)+m.eps)*d);
                float ik=1/std::sqrt(dot(k,k,d)+m.eps);
                float alpha=t.a[h]+dt[h];
                float decay=std::exp(a[h]*(std::max(alpha,0.f)+std::log1p(std::exp(-std::abs(alpha)))));
                float beta=sigmoid(t.b[h]);
                for(int j=0;j<d;++j){
                    auto state=c.second+(h*d+j)*d;
                    float delta=(v[j]-decay*dot(state,k,d)*ik)*beta;
                    for(int r=0;r<d;r++) state[r]=state[r]*decay+delta*k[r]*ik;
                    y[j]=dot(state,q,d)*iq;
                }
                rms(y,norm,y,d,m.eps);
                for(int j=0;j<d;++j) y[j]*=silu(t.k[h*d+j]);
            }
        });
    }

    // Tokens share weight reads, but the causal KV writes and recurrent
    // state transitions for a given layer must still run in position order.
    void layers(std::span<Scratch> batch,int first,int end,int position,bool gpu) {
        auto& t=batch.front();
        auto project=[&](Weight w,const float* x,float* y) {
#ifdef DR_CUDA
            if(batch.size()>1) {
                gpu::gemv_batch(int(w->type),device.at(w),x,y,int(w->rows()),int(w->cols()),
                                int(batch.size()),stride);
                stats.gpu_calls++;
                return;
            }
#endif
            mul(w,x,y,gpu);
        };
        auto normalize=[&](Weight w){
            for(auto& r:batch) {
#ifdef DR_CUDA
                if(gpu) {gpu::rmsnorm(r.h,vec(w,true),r.u,m.width,m.eps);continue;}
#endif
                rms(r.h,vec(w,false),r.u,m.width,m.eps);
            }
        };
        auto add=[&](float* dest,const float* src,int n){
#ifdef DR_CUDA
            if(gpu) {gpu::add(dest,src,n);return;}
#endif
            for(int j=0;j<n;j++) dest[j]+=src[j];
        };
        for(int i=first;i<end;i++){
            const auto& l=m.layers[i];
            normalize(l.norm);
            if(l.recurrent()) {
                project(l.qkv,t.u,t.q);
                project(l.z,t.u,t.k);
                project(l.alpha,t.u,t.a);
                project(l.beta,t.u,t.b);
                for(auto& r:batch) recurrent(l,caches[i],r,gpu);
            } else {
                project(l.q,t.u,t.q);
                project(l.k,t.u,t.k);
                project(l.v,t.u,t.v);
                int index=position;
                for(auto& r:batch) {
                    if(l.qbias) add(r.q,vec(l.qbias,gpu),int(l.q->rows()));
                    if(l.kbias) add(r.k,vec(l.kbias,gpu),int(l.k->rows()));
                    if(l.vbias) add(r.v,vec(l.vbias,gpu),int(l.v->rows()));
                    attention(l,caches[i],r,index++,gpu);
                }
            }
            project(l.out,t.out,t.u);
            for(auto& r:batch) add(r.h,r.u,m.width);
            normalize(l.post);
            project(l.gate,t.u,t.q);
            project(l.up,t.u,t.k);
            for(auto& r:batch) {
#ifdef DR_CUDA
                if(gpu) {gpu::silu_mul(r.q,r.k,m.hidden);continue;}
#endif
                for(int j=0;j<m.hidden;j++) r.q[j]=silu(r.q[j])*r.k[j];
            }
            project(l.down,t.q,t.u);
            for(auto& r:batch) add(r.h,r.u,m.width);
        }
    }
    int forward(std::span<const int> ids,std::vector<float>* logits,std::span<const float> image={},
                const std::function<void()>* interrupt=nullptr) {
        if(ids.empty() || ids.size()>size_t(s.ctx-pos)) throw std::invalid_argument("empty input or context exhausted");
        for(int id:ids) if(id<0 || id>=m.vocab) throw std::out_of_range("token id out of range");
        if(logits) logits->resize(m.vocab);
        [[maybe_unused]] bool gpu=gpu_enabled();
        int n=int(ids.size());
        auto feature=[&](int j)->const float* {
            int i=pos+j-image_begin;
            if(image.empty() || i<0 || i>=image_rows*image_cols) return nullptr;
            return image.data()+size_t(i)*m.width;
        };
        auto start=Clock::now();
#ifdef DR_CUDA
        double cpu_total=0,gpu_total=0;
        int chunk_count=0;
        // Each slot becomes reusable after its last GPU consumer. Events measure
        // both async transfer and the ordered GPU suffix for each chunk.
        auto collect=[&](int slot) {
            done[slot].wait();
            gpu_total+=done[slot].elapsed(started[slot]);
        };
#endif
        const int chunk=interrupt ? std::min(s.chunk,128) : s.chunk;
        for(int base=0;base<n;base+=chunk){
            if(interrupt) (*interrupt)();
            int count=std::min(n-base,chunk);
#ifdef DR_CUDA
            int slot=chunk_count%2;
            if(gpu && chunk_count>=2) collect(slot);
            auto cpu_begin=Clock::now();
#endif
            if(p.split) {
                for(int j=0;j<count;++j){
                    if(auto x=feature(base+j)) std::copy_n(x,m.width,host.h);
                    else m.embed->dequantize(ids[base+j],host.h);
                    layers({&host,1},0,p.split,pos+base+j,false);
#ifdef DR_CUDA
                    if(gpu) std::copy_n(host.h,m.width,pinned[slot].ptr+size_t(j)*m.width);
#endif
                }
            }
#ifdef DR_CUDA
            if(!gpu) continue;
            cpu_total+=ms(cpu_begin);
            started[slot].mark();
            if(p.split) {
                const size_t bytes=4ull*count*m.width;
                check(cudaMemcpyAsync(staging[slot],pinned[slot].ptr,bytes,cudaMemcpyHostToDevice));
                stats.h2d+=bytes;
            }
            float* tmp=dev.h;
            if(stride && count>1 && image.empty()) {
                for(int j=0;j<count;j+=gpu::prefill_tile) {
                    int size=std::min(gpu::prefill_tile,count-j);
                    for(int k=0;k<size;++k)
                        gpu::embedding(int(m.embed->type),device.at(m.embed),ids[base+j+k],tile[k].h,m.width);
                    layers({tile,size_t(size)},0,int(m.layers.size()),pos+base+j,true);
                    dev.h=tile[size-1].h;
                }
            } else for(int j=0;j<count;++j){
                if(!p.split) {
                    if(auto x=feature(base+j)) {
                        check(cudaMemcpyAsync(dev.h,x,4ull*m.width,cudaMemcpyHostToDevice));
                        stats.h2d+=4ull*m.width;
                    } else gpu::embedding(int(m.embed->type),device.at(m.embed),ids[base+j],dev.h,m.width);
                }
                else dev.h=staging[slot]+size_t(j)*m.width;
                layers({&dev,1},p.split,int(m.layers.size()),pos+base+j,true);
            }
            if(base+count==n) {
                gpu::rmsnorm(dev.h,vec(m.norm,true),dev.u,m.width,m.eps);
                mul(m.output,dev.u,dev.logits,true);
                gpu::argmax(dev.logits,m.vocab,selected);
            }
            dev.h=tmp;
            done[slot].mark();
            chunk_count++;
#endif
        }
        int result=0;
#ifdef DR_CUDA
        if(gpu) {
            for(int i=0;i<std::min(2,chunk_count);++i) collect(i);
            stats.cpu_ms+=cpu_total;
            stats.gpu_ms+=gpu_total;
            if(chunk_count>1 && p.split) stats.prefill_overlap_ms+=std::max(0.,cpu_total+gpu_total-ms(start));
            check(cudaMemcpy(&result,selected,4,cudaMemcpyDeviceToHost));
            stats.d2h+=4;
            if(logits) {
                check(cudaMemcpy(logits->data(),dev.logits,4ull*m.vocab,cudaMemcpyDeviceToHost));
                stats.d2h+=4ull*m.vocab;
            }
        } else
#endif
        {
            rms(host.h,vec(m.norm,false),host.u,m.width,m.eps);
            mul(m.output,host.u,host.logits,false);
            result=int(std::max_element(host.logits,host.logits+m.vocab)-host.logits);
            if(logits) std::copy_n(host.logits,m.vocab,logits->data());
            if(!std::isfinite(host.logits[result])) throw std::runtime_error("nonfinite logit");
            stats.cpu_ms+=ms(start);
        }
        if(result<0 || result>=m.vocab || (logits && !std::all_of(logits->begin(),logits->end(),[](float x){return std::isfinite(x);})))
            throw std::runtime_error("invalid model output");
        pos+=n;
        return result;
    }
};

Session::Session(const Model& m, Settings s) {
    bool auto_place=s.gpu_layers<0;
    for(;;) {
        try { self=std::make_unique<Impl>(m,s); break; }
        catch(const DeviceOOM&) {
            if(!auto_place || s.gpu_layers==0) throw;
            int used=int(m.layers.size())-plan(m,s).split;
            s.gpu_layers=std::max(0,used-1);
            std::cerr<<"GPU allocation failed, retry with "<<s.gpu_layers<<" layers\n";
        }
    }
}
Session::~Session()=default;
Session::Snapshot Session::snapshot(size_t limit) const {
    auto& r=*self;
    if(!r.pos || r.image_rows) return {};
    size_t count=0;
    for(const auto& l:r.m.layers) count+=r.m.cache(l,r.pos,r.s.half);
    if(count>limit || host_memory().available<count+256*MiB) return {};
    Snapshot out;
    out.position=r.pos;
    out.data.resize(count);
    size_t offset=0;
    for(size_t i=0;i<r.caches.size();++i) {
        const auto& layer=r.m.layers[i];
        const auto& c=r.caches[i];
        const size_t bytes=r.m.cache(layer,r.pos,r.s.half);
        auto save=[&](size_t at,const float* from,size_t n) {
#ifdef DR_CUDA
            if(i>=size_t(r.p.split)) {
                check(cudaMemcpy(out.data.data()+at,from,n,cudaMemcpyDeviceToHost));
                r.stats.d2h+=n;
                return;
            }
#endif
            std::memcpy(out.data.data()+at,from,n);
        };
        if(layer.recurrent()) save(offset,c.first,bytes);
        else {
            // K and V are separate full-context planes. Only save the live rows.
            save(offset,c.first,bytes/2);
            save(offset+bytes/2,c.second,bytes/2);
        }
        offset+=bytes;
    }
    return out;
}
bool Session::restore(const Snapshot& state) {
    auto& r=*self;
    if(state.position<=0 || state.position>=r.s.ctx) return false;
    size_t count=0;
    for(const auto& l:r.m.layers) count+=r.m.cache(l,state.position,r.s.half);
    if(count!=state.data.size()) return false;
    size_t offset=0;
    for(size_t i=0;i<r.caches.size();++i) {
        const auto& layer=r.m.layers[i];
        auto& c=r.caches[i];
        const size_t bytes=r.m.cache(layer,state.position,r.s.half);
        auto load=[&](float* to,size_t at,size_t n) {
#ifdef DR_CUDA
            if(i>=size_t(r.p.split)) {
                check(cudaMemcpy(to,state.data.data()+at,n,cudaMemcpyHostToDevice));
                r.stats.h2d+=n;
                return;
            }
#endif
            std::memcpy(to,state.data.data()+at,n);
        };
        if(layer.recurrent()) load(c.first,offset,bytes);
        else {
            load(c.first,offset,bytes/2);
            load(c.second,offset+bytes/2,bytes/2);
        }
        offset+=bytes;
    }
    r.pos=state.position;
    r.image_begin=r.image_rows=r.image_cols=0;
    return true;
}
void Session::reset(){self->reset();}
int Session::position() const { return self->pos; }
const Plan& Session::placement() const { return self->p; }
const Stats& Session::stats() const {return self->stats;}
int Session::forward(std::span<const int> ids,std::vector<float>* logits) { return self->forward(ids,logits); }
int Session::prefill(std::span<const int> ids,int offset,int rows,int cols,
                     std::span<const float> image,std::vector<float>* logits,
                     const std::function<void()>& interrupt) {
    const auto& m=self->m;
    if(self->pos || m.arch!="qwen35" || offset<0 || rows<=0 || cols<=0 ||
       ids.size()>size_t(self->s.ctx) || size_t(offset)+size_t(rows)*cols>ids.size() ||
       image.size()!=size_t(rows)*cols*m.width ||
       !std::all_of(image.begin(),image.end(),[](float f){return std::isfinite(f);}))
        throw std::invalid_argument("invalid Qwen3.5 visual prefill");
    self->image_begin=offset;
    self->image_rows=rows;
    self->image_cols=cols;
    try {
        return self->forward(ids,logits,image,interrupt ? &interrupt : nullptr);
    } catch(...) {
        // A rejected ID must not leave visual coordinates in the next text
        // request. Cancellation may also leave GPU reads of image or pinned
        // input buffers in flight and partially advanced recurrent states.
#ifdef DR_CUDA
        if(self->gpu_enabled()) check(cudaStreamSynchronize(nullptr));
#endif
        self->reset();
        throw;
    }
}

std::string Session::bench_ffn(int layer,int repeats) {
#ifndef DR_CUDA
    (void)layer; (void)repeats;
    throw std::runtime_error("bench ffn requires a CUDA build");
#else
    auto& r=*self;
    const auto& m=r.m;
    if(layer<0 || layer>=int(m.layers.size()) || repeats<1 || r.s.i8)
        throw std::invalid_argument("FFN benchmark requires a valid layer, repeats >= 1 and f32 activation");
    auto& l=m.layers[layer];
    auto& t=r.host;
    int block=int(l.down->type)>=10 && int(l.down->type)<=14 ? 256:32;
    if(m.hidden%block) throw std::runtime_error("unsupported FFN block alignment");
    std::vector<float> ref(m.width),part(m.width);
    for(int i=0;i<m.width;i++) t.u[i]=std::sin(i*0.337f)*0.5f;
    auto cpu_part=[&](Weight gate,Weight up,Weight down,int n,float* out){
        r.mul(gate,t.u,t.q,false);
        r.mul(up,t.u,t.k,false);
        for(int i=0;i<n;i++) t.q[i]=silu(t.q[i])*t.k[i];
        r.mul(down,t.q,out,false);
    };
    cpu_part(l.gate,l.up,l.down,m.hidden,ref.data());
    std::ostringstream json;
    json<<"{\"layer\":"<<layer<<",\"hidden\":"<<m.hidden<<",\"results\":[";
    int previous=-1;
    for(int eighths:{0,1,2,4,8}) {
        int n=(m.hidden*eighths/8)/block*block;
        if(n==previous) continue;
        if(previous>=0) json<<',';
        previous=n;
        int rest=m.hidden-n;
        auto gate=*l.gate, up=*l.up, down=*l.down;
        gate.ne[1]=up.ne[1]=n;
        down.ne[0]=n;
        size_t left=n ? row_bytes(down.type,n) : 0;
        size_t right=down.row_size-left;
        std::vector<std::byte> a(left*m.width), b(right*m.width);
        for(int i=0;i<m.width;i++){
            if(n) std::memcpy(a.data()+left*i,l.down->row(i),left);
            if(rest) std::memcpy(b.data()+right*i,l.down->row(i)+left,right);
        }
        down.data=a.data();
        down.row_size=left;
        down.bytes=a.size();
        DeviceArena data;
        float *wg=nullptr,*wu=nullptr,*wd=nullptr,*x=nullptr,*y=nullptr,*g=nullptr,*u=nullptr;
        if(rest){
            data.init((gate.row_size+up.row_size)*rest+b.size()+8ull*(m.width+rest)+4096);
            wg=data.allocate(gate.row_size*rest,l.gate->row(n));
            wu=data.allocate(up.row_size*rest,l.up->row(n));
            wd=data.allocate(b.size(),b.data());
            x=data.allocate(4ull*m.width); y=data.allocate(4ull*m.width);
            g=data.allocate(4ull*rest); u=data.allocate(4ull*rest);
        }
        std::vector<double> times;
        double err=0;
        for(int rep=-1;rep<repeats;++rep){
            auto start=Clock::now();
            if(rest) {
                check(cudaMemcpy(x,t.u,4ull*m.width,cudaMemcpyHostToDevice));
                gpu::gemv(int(gate.type),wg,x,g,rest,m.width);
                gpu::gemv(int(up.type),wu,x,u,rest,m.width);
                gpu::silu_mul(g,u,rest);
                gpu::gemv(int(down.type),wd,g,y,m.width,rest);
            }
            if(n) cpu_part(&gate,&up,&down,n,t.h);
            else std::fill_n(t.h,m.width,0.f);
            if(rest) {
                check(cudaMemcpy(part.data(),y,4ull*m.width,cudaMemcpyDeviceToHost));
                for(int i=0;i<m.width;i++) t.h[i]+=part[i];
            }
            if(rep>=0) times.push_back(ms(start));
            for(int i=0;i<m.width;i++) {
                double delta=std::abs(double(t.h[i])-ref[i]);
                if(!std::isfinite(delta) || delta>1e-3+1e-3*std::abs(ref[i]))
                    throw std::runtime_error("FFN split validation failed at output "+std::to_string(i));
                err=std::max(err,delta);
            }
        }
        std::sort(times.begin(),times.end());
        json<<"{\"cpu_channels\":"<<n<<",\"gpu_channels\":"<<rest
            <<",\"median_ms\":"<<times[times.size()/2]<<",\"max_abs_error\":"<<err<<"}";
    }
    json<<"]}";
    return json.str();
#endif
}


}
