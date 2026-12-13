#include "sky_cuda.h"
#include "ops.h"
#include "runtime/budget.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#ifdef DR_CUDA
#include "backends/cuda/kernels.h"
#include "backends/cuda/sky.h"
#include <cuda_runtime_api.h>
#ifdef DR_CUBLAS_DLL
#include <windows.h>
#include <cublas_v2.h>
#endif
#endif

namespace dr::tensor {
namespace {
using Json=nlohmann::json;
using Data=SkyBlock::Data;
constexpr int d=1536, hidden=8960, heads=12, dim=128;
constexpr size_t MiB=1ull<<20;
void require(bool ok,const char* text) {
    if(!ok) throw std::invalid_argument(text);
}
#ifdef DR_CUDA
std::string env(const char* key,const char* fallback) {
    char* v=nullptr;
    size_t n=0;
    if(_dupenv_s(&v,&n,key)) throw std::runtime_error(key);
    std::unique_ptr<char,decltype(&std::free)> holder(v,std::free);
    return n>1?v:fallback;
}
int setting(const char* key,int fallback,int hi) {
    auto s=env(key,"");
    if(s.empty()) return fallback;
    int result=0;
    auto parsed=std::from_chars(s.data(),s.data()+s.size(),result);
    require(parsed.ec==std::errc{} && parsed.ptr==s.data()+s.size() && result>=0 && result<=hi,key);
    return result;
}
void checked(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(std::string("SkyReels CUDA: ")+cudaGetErrorString(rc));
}
void copy(void* dst,const void* src,size_t bytes,Payload tag,bool upload=true) {
    GpuTimer timer(upload?"sky_h2d":"sky_d2h",true);
    checked(cudaMemcpy(dst,src,bytes,upload?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost));
    record_copy(tag,upload,bytes);
}
size_t available() {
    size_t free=0,total=0;
    checked(cudaMemGetInfo(&free,&total));
    return free;
}
// Non-moving allocation. Views only live as long as the owning object.
// Synchronous copies and default-stream kernel order protect the staging slots.
struct Buffer {
    float* data=nullptr;
    size_t size=0;
    bool cache=false;
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { reset(); }
    void reset() {
        if(data) {
            cudaFree(data);
            record_free(size,cache);
            data=nullptr;
            size=0;
        }
    }
    bool reserve(size_t bytes,bool counted=false) {
        require(!data && bytes,"invalid GPU reservation");
        auto rc=cudaMalloc(reinterpret_cast<void**>(&data),bytes);
        if(rc==cudaErrorMemoryAllocation) { cudaGetLastError(); data=nullptr; return false; }
        checked(rc);
        size=bytes;
        cache=counted;
        record_allocation(bytes,counted);
        return true;
    }
};

// Two fixed host windows let the CPU fill the next mapped-file chunk while
// the previous H2D runs. Each window is guarded by its own completion event.
struct Upload {
    static constexpr size_t chunk=4*MiB;
    std::byte* host=nullptr;
    cudaEvent_t ready[2]{};
    size_t sequence=0;
    ~Upload() {
        if(host) {
            cudaStreamSynchronize(nullptr);
            for(auto e:ready) if(e) cudaEventDestroy(e);
            cudaFreeHost(host);
        }
    }
    void enable() {
        checked(cudaHostAlloc(reinterpret_cast<void**>(&host),chunk*2,cudaHostAllocDefault));
        for(auto& e:ready) checked(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    }
    void send(float* dest,Data src) {
        const size_t size=src.size_bytes();
        if(!host || size<chunk) {copy(dest,src.data(),size,Payload::Weight);return;}
        for(size_t offset=0;offset<size;offset+=chunk) {
            const size_t i=sequence%2;
            size_t bytes=std::min(chunk,size-offset);
            auto* window=host+i*chunk;
            if(sequence>=2) checked(cudaEventSynchronize(ready[i]));
            std::memcpy(window,src.data()+offset/4,bytes);
            GpuTimer timer("sky_pinned_h2d",true);
            checked(cudaMemcpyAsync(dest+offset/4,window,bytes,cudaMemcpyHostToDevice));
            checked(cudaEventRecord(ready[i]));
            ++sequence;
            record_copy(Payload::Weight,true,bytes);
        }
    }
};

// No runtime dependency on cuBLAS for CPU builds, native kernels, or distribution.
// The optional Windows library is loaded only from the selected SDK directory.
class Products {
#ifdef DR_CUBLAS_DLL
    struct Library {
        HMODULE dll=nullptr;
        ~Library(){ if(dll) FreeLibrary(dll); }
        template<class T> T symbol(const char* name) {
            auto address=GetProcAddress(dll,name);
            if(!address) throw std::runtime_error(std::string("cuBLAS missing ")+name);
            static_assert(sizeof(address)==sizeof(T));
            T f;
            std::memcpy(&f,&address,sizeof(f));
            return f;
        }
    } lib;
    cublasHandle_t handle=nullptr;
    decltype(&cublasDestroy) destroy=nullptr;
    decltype(&cublasSgemm) gemm=nullptr;
    decltype(&cublasSgemmStridedBatched) batched=nullptr;
    static void check(cublasStatus_t status) {
        if(status!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLAS failed, status "+std::to_string(int(status)));
    }
#endif
public:
    const std::string backend=env("DR_SKY_GEMM","native");
    const bool fuse=backend=="cublas" && setting("DR_SKY_FUSE",1,1)!=0;
    Products() {
        if(backend=="native") return;
        require(backend=="cublas","DR_SKY_GEMM must be native or cublas");
#ifdef DR_CUBLAS_DLL
        // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR resolves dependencies relative
        // to the last backslash. CMake passes a path with forward slashes.
        std::wstring filename=DR_CUBLAS_DLL;
        std::replace(filename.begin(),filename.end(),L'/',L'\\');
        lib.dll=LoadLibraryExW(filename.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!lib.dll) throw std::runtime_error("Unable to load local cuBLAS, Windows code "+std::to_string(GetLastError()));
        auto create=lib.symbol<decltype(&cublasCreate)>("cublasCreate_v2");
        destroy=lib.symbol<decltype(destroy)>("cublasDestroy_v2");
        gemm=lib.symbol<decltype(gemm)>("cublasSgemm_v2");
        batched=lib.symbol<decltype(batched)>("cublasSgemmStridedBatched");
        check(create(&handle));
#else
        throw std::runtime_error("Run scripts/setup-cublas.ps1 and reconfigure the CUDA build");
#endif
    }
    ~Products() {
#ifdef DR_CUBLAS_DLL
        if(handle) destroy(handle);
#endif
    }
    void linear(const float* x,const float* weight,const float* bias,float* y,int rows,int in,int out,bool gelu) {
        GpuTimer timer(gelu?"sky_gemm_gelu":"sky_gemm");
#ifdef DR_CUBLAS_DLL
        if(handle) {
            float one=1,zero=0;
            // Row-major X W^T, viewed as column-major W X^T.
            check(gemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,out,rows,in,&one,weight,in,x,in,&zero,y,out));
            gpu::sky::bias_gelu(y,bias,rows*out,out,gelu && fuse);
            if(gelu && !fuse) gpu::gelu_tanh(y,rows*out);
        } else
#endif
        {
            gpu::generation_linear(x,weight,bias,y,rows,in,out);
            if(gelu) gpu::gelu_tanh(y,rows*out);
        }
        checked(cudaGetLastError());
        record_linear();
    }
    void scores(const float* q,const float* k,float* out,int nq,int nk) {
        GpuTimer timer("sky_qk");
#ifdef DR_CUBLAS_DLL
        if(handle) {
            float one=1,zero=0;
            check(batched(handle,CUBLAS_OP_T,CUBLAS_OP_N,nk,nq,dim,
                &one,k,d,dim,q,d,dim,&zero,out,nk*heads,nk,heads));
        } else
#endif
        gpu::attention_scores(q,k,out,nq,nk,heads,dim);
        checked(cudaGetLastError());
    }
    void values(const float* prob,const float* v,float* out,int nq,int nk) {
        GpuTimer timer("sky_pv");
#ifdef DR_CUBLAS_DLL
        if(handle) {
            float one=1,zero=0;
            check(batched(handle,CUBLAS_OP_N,CUBLAS_OP_N,dim,nq,nk,
                &one,v,d,dim,prob,nk*heads,nk,&zero,out,d,dim,heads));
        } else
#endif
        gpu::attention_values(prob,v,out,nq,nk,heads,dim);
        checked(cudaGetLastError());
    }
};

struct Layout {
    size_t end=0;
    // All offsets and lengths are in FP32 elements, aligned to 256 bytes.
    size_t take(size_t n) {
        auto old=end;
        end+=(n+63)&~size_t(63);
        return old;
    }
};
struct BlockCache {
    // Each uncompressed entry is contiguous, with a separately budgeted FFN
    // reservation. No allocation occurs in the hot loop once slots are filled.
    struct Slot { const float* identity=nullptr; float* ptr=nullptr; };
    std::array<Slot,12> weights{};
    std::array<bool,3> ready{};
    float* constants=nullptr;
    float* contexts=nullptr;
};

std::vector<float> make_rotary(int width,int height,int frames) {
    const int rows=width*height*frames;
    std::vector<float> data(size_t(rows)*dim);
    int off=0;
    for(auto [size,count,stride]:std::array<std::array<int,3>,3>{{
        {44,frames,width*height},{42,height,width},{42,width,1}}}) {
        for(int i=0;i<count;i++) for(int j=0;j<size;j+=2) {
            const double a=i*std::pow(10000.,-double(j)/size);
            auto c=float(std::cos(a)),s=float(std::sin(a));
            for(int first=i*stride;first<rows;first+=count*stride)
                for(int r=first;r<first+stride;r++) {
                    float* v=data.data()+r*dim+off;
                    v[j]=c;
                    v[j+1]=s;
                }
        }
        off+=size;
    }
    return data;
}
#endif
} // namespace

struct SkyRunner::Impl {
    std::string path;
    int bits=32;
    bool active=false;
    size_t hostCache=0;
    int sections=0;
    std::function<void()> poll;
    std::string reason;
#ifdef DR_CUDA
    std::unique_ptr<Products> products;
    Buffer arena,weights;
    Upload uploader;
    bool fusedQkv=false,fusedResidual=false;
    std::array<BlockCache,30> blocks{};
    size_t used=0,contextUsed=0;
    uint64_t savedKv=0,missedKv=0,packedBytes=0;
    int tokens=0,kvBlocks=0,ffRows=0,keyTile=0,queryTile=0;
    bool priority=false,resident=false;
    bool pending=false,prevBlank=false;
    int priorLayer=-1;
    float *x=nullptr,*tmp=nullptr,*q=nullptr,*k=nullptr,*v=nullptr,*mid=nullptr;
    float *stage[2]{},*m=nullptr,*rotary=nullptr,*scores=nullptr,*partial=nullptr,*state=nullptr;
    float *cond[3]{},*kTmp=nullptr,*vTmp=nullptr,*kvArea=nullptr;
    std::array<bool,3> condReady{};
    float* constants=nullptr;
    int* invalid=nullptr;
    static constexpr size_t ffnElements=size_t(d)*hidden;
    static constexpr size_t contextElements=(512*2+257)*2*d;
    // Q,K,V and output, RMS Q/K, norm2, cross projections, three cross RMS,
    // two FFN biases. Keep immutable vectors separate from streamed matrices.
    static constexpr size_t constWords=18*d+hidden;
    size_t ffnSize() const { return ffnElements*(bits/8); }
    size_t storage(int slot) const {
        if(slot<10) return 4ull*d*d;
        return ffnSize()+(bits==8?size_t(slot==10?hidden:d)*4:0);
    }
    size_t priorityBytes=0;
    size_t plan(int tile,int kv,size_t scoreBudget,bool bind) {
        Layout slots;
        auto alloc=[&](float*& ptr,size_t n) {
            auto offset=slots.take(n);
            if(bind) ptr=arena.data+offset;
        };
        size_t n=size_t(tokens)*d;
        alloc(x,n); alloc(tmp,n); alloc(q,n); alloc(k,n); alloc(v,n);
        alloc(m,6*d); alloc(rotary,size_t(tokens)*dim);
        alloc(constants,30*constWords);
        alloc(mid,size_t(tile)*hidden);
        alloc(stage[0],ffnElements); alloc(stage[1],ffnElements);
        alloc(kTmp,512*d); alloc(vTmp,512*d);
        for(int i=0;i<3;++i) alloc(cond[i],size_t(i==2?257:512)*d);
        alloc(kvArea,size_t(kv)*contextElements);
        int maxKeys=std::max(512,std::min(keyTile,tokens));
        queryTile=std::min(tokens,std::max(1,int(scoreBudget/4/heads/maxKeys)));
        alloc(scores,size_t(queryTile)*heads*maxKeys);
        alloc(partial,size_t(queryTile)*d);
        alloc(state,size_t(queryTile)*heads*4);
        float* flag=nullptr;
        alloc(flag,1);
        if(bind) invalid=reinterpret_cast<int*>(flag);
        return 4*slots.end;
    }
    void initialize(int width,int height,int frames,int requestedKv) {
        release_scratch();
        int count=0;
        const auto status=cudaGetDeviceCount(&count);
        if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver ||
           status==cudaErrorInitializationError || (status==cudaSuccess && !count)) {
            cudaGetLastError();
            reason="no usable CUDA device";
            if(configured_device()==Device::Cuda || bits!=32) throw std::runtime_error(reason);
            record_fallback("sky_no_cuda");
            return;
        }
        checked(status);
        products=std::make_unique<Products>();
        tokens=(width/2)*(height/2)*frames;
        auto policy=env("DR_SKY_CACHE_POLICY","ffn");
        require(policy=="ffn" || policy=="first","unknown weight cache policy");
        priority=policy=="ffn";
        fusedQkv=setting("DR_SKY_QKV",0,1)!=0;
        fusedResidual=setting("DR_SKY_RESIDUAL_NORM",0,1)!=0 && sections>=2;
        if(setting("DR_SKY_PINNED",0,1)) uploader.enable();
        keyTile=setting("DR_SKY_KEY_TILE",tokens>16384?4096:0,65536);
        if(!keyTile) keyTile=tokens;
        keyTile=std::max(1,std::min(keyTile,tokens));
        // Keep separate space for patch and timestep projections using ops.cpp.
        const uint64_t reserve=reserve_bytes();
        const size_t extra=112*MiB;
        const size_t free=available();
        auto room=free>reserve && free-reserve>extra?free-reserve-extra:0;
        size_t minimum=0,scoreBudget=64*MiB;
        for(kvBlocks=requestedKv;;) {
            ffRows=std::min(1024,tokens);
            auto need=plan(ffRows,kvBlocks,scoreBudget,false);
            if(need<=room && arena.reserve(need)) {
                plan(ffRows,kvBlocks,scoreBudget,true);
                break;
            }
            if(kvBlocks) {kvBlocks/=2;continue;}
            if(scoreBudget>4*MiB) {scoreBudget/=2;continue;}
            while(ffRows>64) {
                ffRows=std::max(64,ffRows/2);
                minimum=plan(ffRows,0,scoreBudget,false);
                if(minimum<=room && arena.reserve(minimum)) {
                    plan(ffRows,0,scoreBudget,true);
                    break;
                }
            }
            if(arena.data) break;
            minimum=plan(ffRows,0,scoreBudget,false);
            reason="required "+std::to_string(minimum+extra)+" bytes plus reserve "+
                std::to_string(reserve)+", available "+std::to_string(free);
            if(bits!=32) throw BudgetExceeded(reason);
            // The legacy path can still run tiled device projections and
            // streaming attention. Its strict CUDA policy remains in force.
            if(configured_device()==Device::Cuda) {
                constexpr size_t floor=4*(1024*hidden+1024+hidden+1);
                if(free<=reserve || free-reserve<floor)
                    throw BudgetExceeded("tiled CUDA FFN requires "+std::to_string(floor)+
                        " bytes plus reserve "+std::to_string(reserve)+", available "+std::to_string(free));
                record_fallback("sky_tiled_cuda");
            } else record_fallback("sky_memory");
            products.reset();
            return;
        }
        const auto cap=size_t(setting("DR_SKY_CACHE_MIB",8192,65536))*MiB;
        const auto ffnTotal=30*(storage(10)+storage(11));
        // The staged paths leave cross-attention and/or FFN in tensor::ops.
        // Share the budget with its WeightCache instead of evicting the very
        // matrices needed to compare those paths to the legacy baseline.
        // With precomputed K/V the two text and two vision matrices of
        // each retained layer have no further use after the first step.
        const size_t projections=sections==1?120:300-4*kvBlocks;
        const auto target=(sections==3?ffnTotal:0)+projections*storage(0);
        size_t budget=std::min({cap,size_t(room-arena.size),target});
        for(;budget>=MiB;budget=budget*7/8)
            if(weights.reserve(budget,true)) break;
        priorityBytes=priority && sections==3?std::min(weights.size,ffnTotal):0;
        if(sections<3) hostCache=cap-weights.size;
        auto table=make_rotary(width/2,height/2,frames);
        copy(rotary,table.data(),table.size()*4,Payload::Activation);
        active=true;
        resident=path=="resident";
    }
    void validate(const SkyBlock& b) const {
        auto matrix=[](const SkyBlock::Linear& p,int in,int out) {
            require(p.weight.size()==size_t(in)*out && p.bias.size()==size_t(out),"invalid SkyReels projection");
        };
        for(auto p:{&b.q,&b.k,&b.v,&b.out,&b.cq,&b.ck,&b.cv,&b.ik,&b.iv,&b.co}) matrix(*p,d,d);
        for(auto p:{b.norm_q,b.norm_k,b.norm2_weight,b.norm2_bias,b.norm_cq,b.norm_ck,b.norm_ik})
            require(p.size()==d,"invalid SkyReels scale");
        matrix(b.ff1,d,hidden);
        matrix(b.ff2,hidden,d);
    }
    const float* vectorTable(const SkyBlock& b,int layer) {
        auto& entry=blocks[layer];
        if(entry.constants) return entry.constants;
        auto* table=constants+size_t(layer)*constWords;
        std::vector<float> flat;
        flat.reserve(constWords);
        for(auto p:{b.q.bias,b.k.bias,b.v.bias,b.out.bias,b.norm_q,b.norm_k,b.norm2_weight,b.norm2_bias,
                    b.cq.bias,b.ck.bias,b.cv.bias,b.ik.bias,b.iv.bias,b.co.bias,b.norm_cq,b.norm_ck,b.norm_ik,
                    b.ff2.bias,b.ff1.bias}) flat.insert(flat.end(),p.begin(),p.end());
        require(flat.size()==constWords,"invalid constant table");
        copy(table,flat.data(),flat.size()*4,Payload::Bias);
        entry.constants=table;
        return table;
    }
    // Cache identity is scoped to one pinned, immutable checkpoint mapping.
    // 'ffn' protects both FFN matrices of each block before other projections.
    const float* matrix(const SkyBlock::Linear& p,int layer,int index) {
        auto& entry=blocks[layer].weights[index];
        bool wide=index>=10;
        const auto bytes=storage(index);
        int slot=index==11?1:0;
        int out=int(p.bias.size());
        int in=int(p.weight.size()/out);
        bool compressed=wide && bits!=32;
        if(layer<kvBlocks && index>=5 && index<=8) {
            record_cache(p.weight.size_bytes(),false,"materialized_kv");
            uploader.send(stage[0],p.weight);
            return stage[0];
        }
        if(entry.identity && entry.identity!=p.weight.data())
            throw std::invalid_argument("matrix changed within a SkyReels request");
        if(!entry.ptr) {
            size_t pos=used;
            if(priority && wide)
                pos=size_t(layer)*(storage(10)+storage(11))+(slot?storage(10):0);
            else if(priority) pos=priorityBytes+otherBytes;
            if(pos>weights.size || weights.size-pos<bytes) {
                if(compressed) throw BudgetExceeded("insufficient VRAM for compressed FFN cache");
                record_cache(p.weight.size_bytes(),false,"capacity");
                uploader.send(stage[slot],p.weight);
                return stage[slot];
            }
            auto dst=weights.data+pos/4;
            record_cache(p.weight.size_bytes(),false,"cold");
            if(!compressed) uploader.send(dst,p.weight);
            else {
                uploader.send(stage[slot],p.weight);
                checked(cudaMemset(invalid,0,sizeof(int)));
                {
                    GpuTimer timer("sky_pack");
                    gpu::sky::pack(stage[slot],dst,bits==8?dst+ffnSize()/4:nullptr,out,in,bits,invalid);
                    checked(cudaGetLastError());
                }
                int flag=0;
                copy(&flag,invalid,4,Payload::Result,false);
                if(flag) throw std::runtime_error("nonfinite or out-of-range FFN weights");
                packedBytes+=bytes;
            }
            entry={p.weight.data(),dst};
            if(!wide) otherBytes+=bytes;
            used+=bytes;
            record_cache_use(bytes);
        } else record_cache(p.weight.size_bytes(),true);
        if(!compressed) return entry.ptr;
        GpuTimer timer("sky_unpack");
        gpu::sky::unpack(entry.ptr,stage[slot],bits==8?entry.ptr+ffnSize()/4:nullptr,out,in,bits);
        checked(cudaGetLastError());
        return stage[slot];
    }
    size_t otherBytes=0;
    void combinedQkv(const SkyBlock& b,int layer,const float* table) {
        // The three projections use the same modulated input. Reserve them
        // together so a cache boundary can never split the packed matrix.
        auto& fields=blocks[layer].weights;
        auto* packed=fields[0].ptr;
        constexpr size_t each=4ull*d*d;
        if(!packed) {
            size_t pos=priority?priorityBytes+otherBytes:used;
            bool keep=pos<=weights.size && 3*each<=weights.size-pos;
            packed=keep?weights.data+pos/4:stage[0];
            uploader.send(packed,b.q.weight);
            uploader.send(packed+d*d,b.k.weight);
            uploader.send(packed+2*d*d,b.v.weight);
            record_cache(3*each,false,keep?"cold":"capacity");
            if(keep) {
                used+=3*each;
                otherBytes+=3*each;
                record_cache_use(3*each);
                fields[0]={b.q.weight.data(),packed};
                fields[1]={b.k.weight.data(),packed+d*d};
                fields[2]={b.v.weight.data(),packed+2*d*d};
            }
        } else {
            require(fields[0].identity==b.q.weight.data() && fields[1].identity==b.k.weight.data() &&
                    fields[2].identity==b.v.weight.data(),"QKV weights changed");
            record_cache(3*each,true);
        }
        for(int r=0;r<tokens;r+=ffRows) {
            int n=std::min(ffRows,tokens-r);
            products->linear(tmp+r*d,packed,table,mid,n,d,3*d,false);
            GpuTimer timer("sky_split");
            gpu::sky::split_qkv(mid,q+r*d,k+r*d,v+r*d,n,d);
            checked(cudaGetLastError());
        }
    }

    // Polling alone can enqueue a whole long clip's attention before the
    // device completes its first tile. Bound pending work without adding
    // any device-to-host copies or barriers to the short-clip path.
    void beforeTile(int index) {
        if(tokens>4096 && index && index%8==0) checked(cudaStreamSynchronize(nullptr));
        poll();
    }
    void attention(const float* query,const float* key,const float* value,float* out,int count) {
        // Partition only query rows for ordinary clips. Long clips also split
        // keys, retaining the stable maximum, normalizer and combined output.
        constexpr float scale=0.08838834764831845f;
        const int chunk=count==tokens?keyTile:count;
        int tileIndex=0;
        for(int i=0;i<tokens;i+=queryTile) {
            int nq=std::min(tokens-i,queryTile);
            float* y=out+size_t(i)*d;
            for(int start=0;start<count;start+=chunk) {
                beforeTile(tileIndex++);
                int nk=std::min(chunk,count-start);
                size_t offset=size_t(start)*d;
                products->scores(query+size_t(i)*d,key+offset,scores,nq,nk);
                {
                    GpuTimer timer("sky_softmax");
                    if(chunk>=count) gpu::normalize_scores(scores,nq,nk,heads,scale);
                    else gpu::sky::update_scores(scores,state,nq*heads,nk,scale,start==0);
                    checked(cudaGetLastError());
                }
                products->values(scores,value+offset,chunk>=count?y:partial,nq,nk);
                if(chunk<count) {
                    GpuTimer timer("sky_combine");
                    gpu::sky::combine(y,partial,state,nq*heads,dim,start==0);
                    checked(cudaGetLastError());
                }
            }
        }
        record_attention();
    }
    void context(int layer,int which,Data condition,const SkyBlock::Linear& key,const SkyBlock::Linear& value,
                 int index,const float* bias,const float* scale,float* dst) {
        int n=which==2?257:512;
        const size_t elems=size_t(n)*d;
        if(!condReady[which]) {
            copy(cond[which],condition.data(),elems*4,Payload::ConditionKV);
            condReady[which]=true;
        }
        auto& block=blocks[layer];
        bool keep=layer<kvBlocks;
        auto keyPtr=keep?kvArea+(layer*contextElements+size_t(which)*2*512*d):kTmp;
        auto valuePtr=keep?keyPtr+elems:vTmp;
        if(!block.ready[which]) {
            products->linear(cond[which],matrix(key,layer,index),bias,keyPtr,n,d,d,false);
            {
                GpuTimer timer("sky_rms");
                gpu::sky::rms_rotate(keyPtr,scale,nullptr,n,d);
                checked(cudaGetLastError());
            }
            products->linear(cond[which],matrix(value,layer,index+1),bias+d,valuePtr,n,d,d,false);
            block.ready[which]=keep;
            if(keep) contextUsed+=8*elems;
            ++missedKv;
        } else ++savedKv;
        attention(q,keyPtr,valuePtr,dst,n);
    }
    void self(const SkyBlock& b,int layer,const float* table) {
        ProfileScope phase("self");
        {
            GpuTimer timer("sky_modulate");
            gpu::sky::norm(x,tmp,m+d,m,tokens,d,true);
        }
        if(fusedQkv) combinedQkv(b,layer,table);
        else {
            products->linear(tmp,matrix(b.q,layer,0),table,q,tokens,d,d,false);
            products->linear(tmp,matrix(b.k,layer,1),table+d,k,tokens,d,d,false);
            products->linear(tmp,matrix(b.v,layer,2),table+2*d,v,tokens,d,d,false);
        }
        {
            GpuTimer timer("sky_rms_rope");
            gpu::sky::rms_rotate(q,table+4*d,rotary,tokens,d);
            gpu::sky::rms_rotate(k,table+5*d,rotary,tokens,d);
            checked(cudaGetLastError());
        }
        attention(q,k,v,tmp,tokens);
        products->linear(tmp,matrix(b.out,layer,3),table+3*d,q,tokens,d,d,false);
        if(path=="self" || fusedResidual) return;
        GpuTimer timer("sky_skip");
        gpu::sky::residual(x,q,m+2*d,tokens*d,d);
        checked(cudaGetLastError());
    }
    void cross(const SkyBlock& b,int layer,bool blank,const float* table,Data text,Data vision) {
        ProfileScope phase("cross");
        {
            GpuTimer timer(fusedResidual?"sky_residual_norm":"sky_norm");
            if(fusedResidual)
                gpu::sky::residual_norm(x,q,m+2*d,tmp,table+6*d,table+7*d,tokens,d);
            else gpu::sky::norm(x,tmp,table+6*d,table+7*d,tokens,d,false);
            checked(cudaGetLastError());
        }
        products->linear(tmp,matrix(b.cq,layer,4),table+8*d,q,tokens,d,d,false);
        {
            GpuTimer timer("sky_rms");
            gpu::sky::rms_rotate(q,table+14*d,nullptr,tokens,d);
        }
        context(layer,blank?1:0,text,b.ck,b.cv,5,table+9*d,table+15*d,tmp);
        context(layer,2,vision,b.ik,b.iv,7,table+11*d,table+16*d,k);
        {
            GpuTimer timer("sky_merge");
            gpu::sky::residual(tmp,k,nullptr,tokens*d,d);
        }
        products->linear(tmp,matrix(b.co,layer,9),table+13*d,q,tokens,d,d,false);
        GpuTimer timer("sky_skip");
        gpu::sky::residual(x,q,nullptr,tokens*d,d);
        checked(cudaGetLastError());
    }
    void feedForward(const SkyBlock& b,int layer,const float* table) {
        ProfileScope phase("ffn");
        // Both matrices fit in independent stage slots. A cache miss transfers
        // them once per whole layer, independent of the number of FFN tiles.
        auto w1=matrix(b.ff1,layer,10),w2=matrix(b.ff2,layer,11);
        for(int base=0;base<tokens;base+=ffRows) {
            beforeTile(base/ffRows);
            const int n=std::min(tokens-base,ffRows);
            float* target=x+size_t(base)*d;
            {
                GpuTimer timer("sky_modulate");
                gpu::sky::norm(target,tmp,m+4*d,m+3*d,n,d,true);
            }
            products->linear(tmp,w1,table+18*d,mid,n,d,hidden,true);
            products->linear(mid,w2,table+17*d,q,n,hidden,d,false);
            GpuTimer timer("sky_skip");
            gpu::sky::residual(target,q,m+5*d,n*d,d);
            checked(cudaGetLastError());
        }
    }
    ~Impl() {
        if(arena.data) cudaStreamSynchronize(nullptr);
        if(used) record_cache_use(used,false);
    }
#endif
};

SkyRunner::SkyRunner(int width,int height,int frames,const std::string& path,int kv,
                     std::function<void()> check,int bits):impl(std::make_unique<Impl>()) {
    require(width>=2 && height>=2 && width%2==0 && height%2==0 && width<=120 && height<=120 &&
            frames>=1 && frames<=25 && width*height*frames/4<=51000,"sky_runner geometry");
    require(kv>=0 && kv<=30 && bool(check),"sky_runner options");
    require(bits==32 || bits==16 || bits==8,"sky_runner precision");
    auto& a=*impl;
    a.poll=std::move(check);
    a.bits=bits;
    a.path=path;
    if(path=="legacy") a.sections=0;
    else if(path=="self" || path=="residual") a.sections=1;
    else if(path=="cross") a.sections=2;
    else if(path=="block" || path=="resident") a.sections=3;
    else throw std::invalid_argument("unknown DR_SKY_PATH");
    if(bits!=32 && (a.sections!=3 || !device_attention()))
        throw std::invalid_argument("FFN storage experiment needs CUDA block or resident path");
    if(!a.sections || !device_attention()) {a.reason=a.sections?"cpu":"legacy";return;}
#ifdef DR_CUDA
    a.initialize(width,height,frames,kv);
#endif
}
SkyRunner::~SkyRunner()=default;
bool SkyRunner::enabled() const {return impl->active;}
bool SkyRunner::resident() const {return enabled() && impl->path=="resident";}
size_t SkyRunner::host_cache_limit() const {return impl->hostCache;}
int SkyRunner::run(int layer,bool blank,const SkyBlock& b,std::span<float> host,Data modulation,
                   Data text,Data vision,bool first,bool last) {
    auto& a=*impl;
    if(!a.active) return 0;
#ifdef DR_CUDA
    require(layer>=0 && layer<30 && host.size()==size_t(a.tokens)*d &&
            modulation.size()==6*d && text.size()==512*d && vision.size()==257*d,"sky_runner input shape");
    a.validate(b);
    a.poll();
    if(a.resident && !first)
        require(a.pending && a.prevBlank==blank && layer==a.priorLayer+1,"invalid resident continuation");
    if(first || !a.resident) copy(a.x,host.data(),host.size_bytes(),Payload::Activation);
    copy(a.m,modulation.data(),modulation.size_bytes(),Payload::Activation);
    auto table=a.vectorTable(b,layer);
    a.self(b,layer,table);
    if(a.sections>=2) a.cross(b,layer,blank,table,text,vision);
    if(a.sections>=3) a.feedForward(b,layer,table);
    if(a.path=="self") {
        // Reference boundary for measuring just the GPU self-attention section.
        std::vector<float> delta(host.size());
        copy(delta.data(),a.q,host.size_bytes(),Payload::Activation,false);
        for(size_t i=0;i<host.size();++i) host[i]+=delta[i]*modulation[2*d+i%d];
    } else if(!a.resident || last) {
        copy(host.data(),a.x,host.size_bytes(),last && a.sections==3?Payload::Result:Payload::Activation,false);
    }
    a.pending=a.resident && !last;
    a.prevBlank=blank;
    a.priorLayer=layer;
    return a.sections;
#else
    (void)layer;(void)blank;(void)b;(void)host;(void)modulation;(void)text;(void)vision;(void)first;(void)last;
    return 0;
#endif
}
void SkyRunner::finish(Data params,SkyBlock::Linear projection,std::span<float> flow) {
    require(resident(),"no resident SkyReels state");
#ifdef DR_CUDA
    auto& a=*impl;
    require(a.pending && a.priorLayer==29 && params.size()==2*d && projection.weight.size()==64*d &&
            projection.bias.size()==64 && flow.size()==size_t(a.tokens)*64,"invalid SkyReels output");
    ProfileScope phase("output_projection");
    a.poll();
    // The FFN staging buffers and six-vector modulation table are now free.
    copy(a.m,params.data(),params.size_bytes(),Payload::Activation);
    copy(a.m+2*d,projection.bias.data(),projection.bias.size_bytes(),Payload::Bias);
    a.uploader.send(a.stage[0],projection.weight);
    {
        GpuTimer timer("sky_modulate");
        gpu::sky::norm(a.x,a.tmp,a.m+d,a.m,a.tokens,d,true);
        checked(cudaGetLastError());
    }
    a.products->linear(a.tmp,a.stage[0],a.m+2*d,a.q,a.tokens,d,64,false);
    copy(flow.data(),a.q,flow.size_bytes(),Payload::Result,false);
    a.pending=false;
#else
    (void)params;(void)projection;(void)flow;
#endif
}
nlohmann::json SkyRunner::stats() const {
    const auto& a=*impl;
    Json result={{"path",a.path},{"effective_path",a.active?a.path:"legacy"},
                 {"ffn_bits",a.bits},{"fallback",a.reason}};
#ifdef DR_CUDA
    if(a.active) {
        result.update(Json{{"gemm",a.products->backend},{"fuse",a.products->fuse},
            {"cache_policy",a.priority?"ffn":"first"},{"cache_capacity",a.weights.size},
            {"cache_bytes",a.used},{"arena_bytes",a.arena.size},{"ffn_tile",a.ffRows},
            {"query_tile",a.queryTile},{"key_tile",a.keyTile},{"kv_blocks",a.kvBlocks},
            {"kv_hit",a.savedKv},{"kv_miss",a.missedKv},{"kv_bytes",a.contextUsed},
            {"qkv",a.fusedQkv},{"residual_norm",a.fusedResidual},
            {"pinned_host_bytes",a.uploader.host?2*Upload::chunk:0},
            {"packed_ffn_bytes",a.packedBytes}});
    }
#endif
    return result;
}

nlohmann::json SkyRunner::packed_ffn_manifest(
    const std::function<std::string(const void*,size_t)>& digest) const {
    const auto& a=*impl;
    require(a.active && a.bits!=32 && bool(digest),"expected experimental FFN storage");
    Json matrices=Json::object();
#ifdef DR_CUDA
    std::vector<std::byte> packed(std::max(a.storage(10),a.storage(11)));
    for(size_t layer=0;layer<a.blocks.size();++layer) {
        for(int slot:{10,11}) {
            const auto& entry=a.blocks[layer].weights[slot];
            if(!entry.ptr) continue;
            a.poll();
            const auto bytes=a.storage(slot);
            checked(cudaMemcpy(packed.data(),entry.ptr,bytes,cudaMemcpyDeviceToHost));
            const int rows=slot==10?hidden:d;
            const int columns=slot==10?d:hidden;
            const auto prefix="blocks."+std::to_string(layer)+".ffn.net.";
            Json matrix={{"shape",{rows,columns}},{"source_bytes",Impl::ffnElements*4},
                         {"packed_bytes",bytes},{"source_sha256",digest(entry.identity,Impl::ffnElements*4)},
                         {"packed_sha256",digest(packed.data(),bytes)}};
            if(a.bits==8) matrix["scales_sha256"]=digest(packed.data()+a.ffnSize(),size_t(rows)*4);
            matrices[prefix+(slot==10?"0.proj.weight":"2.weight")]=std::move(matrix);
        }
    }
#endif
    require(!matrices.empty(),"missing experimental FFN matrices");
    return {{"converter","dumbrunner-sky-ffn-cuda-v1"},{"source","FP32 LE"},
            {"storage",a.bits==16?"FP16 LE":"INT8"},{"accumulation","FP32"},
            {"layout","row-major [out,in]"},{"rounding","round to nearest, ties to even"},
            {"scales",a.bits==16?"none":"FP32 LE per output, appended after matrix (absmax/127; 1 for zero row)"},
            {"matrices",std::move(matrices)}};
}
} // namespace dr::tensor
