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
#include <chrono>
#include <cstdlib>
#include <optional>
#ifdef DR_GENERATION
#include <windows.h>
#include <psapi.h>
#endif
#include <stdexcept>
#ifdef DR_CUDA
#include <cuda_runtime_api.h>
#include <unordered_map>
#include "backends/cuda/kernels.h"
#ifdef DR_GENERATION
#include "backends/cuda/sky.h"
#endif
#endif

namespace dr::tensor {
#if defined(DR_CUDA) && defined(DR_GENERATION)
// Only tensor_test sets this thread-local cap to reproduce a small device.
// No environment variable or request field can override it in the server.
namespace testing { thread_local size_t attention_budget=SIZE_MAX; }
#endif
using Clock=std::chrono::steady_clock;
using Json=nlohmann::json;
namespace {
struct ResourceSample {
    uint64_t reads{},working_set{},available_gpu{};
    uint32_t faults{};
    bool has_io=false,has_memory=false,has_gpu=false;
    void take() {
#ifdef DR_GENERATION
        PROCESS_MEMORY_COUNTERS memory{};
        IO_COUNTERS io{};
        has_memory=GetProcessMemoryInfo(GetCurrentProcess(),&memory,sizeof memory)!=FALSE;
        has_io=GetProcessIoCounters(GetCurrentProcess(),&io)!=FALSE;
        reads=io.ReadTransferCount;
        faults=memory.PageFaultCount;
        working_set=memory.WorkingSetSize;
#endif
#ifdef DR_CUDA
        if(device_attention()) {
            size_t free=0,total=0;
            has_gpu=cudaMemGetInfo(&free,&total)==cudaSuccess;
            if(!has_gpu) cudaGetLastError();
            else available_gpu=free;
        }
#endif
    }
};
}
struct ProfileScope::State {
    State* parent;
    std::string stage,condition;
    int step,block;
    Counters before;
    uint64_t peak;
    Clock::time_point begin;
    double children=0;
    bool touched=false,sampled=false;
    ResourceSample initial;
};
void linear_avx(const float*,const float*,const float*,float*,int,int,int,int,int,bool);
void linear_bf16_avx(const float*,const std::byte*,const float*,float*,int,int,int,int,int);
void attention_avx(const float*,const float*,const float*,float*,int,int,int,int,float,int,int);
namespace {
struct Execution {
    std::function<void()> check;
    ProfileScope::State* scope=nullptr;
    bool detailed=false;
    bool summarize=false;
    std::map<std::pair<std::string,std::string>,size_t> stage_index;
    Json profile=Json::array();
#ifdef DR_CUDA
    cudaEvent_t start=nullptr,stop=nullptr;
    bool timing=false;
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
struct CpuTimer {
    const char* name;
    Clock::time_point begin;
    explicit CpuTimer(const char* label):name(exec.detailed?label:nullptr) { if(name) begin=Clock::now(); }
    ~CpuTimer() {
        if(!name) return;
        try {
            auto& timing=exec.metrics.cpu_ops[name];
            ++timing.calls;
            timing.ms+=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        } catch(...) { ++exec.metrics.timer_errors; }
    }
};
#ifdef DR_CUDA
void release_events() {
    if(exec.start) cudaEventDestroy(exec.start);
    if(exec.stop) cudaEventDestroy(exec.stop);
    exec.start=exec.stop=nullptr;
    exec.timing=false;
}
#endif
}
Device configured_device() { return exec.device; }
uint64_t reserve_bytes() { return exec.reserve; }
bool profiling() { return exec.detailed; }
void record_copy(Payload kind,bool h2d,uint64_t bytes) {
    auto& c=exec.metrics;
    auto& row=c.copies.at(static_cast<size_t>(kind));
    if(h2d) { c.h2d+=bytes; row.h2d+=bytes; ++row.h2d_calls; }
    else { c.d2h+=bytes; row.d2h+=bytes; ++row.d2h_calls; }
}
void record_cache(uint64_t bytes,bool hit,const char* reason) {
    auto& c=exec.metrics;
    if(hit) { ++c.cache_hits; c.cache_hit_bytes+=bytes; }
    else { ++c.cache_misses; c.cache_miss_bytes+=bytes; }
    ++c.cache_reasons[reason];
}
void record_allocation(uint64_t bytes,bool cache) {
    auto& c=exec.metrics;
    ++c.allocations;
    c.allocated+=bytes;
    c.live+=bytes;
    if(cache) c.cache_reserved+=bytes;
    c.peak_cache_reserved=std::max(c.peak_cache_reserved,c.cache_reserved);
    c.peak_workspace=std::max(c.peak_workspace,c.live);
    for(auto p=exec.scope;p;p=p->parent) p->peak=std::max(p->peak,c.live);
}
void record_free(uint64_t bytes,bool cache) {
    auto& c=exec.metrics;
    ++c.frees;
    c.freed+=bytes;
    c.live-=bytes;
    if(cache) c.cache_reserved-=bytes;
}
void record_cache_use(uint64_t bytes,bool added) {
    auto& c=exec.metrics;
    if(added) c.cache_used+=bytes;
    else c.cache_used-=bytes;
    c.peak_cache_used=std::max(c.peak_cache_used,c.cache_used);
}
void record_fallback(const char* reason) { ++exec.metrics.fallback_reasons[reason]; }
void record_linear(int count) { exec.metrics.gpu_linear+=count; }
void record_attention() { ++exec.metrics.gpu_attention; }
Json stats_json(const Counters& b,const Counters& a) {
    Json j={{"cpu_linear",a.cpu_linear-b.cpu_linear},{"gpu_linear",a.gpu_linear-b.gpu_linear},
            {"cpu_attention",a.cpu_attention-b.cpu_attention},{"gpu_attention",a.gpu_attention-b.gpu_attention},
            {"gpu_allocations",a.allocations-b.allocations},{"gpu_frees",a.frees-b.frees},
            {"gpu_allocated_bytes",a.allocated-b.allocated},{"gpu_freed_bytes",a.freed-b.freed},
            {"gpu_live_bytes",a.live},{"peak_gpu_allocated_bytes",a.peak_workspace},
            {"cache_reserved_bytes",a.cache_reserved},{"peak_cache_reserved_bytes",a.peak_cache_reserved},
            {"cache_used_bytes",a.cache_used},{"peak_cache_used_bytes",a.peak_cache_used},
            {"cache_hits",a.cache_hits-b.cache_hits},{"cache_misses",a.cache_misses-b.cache_misses},
            {"cache_hit_bytes",a.cache_hit_bytes-b.cache_hit_bytes},{"cache_miss_bytes",a.cache_miss_bytes-b.cache_miss_bytes},
            {"h2d_bytes",a.h2d-b.h2d},{"d2h_bytes",a.d2h-b.d2h},
            {"gpu_copy_ms",a.gpu_copy_ms-b.gpu_copy_ms},{"gpu_kernel_ms",a.gpu_kernel_ms-b.gpu_kernel_ms},
            {"timer_errors",a.timer_errors-b.timer_errors},{"profiling",profiling()}};
    constexpr const char* names[]={"weight","bias","activation","condition_kv","result"};
    uint64_t sent=0,received=0;
    for(size_t i=0;i<a.copies.size();++i) {
        auto& src=a.copies[i];
        auto& base=b.copies[i];
        sent+=src.h2d_calls-base.h2d_calls;
        received+=src.d2h_calls-base.d2h_calls;
        j["copies"][names[i]]={{"h2d_bytes",src.h2d-base.h2d},{"d2h_bytes",src.d2h-base.d2h},
                               {"h2d_calls",src.h2d_calls-base.h2d_calls},{"d2h_calls",src.d2h_calls-base.d2h_calls}};
    }
    j["h2d_calls"]=sent;
    j["d2h_calls"]=received;
    auto counts=[](auto& before,auto& after) {
        auto result=Json::object();
        for(auto& [key,value]:after) {
            uint64_t n=value-(before.contains(key)?before.at(key):0);
            if(n) result[key]=n;
        }
        return result;
    };
    auto times=[](auto& before,auto& after) {
        auto result=Json::object();
        for(auto& [key,value]:after) {
            auto base=before.contains(key)?before.at(key):Timing{};
            if(value.calls!=base.calls)
                result[key]={{"calls",value.calls-base.calls},{"ms",value.ms-base.ms}};
        }
        return result;
    };
    j["cache_reasons"]=counts(b.cache_reasons,a.cache_reasons);
    j["fallback_reasons"]=counts(b.fallback_reasons,a.fallback_reasons);
    j["gpu_events"]=times(b.gpu_events,a.gpu_events);
    j["cpu_ops"]=times(b.cpu_ops,a.cpu_ops);
    return j;
}
Json stats_json() {
    auto j=stats_json({},exec.metrics);
    j["profile"]=exec.profile;
    j["profile_mode"]=exec.detailed?(exec.summarize?"stage_summary":"scopes"):"off";
    return j;
}
ProfileScope::ProfileScope(const char* stage,int step,int block,const char* condition) {
    if(!exec.detailed) return;
    auto p=exec.scope;
    state=new State{p,stage?stage:p?p->stage:"generation",condition?condition:p?p->condition:"",
                    step>=0||!p?step:p->step,block>=0||!p?block:p->block,
                    exec.metrics,exec.metrics.live,Clock::now()};
    state->sampled=state->step<0 || state->stage=="step";
    if(state->sampled) state->initial.take();
    exec.scope=state;
}
ProfileScope::~ProfileScope() {
    if(!state) return;
    exec.scope=state->parent;
    const double wall=std::chrono::duration<double,std::milli>(Clock::now()-state->begin).count();
    if(exec.scope) exec.scope->children+=wall;
    try {
        auto row=stats_json(state->before,exec.metrics);
        row["stage"]=state->stage;
        row["condition"]=state->condition;
        row["step"]=state->step;
        row["block"]=state->block;
        row["peak_gpu_allocated_bytes"]=state->peak;
        row["wall_ms"]=wall;
        row["self_wall_ms"]=std::max(0.,wall-state->children);
        if(state->sampled) {
            ResourceSample sample;
            sample.take();
            auto& base=state->initial;
            if(sample.has_io && base.has_io) row["process_read_bytes"]=sample.reads-base.reads;
            if(sample.has_memory && base.has_memory) {
                row["process_page_faults"]=sample.faults-base.faults;
                row["working_set_before_bytes"]=base.working_set;
                row["working_set_after_bytes"]=sample.working_set;
            }
            if(sample.has_gpu && base.has_gpu) {
                row["available_gpu_before_bytes"]=base.available_gpu;
                row["available_gpu_after_bytes"]=sample.available_gpu;
            }
        }
        if(!exec.summarize) {
            exec.profile.push_back(std::move(row));
        } else {
            // Keep HTTP reports bounded independently of clip length and
            // diffusion depth. Nested rows are inclusive except self_wall_ms.
            auto [it,inserted]=exec.stage_index.emplace(
                std::make_pair(state->stage,state->condition),exec.profile.size());
            if(inserted) {
                row.erase("step");
                row.erase("block");
                row["count"]=1;
                exec.profile.push_back(std::move(row));
            } else {
                auto& summary=exec.profile.at(it->second);
                summary["count"]=summary.at("count").get<int>()+1;
                for(auto k:{"wall_ms","self_wall_ms","gpu_kernel_ms","gpu_copy_ms"})
                    summary[k]=summary.at(k).get<double>()+row.at(k).get<double>();
                for(auto k:{"h2d_bytes","d2h_bytes","h2d_calls","d2h_calls","gpu_linear","cpu_linear",
                            "gpu_attention","cpu_attention","cache_hits","cache_misses","cache_hit_bytes",
                            "cache_miss_bytes","gpu_allocations","gpu_frees","gpu_allocated_bytes","gpu_freed_bytes",
                            "timer_errors","process_page_faults","process_read_bytes"})
                    if(row.contains(k)) summary[k]=summary.value(k,uint64_t{})+row.at(k).get<uint64_t>();
                for(auto k:{"peak_gpu_allocated_bytes","peak_cache_reserved_bytes","peak_cache_used_bytes"})
                    summary[k]=std::max(summary.at(k).get<uint64_t>(),row.at(k).get<uint64_t>());
                for(auto k:{"gpu_live_bytes","cache_reserved_bytes","cache_used_bytes",
                            "working_set_after_bytes","available_gpu_after_bytes"})
                    if(row.contains(k)) summary[k]=row.at(k);
                for(auto k:{"cache_reasons","fallback_reasons"})
                    for(auto& [reason,n]:row.at(k).items())
                        summary[k][reason]=summary.at(k).value(reason,uint64_t{})+n.get<uint64_t>();
                for(auto k:{"copies","gpu_events","cpu_ops"}) {
                    for(auto& [name,values]:row.at(k).items()) {
                        auto& dst=summary[k][name];
                        if(dst.is_null()) dst=values;
                        else for(auto& [key,n]:values.items()) {
                            if(key=="ms") dst[key]=dst.at(key).get<double>()+n.get<double>();
                            else dst[key]=dst.at(key).get<uint64_t>()+n.get<uint64_t>();
                        }
                    }
                }
            }
        }
    } catch(...) { ++exec.metrics.timer_errors; }
    delete state;
}
GpuTimer::GpuTimer([[maybe_unused]] const char* operation,bool copy):transfer(copy) {
#ifdef DR_CUDA
    // Never nest event pairs or charge one launch to two operations.
    if(!exec.detailed || exec.timing) return;
    if((!exec.start && cudaEventCreate(&exec.start)!=cudaSuccess) ||
       (!exec.stop && cudaEventCreate(&exec.stop)!=cudaSuccess) ||
       cudaEventRecord(exec.start)!=cudaSuccess) {
        ++exec.metrics.timer_errors;
        return;
    }
    name=operation;
    exec.timing=true;
#endif
}
GpuTimer::~GpuTimer() {
#ifdef DR_CUDA
    if(!name) return;
    exec.timing=false;
    float ms=0;
    if(cudaEventRecord(exec.stop)!=cudaSuccess || cudaEventSynchronize(exec.stop)!=cudaSuccess ||
       cudaEventElapsedTime(&ms,exec.start,exec.stop)!=cudaSuccess) {
        ++exec.metrics.timer_errors;
        return;
    }
    try {
        auto& timing=exec.metrics.gpu_events[name];
        ++timing.calls;
        timing.ms+=ms;
        (transfer?exec.metrics.gpu_copy_ms:exec.metrics.gpu_kernel_ms)+=ms;
    } catch(...) { ++exec.metrics.timer_errors; }
#endif
}
void release_scratch() {
#ifdef DR_CUDA
    if(exec.buffer) {
        if(cudaFree(exec.buffer)==cudaSuccess) record_free(exec.capacity);
        exec.buffer=nullptr;
        exec.capacity=0;
    }
#endif
}
namespace {
// The first projection includes mapped-weight faults and actual computation.
// It is distinct from index construction and the model integrity pass.
struct FirstProjection {
    std::optional<ProfileScope> scope;
    FirstProjection() {
        if(!exec.detailed) return;
        for(auto* p=exec.scope;p;p=p->parent) {
            const auto& stage=p->stage;
            if(stage!="umt5" && stage!="clip" && stage!="vae_encode" && stage!="vae_decode" &&
               stage!="diffusion" && stage!="image" && stage!="speech") continue;
            if(!p->touched) {
                p->touched=true;
                scope.emplace(("first_projection_"+stage).c_str());
            }
            break;
        }
    }
};
#ifdef DR_CUDA
constexpr size_t io_bytes=256*1024;
cudaError_t transfer(void* dst,const void* src,size_t bytes,Payload kind,bool h2d=true) {
    cudaError_t rc;
    {
        GpuTimer timer(h2d?"h2d":"d2h",true);
        rc=cudaMemcpy(dst,src,bytes,h2d?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost);
    }
    if(rc==cudaSuccess) record_copy(kind,h2d,bytes);
    return rc;
}

bool cached_gemv(const float* x,const std::byte* w,const float* bias,float* y,int rows,int in,int out) {
    if(!exec.cache || exec.mapped || rows>3 || in%32 || 4ull*rows*(size_t(in)+out)>io_bytes) {
        if(device_attention()) record_cache(2ull*in*out,false,!exec.cache?"disabled":"bf16_shape");
        return false;
    }
    if(exec.check) exec.check();
    auto check=[](cudaError_t status) {
        if(status!=cudaSuccess) throw std::runtime_error(std::string("BF16 CUDA: ")+cudaGetErrorString(status));
    };
    size_t bytes=2ull*in*out;
    auto found=exec.resident.find(w);
    if(found==exec.resident.end()) {
        if(bytes>exec.cache_bytes-io_bytes-exec.used) { record_cache(bytes,false,"capacity"); return false; }
        check(transfer(exec.cache+exec.used,w,bytes,Payload::Weight));
        found=exec.resident.emplace(w,Execution::Resident{exec.used,bytes}).first;
        exec.used+=bytes;
        record_cache_use(bytes);
        record_cache(bytes,false,"cold");
    } else if(found->second.bytes!=bytes) { record_cache(bytes,false,"shape"); return false; }
    else record_cache(bytes,true);
    auto dx=reinterpret_cast<float*>(exec.cache+exec.cache_bytes-io_bytes);
    auto dy=dx+size_t(rows)*in;
    check(transfer(dx,x,4ull*rows*in,Payload::Activation));
    for(int r=0;r<rows;++r) {
        GpuTimer timer("gemv_bf16");
        gpu::gemv(30,exec.cache+found->second.offset,dx+size_t(r)*in,dy+size_t(r)*out,out,in);
    }
    check(cudaGetLastError());
    check(transfer(y,dy,4ull*rows*out,Payload::Activation,false));
    if(bias) for(int r=0;r<rows;++r)
        for(int j=0;j<out;++j) y[size_t(r)*out+j]+=bias[j];
    record_linear();
    return true;
}

struct CudaBuffer {
    float* p=nullptr;
    size_t owned=0;
    ~CudaBuffer(){ if(owned && cudaFree(p)==cudaSuccess) record_free(owned); }
    cudaError_t allocate(size_t bytes) {
        if(exec.capacity>=bytes) {p=exec.buffer; return cudaSuccess;}
        release_scratch();
        auto status=cudaMalloc(reinterpret_cast<void**>(&p),bytes);
        if(status==cudaSuccess) {
            record_allocation(bytes);
            if(exec.check) {exec.buffer=p; exec.capacity=bytes;}
            else owned=bytes;
        }
        return status;
    }
};
const float* cached_matrix(const float* w,size_t bytes) {
    if(!exec.mapped) { record_cache(bytes,false,"disabled"); return nullptr; }
    auto it=exec.resident.find(reinterpret_cast<const std::byte*>(w));
    if(it==exec.resident.end() || it->second.bytes!=bytes) {
        record_cache(bytes,false,"unregistered");
        return nullptr;
    }
    auto& entry=it->second;
    if(entry.offset==SIZE_MAX) {
        if(bytes>exec.cache_bytes-exec.used) { record_cache(bytes,false,"capacity"); return nullptr; }
        auto rc=transfer(exec.cache+exec.used,w,bytes,Payload::Weight);
        if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        entry.offset=exec.used;
        exec.used+=bytes;
        record_cache_use(bytes);
        record_cache(bytes,false,"cold");
    } else record_cache(bytes,true);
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
    auto dx=buffer.p, dw=dx+xb, db=dw+tile*(cached?0:in), dy=db+tile;
    check(transfer(dx,x,xb*4,Payload::Activation));
    for(size_t offset=0;offset<size_t(out);offset+=tile) {
        if(exec.check) exec.check();
        size_t count=std::min(tile,size_t(out)-offset);
        if(!cached) check(transfer(dw,w+offset*in,count*in*4,Payload::Weight));
        if(bias) check(transfer(db,bias+offset,count*4,Payload::Bias));
        auto linear=exec.check?gpu::generation_linear:gpu::linear;
        {
            GpuTimer timer("linear");
            linear(dx,cached?cached+offset*in:dw,bias?db:nullptr,dy,rows,in,int(count));
        }
        check(cudaGetLastError());
        {
            GpuTimer timer("d2h",true);
            check(cudaMemcpy2D(y+offset,size_t(out)*4,dy,count*4,count*4,rows,cudaMemcpyDeviceToHost));
        }
        record_copy(Payload::Activation,false,4ull*rows*count);
    }
    record_linear();
    return true;
}
#ifdef DR_GENERATION
// Last CUDA fallback when even one query row and the complete K/V pair
// cannot coexist. Keep the output and softmax state resident across key
// tiles and download a row only once its full denominator is known.
bool stream_attention(const float* q,const float* k,const float* v,float* y,
                      int nq,int nk,int heads,int dim,float scale,Payload kv_kind,size_t room) {
    const size_t stride=size_t(heads)*dim,words=room/sizeof(float);
    CudaBuffer buffer;
    auto check=[](cudaError_t status) {
        if(status!=cudaSuccess) throw std::runtime_error(std::string("streamed attention CUDA: ")+cudaGetErrorString(status));
    };
    // Prefer more query rows to reduce repeated host K/V reads. The
    // bounded score tile still obeys the 64 MiB limit on large devices.
    for(size_t keys=std::min<size_t>(512,nk/2);keys;keys/=2) {
        const size_t fixed=2*keys*stride;
        const size_t per=3*stride+(keys+4)*heads;
        if(words<fixed+per) continue;
        size_t rows=std::min({size_t(nq),size_t(4096),(words-fixed)/per,
                              (size_t(16)<<20)/keys/heads,size_t(INT32_MAX-255)/stride});
        for(;rows;rows/=2) {
            auto status=buffer.allocate(sizeof(float)*(fixed+rows*per));
            if(status==cudaSuccess) break;
            if(status!=cudaErrorMemoryAllocation) check(status);
            cudaGetLastError();
        }
        if(!rows) continue;
        record_fallback("attention_streamed_kv");
        // float4 softmax state starts at the aligned allocation base.
        auto state=buffer.p,dq=state+4*rows*heads,dy=dq+rows*stride,partial=dy+rows*stride;
        auto dk=partial+rows*stride,dv=dk+keys*stride,scores=dv+keys*stride;
        for(size_t i=0;i<size_t(nq);i+=rows) {
            exec.check();
            int n=int(std::min(rows,size_t(nq)-i));
            check(transfer(dq,q+i*stride,n*stride*4,Payload::Activation));
            for(size_t j=0;j<size_t(nk);j+=keys) {
                exec.check();
                int m=int(std::min(keys,size_t(nk)-j));
                check(transfer(dk,k+j*stride,m*stride*4,kv_kind));
                check(transfer(dv,v+j*stride,m*stride*4,kv_kind));
                GpuTimer timer("attention_streamed_kv");
                gpu::attention_scores(dq,dk,scores,n,m,heads,dim);
                gpu::sky::update_scores(scores,state,n*heads,m,scale,j==0);
                gpu::attention_values(scores,dv,partial,n,m,heads,dim);
                gpu::sky::combine(dy,partial,state,n*heads,dim,j==0);
                check(cudaGetLastError());
            }
            check(transfer(y+i*stride,dy,n*stride*4,Payload::Activation,false));
        }
        record_attention();
        return true;
    }
    return false;
}
#endif
bool gpu_attention(const float* q,const float* k,const float* v,float* y,
                   int nq,int nk,int heads,int dim,float scale,Payload kv_kind) {
    auto check=[](cudaError_t status) {
        if(status!=cudaSuccess) throw std::runtime_error(std::string("attention CUDA: ")+cudaGetErrorString(status));
    };
    size_t free=0,total=0;
    if(cudaMemGetInfo(&free,&total)!=cudaSuccess) { cudaGetLastError(); free=0; }
    free+=exec.capacity;
    const size_t stride=size_t(heads)*dim, kv=size_t(nk)*stride;
    const size_t per=2*stride+size_t(heads)*nk;
    size_t room=free>exec.reserve?free-exec.reserve:0;
#ifdef DR_GENERATION
    room=std::min(room,testing::attention_budget);
#endif
    // Keep K/V resident and stream query tiles. Cap score storage at 64 MiB.
    size_t tile=std::min(size_t(nq),std::max<size_t>(1,(16ull<<20)/heads/nk));
    CudaBuffer buffer;
    for(;tile;tile/=2) {
        auto bytes=4*(kv*2+per*tile);
        if(bytes>room) continue;
        auto rc=buffer.allocate(bytes);
        if(rc==cudaSuccess) break;
        if(rc!=cudaErrorMemoryAllocation) check(rc);
        cudaGetLastError();
    }
    if(!tile) {
        size_t minimum=4*(kv*2+per);
#ifdef DR_GENERATION
        if(stream_attention(q,k,v,y,nq,nk,heads,dim,scale,kv_kind,room)) return true;
        minimum=std::min(minimum,4*(5*stride+5*size_t(heads)));
#endif
        if(exec.device==Device::Cuda) throw BudgetExceeded("attention minimum bytes including reserve "+
            std::to_string(std::min<uint64_t>(UINT64_MAX-exec.reserve,minimum)+exec.reserve)+
            ", available "+std::to_string(free));
        return false;
    }
    auto dk=buffer.p,dv=dk+kv,dq=dv+kv,dy=dq+stride*tile,scratch=dy+stride*tile;
    check(transfer(dk,k,kv*4,kv_kind));
    check(transfer(dv,v,kv*4,kv_kind));
    for(size_t i=0;i<size_t(nq);i+=tile) {
        exec.check();
        auto n=std::min(tile,size_t(nq)-i);
        check(transfer(dq,q+i*stride,n*stride*4,Payload::Activation));
        {
            GpuTimer timer("attention");
            gpu::full_attention(dq,dk,dv,dy,scratch,int(n),nk,heads,dim,scale);
        }
        check(cudaGetLastError());
        check(transfer(y+i*stride,dy,n*stride*4,Payload::Activation,false));
    }
    record_attention();
    return true;
}
#endif
}
Workspace::Workspace(std::function<void()> check) {
    valid(check && !exec.check);
    exec.check=std::move(check);
}
Workspace::~Workspace() {
    release_scratch();
#ifdef DR_CUDA
    release_events();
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
    record_allocation(bytes,true);
#else
    (void)weight_bytes;
#endif
}
WeightCache::WeightCache(const safetensors::ModelIndex& model,size_t max_bytes) {
#ifdef DR_CUDA
    valid(!exec.cache);
    if(!device_attention() || !max_bytes) return;
    size_t available=0,total=0;
    if(cudaMemGetInfo(&available,&total)!=cudaSuccess) {cudaGetLastError(); return;}
    // Retain headroom for attention, FFN tiles and the configured reserve.
    if(available<=exec.reserve) return;
    available-=exec.reserve;
    const size_t headroom=(768ull<<20)-std::min<size_t>(exec.capacity,768ull<<20);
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
    for(size_t bytes=std::min({desired,available-headroom,max_bytes});bytes>=1<<20;bytes/=2) {
        void* ptr=nullptr;
        auto rc=cudaMalloc(&ptr,bytes);
        if(rc==cudaErrorMemoryAllocation) {cudaGetLastError(); continue;}
        if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        exec.cache=static_cast<std::byte*>(ptr);
        exec.cache_bytes=bytes;
        exec.mapped=true;
        exec.resident.swap(index);
        record_allocation(bytes,true);
        break;
    }
#else
    (void)model;
    (void)max_bytes;
#endif
}
WeightCache::~WeightCache() {
#ifdef DR_CUDA
    if(exec.cache && cudaFree(exec.cache)==cudaSuccess) {
        record_cache_use(exec.used,false);
        record_free(exec.cache_bytes,true);
    }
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
void configure(Device device,int threads,uint64_t reserve,bool summarize) {
    valid(threads>0 && threads<=64);
    valid(!exec.scope);
#ifndef DR_CUDA
    if(device==Device::Cuda) throw std::invalid_argument("CUDA requested in CPU build");
#endif
    if(exec.threads!=threads) exec.pool.reset();
    exec.threads=threads;
    exec.reserve=reserve;
    exec.device=device;
#ifdef _WIN32
    char value[8]{};
    size_t size=0;
    exec.detailed=getenv_s(&size,value,sizeof(value),"DR_PROFILE")==0 && size==2 && value[0]=='1';
#else
    const char* value=std::getenv("DR_PROFILE");
    exec.detailed=value && std::strcmp(value,"1")==0;
#endif
    exec.profile=Json::array();
    exec.summarize=summarize;
    exec.stage_index.clear();
    exec.metrics={};
#ifdef DR_CUDA
    // Tests may switch device policies between operations in a live workspace.
    release_events();
    auto& c=exec.metrics;
    c.live=c.peak_workspace=exec.capacity+exec.cache_bytes;
    c.cache_used=c.peak_cache_used=exec.used;
    c.cache_reserved=c.peak_cache_reserved=exec.cache_bytes;
#endif
}
Counters counters(){ return exec.metrics; }
SpatialHistory::~SpatialHistory() {reset();}
void SpatialHistory::reset() {
#ifdef DR_CUDA
    if(data && cudaFree(data)==cudaSuccess) {
        record_cache_use(3*plane*sizeof(float),false);
        record_free(3*plane*sizeof(float),true);
    }
#endif
    data=nullptr;
    plane=next=0;
}
size_t SpatialHistory::reserve(size_t elements,size_t budget) {
    valid(!data && elements>0 && elements<=INT32_MAX);
#ifdef DR_CUDA
    const size_t bytes=3*elements*sizeof(float);
    if(!device_attention() || bytes>budget) return 0;
    // Keep the same headroom as the mapped weight cache. In particular the
    // next layer may need larger planes than the current one.
    size_t free=0,total=0;
    if(cudaMemGetInfo(&free,&total)!=cudaSuccess) {cudaGetLastError(); return 0;}
    const size_t scratch=(768ull<<20)-std::min<size_t>(exec.capacity,768ull<<20);
    if(free<=exec.reserve || free-exec.reserve<scratch+bytes) return 0;
    void* ptr=nullptr;
    auto rc=cudaMalloc(&ptr,bytes);
    if(rc==cudaErrorMemoryAllocation) {cudaGetLastError(); return 0;}
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    data=static_cast<float*>(ptr);
    plane=elements;
    record_allocation(bytes,true);
    record_cache_use(bytes);
    return bytes;
#else
    (void)budget;
    return 0;
#endif
}
bool try_spatial(const Spatial& s,const float* x,const float* older,const float* previous,
                 const float* weights,const float* bias,float* y,SpatialHistory* history) {
    valid(x && weights && bias && y && s.width>0 && s.width<=1024 && s.height>0 && s.height<=1024 &&
          // SD up blocks concatenate two 1280-wide residual branches.
          s.channels>0 && s.channels<=2560 && size_t(s.width)*s.height*s.channels<=INT32_MAX &&
          s.output>0 && s.output<=2048 && (s.time==1 || s.time==3) &&
          (s.time==3 || (!older && !previous)) && (s.kernel==1 || s.kernel==3) &&
          (s.stride==1 || (s.stride==2 && !s.upsample)) && (s.pad==0 || s.pad==1));
#ifdef DR_CUDA
    auto fallback=[&] {if(history) history->reset(); return false;};
    if(!device_attention() || s.channels<32 || s.output<32) return fallback();
    FirstProjection first_projection;
    exec.check();
    size_t free=0,total=0;
    if(cudaMemGetInfo(&free,&total)!=cudaSuccess) {cudaGetLastError(); return fallback();}
    const int cols=s.channels*s.time*s.kernel*s.kernel;
    const int pixels=s.out_width()*s.out_height();
    const size_t frame=size_t(s.width)*s.height*s.channels, matrix=size_t(s.output)*cols;
    const float* filter=cached_matrix(weights,4*matrix);
    const bool reuse=history && history->data;
    if(reuse) valid(s.time==3 && history->plane==frame &&
                    bool(older)==(history->next>=2) && bool(previous)==(history->next>=1));
    const size_t fixed=(reuse?0:frame*(1+int(older!=nullptr)+int(previous!=nullptr)))+s.output+(filter?0:matrix);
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
    if(!tile) return fallback();
    auto next=buffer.p;
    auto send=[&](const float* ptr,size_t n,Payload kind=Payload::Activation)->float* {
        if(!ptr) return nullptr;
        auto dst=next;
        check(transfer(dst,ptr,4*n,kind));
        next+=n;
        return dst;
    };
    if(!filter) filter=send(weights,matrix,Payload::Weight);
    auto db=send(bias,s.output,Payload::Bias);
    float *dx,*a,*b;
    if(reuse) {
        auto slot=[&](unsigned offset) {return history->data+((history->next+offset)%3)*frame;};
        dx=slot(0);
        a=older?slot(1):nullptr;
        b=previous?slot(2):nullptr;
        check(transfer(dx,x,4*frame,Payload::Activation));
        if(a) record_cache(4*frame,true,"spatial_history");
        if(b) record_cache(4*frame,true,"spatial_history");
    } else {
        dx=send(x,frame);
        a=send(older,frame);
        b=send(previous,frame);
    }
    auto out=next+size_t(tile)*cols;
    for(int start=0;start<pixels;start+=tile) {
        exec.check();
        const int count=std::min(tile,pixels-start);
        {
            GpuTimer timer("spatial_rows");
            gpu::spatial_rows(next,dx,a,b,start,count,s.width,s.height,s.channels,s.out_width(),s.time,
                              s.kernel,s.stride,s.pad,s.upsample,s.channels_last);
        }
        {
            GpuTimer timer("spatial_linear");
            gpu::generation_linear(next,filter,db,out,count,cols,s.output);
        }
        check(cudaGetLastError());
        auto bytes=4ull*count*s.output;
        check(transfer(y+size_t(start)*s.output,out,bytes,Payload::Activation,false));
        record_linear();
    }
    if(reuse) ++history->next;
    return true;
#else
    (void)history;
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
    auto next=buffer.p;
    auto send=[&](const float* ptr,size_t n,Payload kind) {
        auto dst=next;
        check(transfer(dst,ptr,4*n,kind));
        next+=n;
        return dst;
    };
    if(!first) first=send(w1,matrix,Payload::Weight);
    if(!second) second=send(w2,matrix,Payload::Weight);
    auto dx=send(x,io,Payload::Activation),db1=send(b1,hidden,Payload::Bias),db2=send(b2,width,Payload::Bias);
    { GpuTimer timer("ffn_expand"); gpu::generation_linear(dx,first,db1,next,rows,width,hidden); }
    { GpuTimer timer("gelu"); gpu::gelu_tanh(next,int(mid)); }
    { GpuTimer timer("ffn_project"); gpu::generation_linear(next,second,db2,dx,rows,hidden,width); }
    check(cudaGetLastError());
    check(transfer(y,dx,io*4,Payload::Activation,false));
    record_linear(2);
    return true;
#else
    return false;
#endif
}
static void project_rows(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out,
                         bool last_single) {
    valid(x && w && y && rows>0 && in>0 && out>0 && out<=INT32_MAX-16);
    FirstProjection first_projection;
#ifdef DR_CUDA
    int routing_rows=rows-int(last_single);
    if(exec.device==Device::Cuda || (exec.device==Device::Auto && routing_rows>=32 && int64_t(routing_rows)*out>=4096)) {
        if(gpu_linear(x,w,bias,y,rows,in,out)) return;
        record_fallback("linear_vram_unavailable");
    } else if(exec.device==Device::Auto) record_fallback(routing_rows<32?"linear_rows_lt_32":"linear_small_output");
    else record_fallback("linear_cpu_requested");
#else
    record_fallback(exec.device==Device::Auto?"linear_cpu_build":"linear_cpu_requested");
#endif
    CpuTimer timer("linear");
    ++exec.metrics.cpu_linear;
    const bool fast=exec.vectorized && exec.device!=Device::Scalar;
    exec.workers().rows((out+15)/16,[&](int start,int end) {
        int a=start*16,b=std::min(end*16,out);
        if(fast) return linear_avx(x,w,bias,y,rows,in,out,a,b,last_single);
        for(int r=0;r<rows;++r) for(int j=a;j<b;++j) {
            float sum=bias?bias[j]:0;
            for(int i=0;i<in;++i) sum+=x[size_t(r)*in+i]*w[size_t(j)*in+i];
            y[size_t(r)*out+j]=sum;
        }
    });
}
void linear(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out) {
    project_rows(x,w,bias,y,rows,in,out,false);
}
void linear_with_single(const float* x,const float* w,float* y,int rows,int in,int out) {
    valid(rows>=2);
    project_rows(x,w,nullptr,y,rows,in,out,true);
}
void linear_bf16(const float* x,const std::byte* w,const float* bias,float* y,int rows,int in,int out) {
    valid(x && w && y && rows>0 && in>0 && out>0 && out<=INT32_MAX-16);
    FirstProjection first_projection;
#ifdef DR_CUDA
    if(cached_gemv(x,w,bias,y,rows,in,out)) return;
#endif
    // Decode reads the mapped weights once, avoiding a full FP32 matrix copy per token.
    if(rows<=3 && exec.device!=Device::Cuda && exec.device!=Device::Scalar && exec.vectorized && in%8==0) {
        CpuTimer timer("linear_bf16");
        record_fallback("bf16_vectorized_decode");
        ++exec.metrics.cpu_linear;
        exec.workers().rows(out,[&](int a,int b) { linear_bf16_avx(x,w,bias,y,rows,in,out,a,b); });
        return;
    }
    std::vector<float> matrix(size_t(in)*out);
    {
        CpuTimer timer("bf16_expand");
        for(size_t i=0;i<matrix.size();++i) {
            uint16_t bits;
            std::memcpy(&bits,w+2*i,2);
            matrix[i]=std::bit_cast<float>(uint32_t(bits)<<16);
        }
    }
    linear(x,matrix.data(),bias,y,rows,in,out);
}
void layer_norm(const float* x,const float* weight,const float* bias,float* y,int rows,int width,float eps) {
    valid(x && weight && y && rows>0 && width>0 && eps>0);
    CpuTimer timer("layer_norm");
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
void attention(const float* q,const float* k,const float* v,float* y,int nq,int nk,int heads,int dim,float scale,
               [[maybe_unused]] Payload kv_kind) {
    valid(q && k && v && y && nq>0 && nk>0 && heads>0 && dim>0 && dim<=INT32_MAX/heads &&
          nq<=INT32_MAX/heads && std::isfinite(scale));
    const int stride=heads*dim;
#ifdef DR_CUDA
    if(device_attention() && (exec.device==Device::Cuda || int64_t(nq)*nk*heads>=65536)) {
        if(gpu_attention(q,k,v,y,nq,nk,heads,dim,scale,kv_kind)) return;
        record_fallback("attention_vram_unavailable");
    } else if(device_attention()) record_fallback("attention_small");
    else record_fallback(exec.check?"attention_cpu_requested":"attention_no_workspace");
#else
    record_fallback(exec.device==Device::Auto?"attention_cpu_build":"attention_cpu_requested");
#endif
    CpuTimer timer("attention");
    ++exec.metrics.cpu_attention;
    const bool fast=exec.vectorized && exec.device!=Device::Scalar && dim%8==0;
    auto run=[&](int a,int b) {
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
    };
    // If auto falls back after a long device-side query, keep CPU cancellation
    // responsive without losing any keys from the softmax normalization.
    for(int i=0;i<nq;) {
        if(exec.check) exec.check();
        const int rows=std::min(nq-i,exec.check?128:nq);
        exec.workers().rows(rows*heads,[&](int a,int b){run(i*heads+a,i*heads+b);});
        i+=rows;
    }
}
}
