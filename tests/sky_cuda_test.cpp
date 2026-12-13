#include "tensor/sky_cuda.h"
#include "tensor/ops.h"
#include "runtime/budget.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <cmath>
#ifdef DR_CUDA
#include "backends/cuda/sky.h"
#include "backends/cuda/kernels.h"
#include <cuda_runtime_api.h>
namespace dr::tensor::testing { extern thread_local size_t attention_budget; }
#endif

namespace {
using namespace dr;
using Vec=std::vector<float>;
void ensure(bool ok,const char* msg) {if(!ok) throw std::runtime_error(msg);}
#ifdef DR_CUDA
void cuda(cudaError_t status) {ensure(status==cudaSuccess,cudaGetErrorString(status));}
struct Floats {
    float* ptr=nullptr;
    size_t size;
    explicit Floats(size_t n):size(n){cuda(cudaMalloc(reinterpret_cast<void**>(&ptr),4*n));}
    ~Floats(){cudaFree(ptr);}
    void upload(const Vec& x){ensure(x.size()<=size,"oversize"); cuda(cudaMemcpy(ptr,x.data(),x.size()*4,cudaMemcpyHostToDevice));}
    Vec get() const {Vec y(size);cuda(cudaMemcpy(y.data(),ptr,size*4,cudaMemcpyDeviceToHost));return y;}
};
void compare(const Vec& x,const Vec& y,float atol=1e-5f) {
    ensure(x.size()==y.size(),"length");
    for(size_t i=0;i<x.size();++i)
        ensure(std::abs(x[i]-y[i])<=atol+1e-4f*std::abs(x[i]),"numeric mismatch");
}
Vec values(size_t n,int seed){
    Vec x(n);
    for(size_t i=0;i<n;++i) x[i]=(int((i*seed)%67)-33)*.03125f;
    return x;
}
void check_online(int nq,int nk,int kt) {
    constexpr int dim=16,heads=2,d=dim*heads;
    Vec q=values(nq*d,13),k=values(nk*d,11),v=values(nk*d,3),expected(q.size());
    for(int r=nk/2;r<nk;++r) for(int j=0;j<d;++j) k[r*d+j]*=25;
    tensor::configure(tensor::Device::Scalar,1);
    tensor::attention(q.data(),k.data(),v.data(),expected.data(),nq,nk,heads,dim,.25f);
    const int rows=nq*heads;
    Floats a(q.size()),b(k.size()),c(v.size()),prob(rows*kt),state(rows*4),y(q.size()),part(q.size());
    a.upload(q); b.upload(k); c.upload(v);
    for(int i=0;i<nk;i+=kt) {
        int n=std::min(kt,nk-i);
        gpu::attention_scores(a.ptr,b.ptr+i*d,prob.ptr,nq,n,heads,dim);
        gpu::sky::update_scores(prob.ptr,state.ptr,rows,n,.25f,!i);
        gpu::attention_values(prob.ptr,c.ptr+i*d,part.ptr,nq,n,heads,dim);
        gpu::sky::combine(y.ptr,part.ptr,state.ptr,rows,dim,!i);
    }
    compare(expected,y.get());
}
void long_shape(int tokens) {
    using namespace tensor;
    constexpr int heads=12,dim=128,d=heads*dim,qt=128,kt=512,groups=9;
    constexpr float scale=.08838834764831845f;
    // Exercise the actual low-memory attention path. Fit exactly two K/V
    // buffers, Q, output, partial, scores and four state words per row/head.
    constexpr size_t budget=sizeof(float)*(2*kt*d+qt*(3*d+(kt+4)*heads));
    struct Restore {
        size_t prior=testing::attention_budget;
        ~Restore(){testing::attention_budget=prior;}
    } restore;
    testing::attention_budget=budget;
    const int nq=qt+1+(tokens-1)%qt,tiles=(tokens+kt-1)/kt;
    Vec q(nq*d),k(tokens*d),v(tokens*d),y(nq*d);
    // The penultimate and last query tiles attend to ALL keys. Repeated
    // groups permit an independent FP64 reference without a square matrix.
    Vec keys=values(groups*d,11),vals=values(groups*d,23);
    for(float& x:keys) x*=.125f;
    std::fill_n(keys.end()-d,d,.875f); // a new maximum on the very last key
    for(int g=0;g<groups;++g) for(int h=0;h<heads;++h)
        vals[g*d+h*dim]=float(g==groups-1); // last-key probability
    int counts[groups]{};
    for(int i=0;i<tokens;++i) {
        int g=i==tokens-1?groups-1:(i+i/kt)%(groups-1);
        ++counts[g];
        std::copy_n(keys.data()+g*d,d,k.data()+i*d);
        std::copy_n(vals.data()+g*d,d,v.data()+i*d);
    }
    for(int i=0;i<nq;++i) for(int j=0;j<d;++j)
        q[i*d+j]=1.f+((tokens-nq+i+5*j)%17-8)*.03125f;
    auto run=[&] {
        attention(q.data(),k.data(),v.data(),y.data(),nq,tokens,heads,dim,scale,Payload::ConditionKV);
    };
    auto checked_stats=[] {
        auto c=counters();
        ensure(c.cpu_attention==0 && c.fallback_reasons["attention_streamed_kv"]==1,
               "expected CUDA online attention");
        ensure(c.peak_workspace==budget && !c.live && c.allocated==c.freed,"attention workspace");
        return c;
    };
    configure(Device::Cuda,1);
    {
        Workspace workspace([]{});
        run();
    }
    auto stats=checked_stats();
    auto kv=stats.copies.at(size_t(Payload::ConditionKV));
    ensure(stats.gpu_attention==1 && kv.h2d_calls==4ull*tiles && kv.h2d==4ull*tokens*d*sizeof(float) &&
           stats.d2h==y.size()*sizeof(float),"missing query or key tile");
    double max_error=0,squared=0,norm=0;
    for(int r=0;r<nq*heads;++r) {
        const int offset=(r%heads)*dim;
        double weights[groups],sum=0;
        for(int g=0;g<groups;++g) {
            double dot=0;
            for(int j=0;j<dim;++j) dot+=double(q[r*dim+j])*keys[g*d+offset+j];
            weights[g]=counts[g]*std::exp(dot*scale);
            sum+=weights[g];
        }
        for(int j=0;j<dim;++j) {
            double expected=0;
            for(int g=0;g<groups;++g) expected+=weights[g]*vals[g*d+offset+j];
            expected/=sum;
            double diff=std::abs(y[r*dim+j]-expected);
            ensure(diff<=1e-5+1e-4*std::abs(expected),"long attention numerical mismatch");
            max_error=std::max(max_error,diff);
            squared+=diff*diff;
            norm+=expected*expected;
        }
    }
    // Inject cancellation just after the first key poll. Measure both the
    // next poll and the time through stream drain and workspace destruction.
    using Clock=std::chrono::steady_clock;
    struct Cancel {};
    std::array<double,5> poll_ms{},cleanup_ms{};
    for(int trial=-2;trial<5;++trial) {
        configure(Device::Cuda,1);
        int polls=0;
        Clock::time_point requested,observed;
        try {
            Workspace workspace([&] {
                if(++polls==2) requested=Clock::now();
                else if(polls==3) {observed=Clock::now();throw Cancel{};}
            });
            run();
            throw std::runtime_error("missing key cancellation");
        } catch(const Cancel&) {}
        cuda(cudaStreamSynchronize(nullptr));
        auto released=Clock::now();
        auto cancelled=checked_stats();
        ensure(cancelled.copies.at(size_t(Payload::ConditionKV)).h2d==2ull*kt*d*sizeof(float) &&
               !cancelled.d2h && !cancelled.gpu_attention,"cancelled outside first key tile");
        if(trial>=0) {
            poll_ms[trial]=std::chrono::duration<double,std::milli>(observed-requested).count();
            cleanup_ms[trial]=std::chrono::duration<double,std::milli>(released-requested).count();
        }
    }
    std::sort(poll_ms.begin(),poll_ms.end());
    std::sort(cleanup_ms.begin(),cleanup_ms.end());
    std::cout<<nlohmann::json{{"tokens",tokens},{"heads",heads},{"dim",dim},{"query_start",tokens-nq},
        {"query_tile",qt},{"last_query_rows",nq-qt},{"key_tile",kt},{"last_key_rows",tokens-(tiles-1)*kt},
        {"peak_workspace_bytes",stats.peak_workspace},{"gpu_live_bytes",stats.live},{"kv_h2d_bytes",kv.h2d},
        {"max_abs",max_error},{"relative_l2",std::sqrt(squared/norm)},
        {"cancel_poll_ms_sorted",poll_ms},{"cancel_through_cleanup_ms_sorted",cleanup_ms}}<<std::endl;
}
void check_storage() {
    constexpr int rows=17,d=81;
    Vec x=values(rows*d,7);
    std::fill_n(x.begin(),d,0.f);
    Floats a(x.size()),b(x.size()),p(x.size()),s(rows),flag(1);
    for(auto bits:{16,8}) {
        a.upload(x);flag.upload({0});
        gpu::sky::pack(a.ptr,p.ptr,s.ptr,rows,d,bits,reinterpret_cast<int*>(flag.ptr));
        gpu::sky::unpack(p.ptr,b.ptr,s.ptr,rows,d,bits);
        ensure(flag.get()[0]==0,"invalid finite input");
        compare(x,b.get(),bits==8?.0041f:1e-5f);
    }
    x[13]=70000.f;
    a.upload(x);
    gpu::sky::pack(a.ptr,p.ptr,s.ptr,rows,d,16,reinterpret_cast<int*>(flag.ptr));
    ensure(flag.get()[0]!=0,"FP16 overflow not detected");
}
void check_norm() {
    constexpr int d=1536,n=13;
    Vec x=values(n*d,11),w=values(d,23),b=values(d,7),expected(x.size()),scale=w;
    for(float& s:scale) s+=1.f;
    Floats a(x.size()),s(w.size()),shift(b.size()),y(x.size());
    a.upload(x); s.upload(w); shift.upload(b);
    tensor::layer_norm(x.data(),scale.data(),b.data(),expected.data(),n,d,1e-6f);
    gpu::sky::norm(a.ptr,y.ptr,s.ptr,shift.ptr,n,d,true);
    compare(expected,y.get());
    Floats residual(x.size()),normalized(x.size());
    residual.upload(x);
    gpu::sky::residual_norm(residual.ptr,y.ptr,s.ptr,normalized.ptr,s.ptr,shift.ptr,n,d);
    gpu::sky::residual(a.ptr,y.ptr,s.ptr,n*d,d);
    for(int i=0;i<n*d;++i) x[i]+=expected[i]*w[i%d];
    compare(x,a.get());
    compare(x,residual.get());
    tensor::layer_norm(x.data(),w.data(),b.data(),expected.data(),n,d,1e-6f);
    compare(expected,normalized.get());
    Vec rot(n*128);
    for(int i=1;i<n*128;i+=2) rot[i]=1.f;
    Floats trig(rot.size());trig.upload(rot);
    gpu::sky::rms_rotate(a.ptr,s.ptr,trig.ptr,n,d);
    for(int r=0;r<n;r++) {
        double sq=0;
        for(int j=0;j<d;++j) sq+=double(x[r*d+j])*x[r*d+j];
        float inv=1/std::sqrt(float(sq/d)+1e-6f);
        for(int j=0;j<d;j+=2) {
            expected[r*d+j]=-x[r*d+j+1]*w[j+1]*inv;
            expected[r*d+j+1]=x[r*d+j]*w[j]*inv;
        }
    }
    compare(expected,a.get());
}
#endif
}
int main(int argc,char** argv) try {
    using namespace dr::tensor;
    if(argc!=1) {
        ensure(argc==2 && std::string_view(argv[1])=="--long-shapes","usage: sky_cuda_test [--long-shapes]");
#ifdef DR_CUDA
        int devices=0;
        cuda(cudaGetDeviceCount(&devices));
        ensure(devices>0,"--long-shapes requires a CUDA device");
        for(int n:{4095,4096,4097,3468,6120,8092,14280,15028,26520,28900,51000}) long_shape(n);
        return 0;
#else
        throw std::runtime_error("--long-shapes requires a CUDA build");
#endif
    }
    configure(Device::Cpu);
    SkyRunner cpu(68,68,3,"resident",0,[]{});
    ensure(!cpu.enabled(),"expected CPU fallback");
    bool rejected=false;
    try { SkyRunner test(68,68,3,"resident",1,[]{},8); }
    catch(const std::invalid_argument&) {rejected=true;}
    ensure(rejected,"precision mislabeled");
#ifdef DR_CUDA
    int devices=0;
    if(cudaGetDeviceCount(&devices)==cudaSuccess && devices>0) {
        check_norm();check_storage();
        for(int nq:{4095,4096,4097}) check_online(nq,83,37);
        check_online(67,513,128);
        configure(Device::Auto,1,SIZE_MAX);
        Workspace work([]{});
        SkyRunner limited(68,68,3,"resident",0,[]{});
        ensure(!limited.enabled(),"auto should decline");
        configure(Device::Cuda,1,SIZE_MAX);
        bool strict=false;
        try{ SkyRunner oom(68,68,3,"resident",0,[]{}); }
        catch(const dr::BudgetExceeded&){strict=true;}
        ensure(strict,"strict cuda should decline");
    } else {
        cudaGetLastError();
        configure(Device::Auto);
        Workspace work([]{});
        SkyRunner unavailable(68,68,3,"resident",0,[]{});
        ensure(!unavailable.enabled(),"auto without a driver should use CPU");
        ensure(counters().fallback_reasons.at("sky_no_cuda")==1,"missing driver fallback reason");
    }
#endif
    std::cout<<"SkyReels buffer policy, GPU normalization, storage and streaming softmax passed\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
