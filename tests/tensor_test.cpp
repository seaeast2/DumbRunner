#include "tensor/ops.h"
#include "tensor/spatial.h"
#include "runtime/budget.h"
#include "runtime/session.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace dr;
using Vec=std::vector<float>;

#if defined(DR_GENERATION) && defined(DR_CUDA)
namespace dr::tensor::testing { extern thread_local size_t attention_budget; }
#endif

namespace {
Vec values(size_t n,int seed) {
    Vec v(n);
    for(size_t i=0;i<n;++i) v[i]=float(int((i*seed+seed)%91)-45)/55.f;
    return v;
}
void compare(const Vec& expected,const Vec& actual) {
    if(expected.size()!=actual.size()) throw std::runtime_error("tensor sizes");
    for(size_t i=0;i<actual.size();++i)
        if(!std::isfinite(actual[i]) || std::abs(expected[i]-actual[i])>1e-5f+1e-4f*std::abs(expected[i]))
            throw std::runtime_error("tensor numerical mismatch");
}
#ifdef DR_CUDA
#ifdef DR_GENERATION
void streamed_attention() {
    constexpr int nq=137,nk=213,heads=3,dim=16,d=heads*dim;
    auto q=values(nq*d,3),k=values(nk*d,11),v=values(nk*d,7);
    // Later keys can shift the softmax maximum. The first and final query
    // tiles also have different lengths under the default 64 KiB budget.
    for(size_t i=(nk/2)*d;i<k.size();++i) k[i]*=18;
    Vec expected(q.size()),result(q.size());
    auto call=[&](Vec& out) {
        tensor::attention(q.data(),k.data(),v.data(),out.data(),nq,nk,heads,dim,.25f,tensor::Payload::ConditionKV);
    };
    tensor::configure(tensor::Device::Scalar,1);
    call(expected);
    using tensor::testing::attention_budget;
    struct Reset { ~Reset(){tensor::testing::attention_budget=SIZE_MAX;} } reset;
    char value[16]{};
    size_t length=0;
    if(getenv_s(&length,value,sizeof value,"DR_TEST_ATTENTION_BYTES")!=0)
        throw std::runtime_error("invalid DR_TEST_ATTENTION_BYTES");
    attention_budget=length>1?std::stoull(value):65536;
    if(attention_budget<16384 || attention_budget>65536)
        throw std::runtime_error("DR_TEST_ATTENTION_BYTES must be 16384..65536");
    for(auto device:{tensor::Device::Cuda,tensor::Device::Auto}) {
        tensor::configure(device);
        {
            tensor::Workspace workspace([]{});
            call(result);
            compare(expected,result);
        }
        auto c=tensor::counters();
        auto kv=c.copies.at(size_t(tensor::Payload::ConditionKV));
        if(c.gpu_attention!=1 || c.cpu_attention || c.fallback_reasons["attention_streamed_kv"]!=1 ||
           c.peak_workspace>attention_budget || c.live || kv.h2d_calls<4 || kv.h2d%(8ull*nk*d) ||
           c.h2d!=kv.h2d+q.size()*4 || c.d2h!=q.size()*4)
            throw std::runtime_error("streamed attention budget or counters");
    }
    struct Cancel {};
    int polls=0;
    tensor::configure(tensor::Device::Cuda);
    try {
        tensor::Workspace workspace([&]{if(++polls==3) throw Cancel{};});
        call(result);
        throw std::runtime_error("missing key tile cancellation");
    } catch(const Cancel&) {}
    if(tensor::counters().live) throw std::runtime_error("streamed attention cleanup");
    // One key, one query, output, partial, scores and four state words per head.
    constexpr size_t minimum=4*(5*d+5*heads);
    attention_budget=minimum-1;
    tensor::Workspace workspace([]{});
    try {
        call(result);
        throw std::runtime_error("strict CUDA silently fell back");
    } catch(const BudgetExceeded&) {}
    tensor::configure(tensor::Device::Auto);
    call(result);
    if(tensor::counters().cpu_attention!=1) throw std::runtime_error("missing CPU attention fallback");
    compare(expected,result);
}
#endif
void spatial_generators() {
    using tensor::Spatial;
    tensor::configure(tensor::Device::Cuda);
    tensor::Workspace workspace([]{});
    for(Spatial s:{Spatial{2,2,2560,32,1,3,1,1,false,false}, Spatial{13,11,32,64,1,3,2,1,false,false},
                   Spatial{12,10,32,64,1,3,2,0,false,true},
                   Spatial{7,5,32,64,1,3,1,1,true,true}, Spatial{11,9,32,64,3,3,1,1,false,true},
                   Spatial{11,9,32,64,3,1,1,0,false,true}}) {
        int pixels=s.out_width()*s.out_height(),taps=s.time*s.kernel*s.kernel;
        auto x=values(s.width*s.height*s.channels,7),older=values(x.size(),3),previous=values(x.size(),5);
        auto weight=values(taps*s.channels*s.output,23),bias=values(s.output,13);
        for(auto& f:weight) f*=.01f;
        Vec actual(pixels*s.output),ref(actual.size());
        auto a=s.time==3 && s.kernel==3?older.data():nullptr,b=s.time==3?previous.data():nullptr;
        if(!tensor::try_spatial(s,x.data(),a,b,weight.data(),bias.data(),actual.data()))
            throw std::runtime_error("CUDA spatial fallback");
        for(int i=0;i<pixels;++i) for(int o=0;o<s.output;++o) {
            double sum=bias[o];
            for(int k=0;k<taps;++k) {
                auto src=s.time==1 || k/(taps/3)==2?x.data():k/(taps/3)==1?b:a;
                int row=i/s.out_width()*s.stride-s.pad+(k/s.kernel)%s.kernel;
                int col=i%s.out_width()*s.stride-s.pad+k%s.kernel;
                if(!src || row<0 || col<0) continue;
                if(s.upsample) {row/=2; col/=2;}
                if(row>=s.height || col>=s.width) continue;
                for(int c=0;c<s.channels;++c) {
                    int j=s.channels_last?k*s.channels+c:c*taps+k;
                    sum+=double(src[(row*s.width+col)*s.channels+c])*weight[o*taps*s.channels+j];
                }
            }
            ref[i*s.output+o]=float(sum);
        }
        compare(ref,actual);
        if(s.time==3) {
            tensor::SpatialHistory history;
            const size_t bytes=x.size()*sizeof(float);
            if(history.reserve(x.size(),3*bytes-1) || history.reserve(x.size(),3*bytes)!=3*bytes)
                throw std::runtime_error("temporal cache budget");
            Vec past,last;
            for(int t=0;t<7;++t) {
                auto input=values(x.size(),7+t);
                auto project=[&](Vec& output,tensor::SpatialHistory* ring) {
                    if(!tensor::try_spatial(s,input.data(),past.empty()?nullptr:past.data(),
                            last.empty()?nullptr:last.data(),weight.data(),bias.data(),output.data(),ring))
                        throw std::runtime_error("temporal CUDA fallback");
                };
                project(ref,nullptr);
                const auto before=tensor::counters();
                project(actual,&history);
                auto after=tensor::counters();
                if(ref!=actual || after.cache_hit_bytes-before.cache_hit_bytes!=bytes*std::min(t,2) ||
                   after.h2d-before.h2d!=bytes+(weight.size()+bias.size())*sizeof(float))
                    throw std::runtime_error("temporal frame reuse");
                past=std::move(last);
                last=std::move(input);
            }
            history.reset();
            if(tensor::counters().cache_reserved || tensor::counters().cache_used)
                throw std::runtime_error("temporal cache leak");
        }
    }
}
void generation() {
    constexpr int rows=77,width=64,hidden=137;
    auto x=values(rows*width,3),a=values(hidden*width,7),b=values(hidden,29);
    auto c=values(hidden*width,11),d=values(width,17);
    for(auto& v:a) v*=.1f;
    for(auto& v:c) v*=.1f;
    Vec mid(rows*hidden),ref(x.size()),result(x.size());
    tensor::configure(tensor::Device::Scalar,1);
    tensor::linear(x.data(),a.data(),b.data(),mid.data(),rows,width,hidden);
    for(auto& v:mid) v*=.5f*(1+std::tanh(.79788456f*v*(1+.044715f*v*v)));
    tensor::linear(mid.data(),c.data(),d.data(),ref.data(),rows,hidden,width);
    tensor::configure(tensor::Device::Cuda);
    tensor::Workspace workspace([]{});
    if(!tensor::try_gelu_ffn(x.data(),a.data(),b.data(),c.data(),d.data(),result.data(),rows,width,hidden))
        throw std::runtime_error("CUDA FFN not exercised");
    compare(ref,result);
    if(tensor::counters().d2h!=4*result.size() || tensor::counters().gpu_linear!=2)
        throw std::runtime_error("FFN transfers");
    constexpr int heads=2,nk=91;
    auto q=values(rows*heads*width,3),k=values(nk*heads*width,11),v=values(k.size(),7);
    ref.resize(q.size()); result.resize(q.size());
    tensor::configure(tensor::Device::Scalar,1);
    tensor::attention(q.data(),k.data(),v.data(),ref.data(),rows,nk,heads,width,.125f);
    tensor::configure(tensor::Device::Cuda);
    tensor::attention(q.data(),k.data(),v.data(),result.data(),rows,nk,heads,width,.125f);
    if(!tensor::counters().gpu_attention) throw std::runtime_error("CUDA attention not exercised");
    compare(ref,result);
}
#endif
void run(tensor::Device device) {
    for(int rows:{1,3,4,7,32,33}) for(int n:{8,17,48,65}) {
        int out=n+7;
        Vec x=values(rows*n,11),w=values(n*out,23),b=values(out,3);
        Vec ref(rows*out),result(rows*out);
        tensor::configure(tensor::Device::Scalar,1);
        tensor::linear(x.data(),w.data(),b.data(),ref.data(),rows,n,out);
        tensor::configure(device,3);
        tensor::linear(x.data(),w.data(),b.data(),result.data(),rows,n,out);
        compare(ref,result);
        if(device==tensor::Device::Cuda && tensor::counters().gpu_linear!=1)
            throw std::runtime_error("CUDA linear not used");
    }
    for(int dim:{8,15,64}) {
        const int heads=3,nq=7,nk=11;
        Vec q=values(nq*heads*dim,11),k=values(nk*heads*dim,17),v=values(k.size(),19);
        Vec ref(q.size()),result(q.size());
        tensor::configure(tensor::Device::Scalar,1);
        tensor::attention(q.data(),k.data(),v.data(),ref.data(),nq,nk,heads,dim,0.25f);
        tensor::configure(device,3);
        tensor::attention(q.data(),k.data(),v.data(),result.data(),nq,nk,heads,dim,0.25f);
        compare(ref,result);
    }
}
}

int main(){
    try {
        run(tensor::Device::Cpu);
        Vec x={1,2,3,4,4,4}, w={1,2,3}, b={1,2,3};
        tensor::layer_norm(x.data(),w.data(),b.data(),x.data(),2,3);
        float r=1/std::sqrt(2.f/3+1e-5f);
        compare({1-r,2,3+3*r,1,2,3},x);
        Vec logits={10000,10000,10000,10000};
        tensor::softmax(logits.data(),4);
        compare({.25f,.25f,.25f,.25f},logits);
#ifdef DR_CUDA
        if(!device_info().starts_with("CUDA unavailable")) {
            run(tensor::Device::Cuda);
            generation();
#ifdef DR_GENERATION
            streamed_attention();
#endif
            spatial_generators();
            Vec host(65536,1),y(65536);
            tensor::configure(tensor::Device::Auto,2,SIZE_MAX);
            tensor::linear(host.data(),host.data(),nullptr,y.data(),256,256,256);
            if(tensor::counters().gpu_linear || tensor::counters().cpu_linear!=1)
                throw std::runtime_error("automatic memory fallback");
            compare(Vec(y.size(),256.f),y);
        }
#endif
        std::cout<<"tensor operations passed\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
