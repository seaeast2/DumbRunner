#include "model/qwen3_tts/decoder.h"
#include "tensor/ops.h"
#include "runtime/session.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>

namespace {
using namespace dr;
using namespace dr::gen;
using namespace dr::gen::tts;

void require(bool ok) {
    if(!ok) throw std::runtime_error("Qwen3-TTS assertion");
}

template<class Fn>
void rejected(Fn fn) {
    try { fn(); } catch(const service::Error&) {return;}
    throw std::runtime_error("expected speech request error");
}

std::string repeat(int count) {
    std::string s;
    for(int i=0;i<count;++i) s+="한";
    return s;
}

void text_cases() {
    for(int n:{419,420,421,841}) {
        auto text=repeat(n);
        auto parts=phrases(text);
        require(parts.size()==size_t(n+419)/420 && parts.front()==repeat(std::min(n,420)));
        std::string joined;
        for(auto& part:parts) joined+=part;
        require(joined==text);
    }
    auto parts=phrases(repeat(419)+"🚉다");
    require(parts.size()==2 && parts[0]==repeat(419)+"🚉" && parts[1]=="다");
    parts=phrases("  출발. \t"+repeat(300)+" "+repeat(200)+" ");
    require(parts.size()==3 && parts[0]=="  출발." && parts[1]==repeat(300) && parts[2]==repeat(200)+" ");
    parts=phrases(repeat(419)+"！"+repeat(5));
    require(parts.size()==2 && parts[1]==repeat(5));
    rejected([] { phrases(""); });
    rejected([] { phrases("\t　"); });
    rejected([] { phrases("\xf0\x9f"); });
    Json voice={{"speaker","Sohee"},{"manner","천천히"}};
    Json f={{"voice",voice},{"emotion","기쁨"},{"intensity",0},{"instruction","차분하게."}};
    require(speech_instruction(f)=="천천히 차분하게. 감정 기쁨, 강도 0/5.");
    f["intensity"]=5;
    require(speech_instruction(f).ends_with("5/5."));
    f["intensity"]=6;
    rejected([&] {speech_instruction(f);});
    f["intensity"]=1;
    f["voice"]["modelRevision"]="other";
    rejected([&] {speech_instruction(f);});
    f["voice"]="Unknown";
    rejected([&] {speech_instruction(f);});
    require(speech_instruction({{"voice","Sohee"},{"instructions","  부드럽게 "}})=="부드럽게");
}

void operations() {
    Progress progress;
    tensor::configure(tensor::Device::Cpu,2);
    Vec y=convolution({1,2,3},Vec{1,10},Vec{2},1,2,2,1,progress);
    require(y==Vec{12,22,33});
    y=convolution({1,2,3},Vec{1,10,100,1000},Vec{2},1,4,1,2,progress);
    require(y==Vec{3,12,104,1022,205,2032});
    y=convolution({1,2,3,4},Vec{1,2,3,4},Vec{1,0},2,1,1,1,progress);
    require(y==Vec{6,11,12,25});
    progress.cancel=true;
    rejected([&]{convolution({1},Vec{2},Vec{1},1,1,1,1,progress);});

    for(int rows:{1,2,3,4}) for(int in:{16,17}) {
        int out=21;
        std::vector<uint16_t> raw(in*out);
        Vec w(raw.size()),x(in*rows),bias(out),want(rows*out),got(rows*out);
        for(size_t i=0;i<w.size();++i) {
            float v=float(int(i%37)-18)/19.f;
            raw[i]=uint16_t(std::bit_cast<uint32_t>(v)>>16);
            w[i]=std::bit_cast<float>(uint32_t(raw[i])<<16);
        }
        for(size_t i=0;i<x.size();++i) x[i]=float(i)/40.f;
        for(int i=0;i<out;++i) bias[i]=float(i)*.15f;
        tensor::configure(tensor::Device::Scalar,1);
        tensor::linear(x.data(),w.data(),bias.data(),want.data(),rows,in,out);
        tensor::configure(tensor::Device::Cpu,3);
        tensor::linear_bf16(x.data(),reinterpret_cast<const std::byte*>(raw.data()),bias.data(),got.data(),rows,in,out);
        require(tensor::counters().cpu_linear==1);
        for(size_t i=0;i<got.size();++i)
            require(std::abs(got[i]-want[i])<=1e-5f+1e-4f*std::abs(want[i]));
    }
}

#ifdef DR_CUDA
void cuda_cache() {
    if(device_info().starts_with("CUDA unavailable")) return;
    // Actual Code Predictor projection shape and two-token prefill.
    constexpr int in=2048,out=1024;
    std::vector<uint16_t> w(in*out);
    Vec x(2*in),y(2*out),bias(out),ref(2*out);
    for(size_t i=0;i<w.size();++i) {
        auto v=float(int(i%83)-41)/128.f;
        w[i]=uint16_t(std::bit_cast<uint32_t>(v)>>16);
    }
    for(size_t i=0;i<x.size();++i) x[i]=float(int(i%71)-35)/64.f;
    for(int i=0;i<out;++i) bias[i]=float(i%9)/32.f;
    auto multiply=[&](int n,float* dst) {
        tensor::linear_bf16(x.data(),reinterpret_cast<const std::byte*>(w.data()),bias.data(),dst,n,in,out);
    };
    tensor::configure(tensor::Device::Scalar,1);
    multiply(2,ref.data());
    for(int iteration=0;iteration<2;++iteration) {
        tensor::configure(tensor::Device::Cuda,2);
        tensor::Workspace workspace([]{});
        tensor::Bf16Cache cache(2*w.size());
        multiply(2,y.data());
        require(y==ref);
        auto before=tensor::counters();
        multiply(1,y.data());
        require(y==ref);
        auto after=tensor::counters();
        require(after.gpu_linear==2 && after.allocations==1 && after.h2d-before.h2d==4*in);
        require(after.d2h-before.d2h==4*out && after.peak_workspace>=2*w.size());
    }
    tensor::configure(tensor::Device::Auto,2,SIZE_MAX);
    tensor::Bf16Cache cache(2*w.size());
    multiply(1,y.data());
    require(tensor::counters().cpu_linear==1 && tensor::counters().allocations==0);
}
#endif

Json metrics(const std::filesystem::path& path,const Vec& actual) {
    require(std::filesystem::file_size(path)==actual.size()*sizeof(float));
    std::ifstream input(path,std::ios::binary);
    Vec reference(actual.size());
    require(bool(input.read(reinterpret_cast<char*>(reference.data()),reference.size()*sizeof(float))));
    double peak=0,error=0,base=0;
    int first=-1;
    for(size_t i=0;i<actual.size();++i) {
        double expected=reference[i];
        double diff=std::abs(double(actual[i])-expected);
        require(std::isfinite(diff));
        if(first<0 && diff>1e-5+1e-4*std::abs(expected)) first=int(i);
        peak=std::max(peak,diff);
        error+=diff*diff;
        base+=expected*expected;
    }
    require(base>0);
    return {{"max_abs",peak},{"relative_l2",std::sqrt(error/base)},{"first_outside_unit_tolerance",first}};
}

void compare(const std::filesystem::path& root,const std::filesystem::path& reference) {
    auto read=[](const std::filesystem::path& path){return Json::parse(std::ifstream(path,std::ios::binary));};
    auto data=read(reference/"reference.json");
    require(data.at("revision")=="0c0e3051f131929182e2c023b9537f8b1c68adfe");
    auto codes=data.at("codes").get<std::vector<Frame>>();
    require(codes.size()>=2 && codes.size()<=8192);
    Progress p;
    tensor::configure(tensor::Device::Auto,4);
    auto scores=prefix_scores(root,data.at("fields"),std::span<const Frame>(codes.data(),2),p);
    Json report;
    report["scores"]=metrics(reference/"scores.f32",scores);
    Weights codec(root/"speech_tokenizer"/"model.safetensors");
    auto wave=decode(codec,read(root/"speech_tokenizer"/"config.json"),codes,p);
    for(float& v:wave) v=std::clamp(v,-1.f,1.f);
    report["wave"]=metrics(reference/"wave.f32",wave);
    std::cout<<report.dump()<<"\n";
    if(data.at("dtype")=="float32") {
        require(report["scores"]["relative_l2"].get<double>()<1e-3);
        require(report["wave"]["relative_l2"].get<double>()<1e-3);
    }
}
}

int main(int argc,char** argv) {
    try {
        text_cases();
        operations();
#ifdef DR_CUDA
        cuda_cache();
#endif
        if(argc>1) {
            auto bpe=tokenizer(argv[1]);
            std::string sentence="비가 그쳤어요. 이제 출발합니다.";
            auto ids=bpe.encode(sentence,false);
            require(bpe.decode(ids)==sentence);
            std::cout<<Json(ids).dump()<<"\n";
        }
        if(argc>2) compare(argv[1],argv[2]);
        std::cout<<"Qwen3-TTS checks passed\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
