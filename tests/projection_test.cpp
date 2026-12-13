#include "compiler/projection.h"
#include "model/skyreels/pipeline.h"
#include "tensor/ops.h"
#include <cfenv>
#include <charconv>
#include <cmath>
#include <chrono>
#include <iostream>
#include <windows.h>
#include <bcrypt.h>

namespace {
using namespace dr;
using namespace dr::gen::sky;
using service::Clock;
using service::elapsed;

string sha256(const void* data,size_t bytes) {
    unsigned char digest[32];
    require(bytes<=ULONG_MAX && BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,
            static_cast<PUCHAR>(const_cast<void*>(data)),ULONG(bytes),digest,32)>=0,"projection digest");
    string result;
    for(auto b:digest) {
        constexpr char hex[]="0123456789abcdef";
        result+=hex[b>>4];
        result+=hex[b&15];
    }
    return result;
}
string hash_f32(Data x) {return sha256(x.data(),x.size_bytes());}

// CPU reference for compress / expand in backends/cuda/sky.cu. A projection
// has one symmetric scale per output channel. Bias and activations stay FP32.
struct Packed {
    int out,in;
    std::vector<int8_t> values;
    Vec scales;
    Packed(int channels,int columns,Data w):out(channels),in(columns) {
        require(out>0 && in>0 && w.size()==size_t(out)*in,"invalid projection matrix");
        require(std::fegetround()==FE_TONEAREST,"INT8 conversion needs round-to-nearest-even");
        values.resize(w.size());
        scales.resize(out);
        for(int j=0;j<out;++j) {
            const size_t start=size_t(j)*in;
            auto row=w.subspan(start,in);
            float peak=0;
            for(float v:row) {
                if(!std::isfinite(v)) throw std::runtime_error("nonfinite projection weight");
                peak=std::max(peak,std::abs(v));
            }
            const float scale=peak>0?peak/127.f:1.f;
            require(scale>0,"INT8 scale underflow");
            scales[j]=scale;
            for(int k=0;k<in;++k)
                values[start+k]=int8_t(std::nearbyint(std::clamp(row[k]/scale,-127.f,127.f)));
        }
    }
    void expand(Vec& w) const {
        require(w.size()==values.size(),"invalid expansion workspace");
        for(int j=0;j<out;++j) {
            const size_t start=size_t(j)*in;
            for(int k=0;k<in;++k) w[start+k]=float(values[start+k])*scales[j];
        }
    }
};

void unit_int8() {
    Vec weights{127,-127,.5f,1.5f,2.5f,-.5f,-1.5f,-2.5f,
                0,0,0,0,0,0,0,0,
                0,0,0,0,0,0,63.5f,-63.5f};
    Packed packed(3,8,weights);
    require(packed.scales==Vec{1,1,.5f} && packed.values==std::vector<int8_t>{
            127,-127,0,2,2,0,-2,-2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,127,-127},
            "INT8 ties, sign or scale");
    Vec restored(weights.size());
    packed.expand(restored);
    for(size_t i=0;i<weights.size();++i)
        require(std::abs(restored[i]-weights[i])<=.5f*packed.scales[i/8],"INT8 recovery");
    tensor::configure(tensor::Device::Cpu,1);
    Vec x{1,2,0,0,0,0,3,1},bias{.5f,2,-.5f},y(3);
    tensor::linear(x.data(),restored.data(),bias.data(),y.data(),1,8,3);
    require(y==Vec{-134.5f,2,126.5f},"INT8 projection");
    for(float invalid:{INFINITY,NAN}) {
        weights[9]=invalid;
        try {Packed malformed(3,8,weights);}
        catch(const std::runtime_error&) {continue;}
        throw std::runtime_error("nonfinite INT8 input accepted");
    }
}

struct Options {
    Path root,input;
    int block=0,rows=13,threads=4,repeats=5;
    Options(int argc,char** argv) {
        require(string(argv[1])=="--int8","expected --int8");
        for(int i=2;i<argc;i+=2) {
            require(i+1<argc,"missing option value");
            string key=argv[i],value=argv[i+1];
            auto number=[&](int lo,int hi) {
                int n=0;
                const auto end=value.data()+value.size();
                auto [ptr,ec]=std::from_chars(value.data(),end,n);
                require(ec==std::errc{} && ptr==end && n>=lo && n<=hi,"invalid "+key);
                return n;
            };
            if(key=="--root") root=Path(std::u8string(value.begin(),value.end()));
            else if(key=="--input") input=Path(std::u8string(value.begin(),value.end()));
            else if(key=="--block") block=number(0,29);
            else if(key=="--rows") rows=number(1,1024);
            else if(key=="--threads") threads=number(1,64);
            else if(key=="--repeats") repeats=number(1,100);
            else require(false,"unknown INT8 option");
        }
        require(argc==2 || !root.empty(),"--int8 benchmark requires --root");
    }
};

Json comparison(Data ref,Data got) {
    require(!ref.empty() && ref.size()==got.size(),"projection comparison shape");
    double peak=0,square=0,norm=0;
    size_t misses=0,first=0;
    for(size_t i=0;i<ref.size();++i) {
        const double value=ref[i],diff=std::abs(double(got[i])-value);
        if(!std::isfinite(diff)) throw std::runtime_error("nonfinite projection result");
        peak=std::max(peak,diff);
        square+=diff*diff;
        norm+=value*value;
        if(diff>1e-5+1e-4*std::abs(value)) {
            if(!misses) first=i;
            ++misses;
        }
    }
    double relative=std::sqrt(square)/std::max(std::sqrt(norm),1e-12);
    return {{"max_abs",peak},{"relative_l2",relative},{"exceedances",misses},
            {"first_excess",misses?Json(first):Json(nullptr)},{"within_relative_l2",relative<=.001},
            {"fp32_sha256",hash_f32(ref)},{"restored_sha256",hash_f32(got)}};
}

Json measure(int repeats,auto&& fn) {
    auto call=[&] {
        auto t=Clock::now();
        fn();
        return elapsed(t);
    };
    const double cold=call();
    for(int i=0;i<2;++i) call();
    std::vector<double> samples;
    for(int i=0;i<repeats;++i) samples.push_back(call());
    std::sort(samples.begin(),samples.end());
    return {{"cold_ms",cold},{"min_ms",samples.front()},{"max_ms",samples.back()},
            {"median_ms",.5*(samples[repeats/2]+samples[(repeats-1)/2])}};
}

struct Projection {
    string name;
    Data w,b;
    int in,out;
    Projection(const Weights& model,string key,int columns,int channels)
        :name(std::move(key)),w(model.get(name+".weight",{uint64_t(channels),uint64_t(columns)})),
         b(model.get(name+".bias",{uint64_t(channels)})),in(columns),out(channels) {}
    void apply(Data x,Data matrix,Vec& y,int rows) const {
        require(x.size()==size_t(rows)*in && y.size()==size_t(rows)*out && matrix.size()==w.size(),
                "FFN projection shape");
        tensor::linear(x.data(),matrix.data(),b.data(),y.data(),rows,in,out);
    }

    Packed evaluate(const Options& opt,Data x,Vec& reference,Vec& scratch,Json& report) const {
        auto& row=report["projections"][name];
        auto start=Clock::now();
        Packed packed(out,in,w);
        row["pack_ms"]=elapsed(start);
        row["shape"]={out,in};
        row["fp32_bytes"]=w.size_bytes();
        row["packed_bytes"]=packed.values.size()+packed.scales.size()*sizeof(float);
        row["bias_sha256"]=hash_f32(b);
        row["codes_sha256"]=sha256(packed.values.data(),packed.values.size());
        row["scales_sha256"]=hash_f32(packed.scales);
        row["scales"]=packed.scales;
        row["input_sha256"]=hash_f32(x);
        row["fp32"]=measure(opt.repeats,[&]{apply(x,w,reference,opt.rows);});
        row["expand"]=measure(opt.repeats,[&]{packed.expand(scratch);});
        row["weights"]=comparison(w,scratch);
        Vec y(reference.size());
        row["expanded_fp32"]=measure(opt.repeats,[&]{apply(x,scratch,y,opt.rows);});
        row["output"]=comparison(reference,y);
        return packed;
    }
};

void benchmark_int8(const Options& opt) {
    constexpr int width=1536,hidden=8960;
    tensor::configure(tensor::Device::Cpu,opt.threads);
    Json report={{"device","cpu"},{"avx2",cpu::has_avx2() && cpu::features().fma},
        {"threads",opt.threads},{"block",opt.block},{"rows",opt.rows},{"warmups",2},{"repeats",opt.repeats},
        {"converter","sky-ffn-symmetric-int8-v1"},{"storage","INT8"},{"accumulation","FP32"},
        {"source","FP32 little-endian"},{"layout","row-major [out,in]"},
        {"scale","FP32 per output, absmax/127 or 1 for a zero row"},
        {"rounding","nearest-even, clamped to [-127,127]"}};
    service::VerifiedFiles locks;
    auto start=Clock::now();
    const Path manifest_path="configs/manifests/skyreels-i2v.json";
    report["manifest_sha256"]=service::file_digest(manifest_path,locks,{});
    auto manifest=read(manifest_path);
    require(manifest.at("revision")=="2ebddae5eaa54f0902c00656b5f705d9aa8c47f4" &&
            manifest.at("precision")=="fp32","expected pinned SkyReels revision");
    report["revision"]=manifest.at("revision");
    for(auto& file:manifest.at("files")) {
        auto name=file.at("path").get<string>();
        if(!name.starts_with("transformer/")) continue;
        auto digest=service::file_digest(opt.root/name,locks,{});
        require(digest==file.at("sha256").get<std::string>(),"transformer checksum mismatch");
        report["source_files"][name]=digest;
    }
    report["verification_ms"]=elapsed(start);
    Progress p;
    start=Clock::now();
    Weights model(opt.root/"transformer/diffusion_pytorch_model.safetensors.index.json",p);
    const string prefix="blocks."+to_string(opt.block)+".ffn.net.";
    Projection up(model,prefix+"0.proj",width,hidden),down(model,prefix+"2",hidden,width);
    report["map_ms"]=elapsed(start);
    Vec x(size_t(opt.rows)*width);
    if(opt.input.empty()) {
        x=noise(x.size(),42);
        report["input"]="synthetic Gaussian seed 42";
    } else {
        std::ifstream stream(opt.input,std::ios::binary);
        require(stream && std::filesystem::file_size(opt.input)==x.size()*4,"FP32 input size");
        stream.read(reinterpret_cast<char*>(x.data()),std::streamsize(x.size()*4));
        require(stream && std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);}),
                "invalid FFN input");
        report["input"]="raw FP32 [rows,1536]";
    }
    // Isolate the two projections with identical inputs. Test error
    // propagation separately by expanding both matrices around the GELU.
    Vec scratch(size_t(width)*hidden),middle(size_t(opt.rows)*hidden),ref(x.size()),result(x.size());
    report["expansion_workspace_bytes"]=scratch.size()*sizeof(float);
    auto a=up.evaluate(opt,x,middle,scratch,report);
    gelu(middle,true);
    auto b=down.evaluate(opt,middle,ref,scratch,report);
    report["ffn"]["fp32"]=measure(opt.repeats,[&]{
        up.apply(x,up.w,middle,opt.rows);
        gelu(middle,true);
        down.apply(middle,down.w,ref,opt.rows);
    });
    report["ffn"]["int8_with_expansion"]=measure(opt.repeats,[&]{
        a.expand(scratch);
        up.apply(x,scratch,middle,opt.rows);
        gelu(middle,true);
        b.expand(scratch);
        down.apply(middle,scratch,result,opt.rows);
    });
    report["ffn"]["output"]=comparison(ref,result);
    std::cout<<report.dump()<<'\n';
}
}

int main(int argc,char** argv) try {
    using namespace dr;
    unit_int8();
    if(argc>1) {
        Options opt(argc,argv);
        if(!opt.root.empty()) benchmark_int8(opt);
        return 0;
    }
    constexpr int m=6144,k=2048;
    auto ir=compiler::lower_projection({m,k,k},4);
    auto npu=compiler::Npu{};
    npu.sram=ir.sram-1;
    try {
        compiler::lower_projection(ir.op,4,npu);
        return 2;
    } catch(const std::invalid_argument&) {}
    std::vector<uint16_t> w(m*k);
    std::vector<float> x(k),ref(m),y(m);
    for(int i=0;i<k;++i) x[i]=float(i%37-18)/32;
    for(int i=0;i<m*k;++i) w[i]=uint16_t(std::bit_cast<uint32_t>(float(i%71-35)/1024)>>16);
    auto run=[&](const char* name,auto fn) {
        std::fill(y.begin(),y.end(),NAN);
        auto t=std::chrono::steady_clock::now();
        fn();
        auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        for(int j=0;j<m;++j)
            if(!(std::abs(y[j]-ref[j])<=1e-5f+1e-4f*std::abs(ref[j]))) throw std::runtime_error(name);
        std::cout<<name<<" ms="<<ms<<"\n";
    };
    auto project=[&](tensor::Device d) {
        tensor::configure(d,1);
        tensor::linear_bf16(x.data(),reinterpret_cast<const std::byte*>(w.data()),nullptr,y.data(),1,k,m);
    };
    run("scalar",[&]{project(tensor::Device::Scalar);ref=y;});
    if(cpu::has_avx2() && cpu::features().fma) {
        run("avx2",[&]{project(tensor::Device::Cpu);});
        run("generated",[&]{compiler::generated_projection(w.data(),x.data(),y.data(),m,k);});
    }
    run("simulator",[&]{compiler::simulate(ir,w.data(),x.data(),y.data());});
    std::cout<<"sram="<<ir.sram<<" dma="<<ir.dma<<"\n";
#ifdef DR_CUDA
    run("cuda_with_transfer",[&]{project(tensor::Device::Cuda);});
#endif
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
