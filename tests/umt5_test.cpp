#include "model/skyreels/umt5.h"
#include "backends/cpu/cpu.h"
#include "runtime/session.h"
#include <charconv>
#include <iostream>
#include <windows.h>

using namespace dr;
using namespace dr::gen::sky;
namespace {
using tensor::Device;
using service::Clock;
using service::elapsed;

void unit_tests() {
    Progress p;
    tensor::configure(Device::Cpu,2);
    for(int rows:{1,2,3,4,13,14,31,32,33,128,512}) {
        for(int in:{64,71}) {
            constexpr int out=37;
            auto x=noise(size_t(rows+1)*in+((rows+1)*in%2),42);
            auto w=noise(in*out+in%2,43);
            Vec ref(size_t(rows+1)*out),actual(ref.size());
            tensor::linear(x.data(),w.data(),nullptr,ref.data(),rows,in,out);
            tensor::linear(x.data()+rows*in,w.data(),nullptr,ref.data()+rows*out,1,in,out);
            tensor::linear_with_single(x.data(),w.data(),actual.data(),rows+1,in,out);
            require(ref==actual,"packing changed an independent projection");
        }
    }
    // Two independent heads and a deliberately enormous final value. Equal
    // content scores leave the relative bucket in control of the first head.
    Vec q(6),k(6),v{3,4,9,10,4400,-3300},bias(64);
    bias[2*bucket(1)]=std::log(3.f);
    auto a=umt5_detail::attention(q,k,v,bias,2,1,2,p);
    require(a.size()==6 && std::abs(a[0]-7.5f)<1e-5f && a[1]==7.f && a[2]==6 && a[3]==7,
            "UMT5 relative position");
    require(a[4]==4400 && a[5]==-3300,"blank attention received prompt values");
    v[4]=v[5]=0;
    auto b=umt5_detail::attention(q,k,v,bias,2,1,2,p);
    require(std::equal(a.begin(),a.begin()+4,b.begin()),"prompt received blank values");
    auto split=umt5_detail::attention(Data(q).first(4),Data(k).first(4),Data(v).first(4),bias,2,1,2,p);
    require(std::equal(split.begin(),split.end(),b.begin()),"joined attention changed prompt");
    p.cancel=true;
    bool cancelled=false;
    try {umt5_detail::attention(q,k,v,bias,2,1,2,p);}
    catch(const service::Error&) {cancelled=true;}
    require(cancelled,"UMT5 cancellation");

    clear_blank_cache();
    umt5_detail::BlankKey key{"test","revision","cpu",true,true};
    auto& cache=umt5_detail::blank;
    uint64_t ticket=0;
    require(cache.lookup(key,ticket).empty() && cache.commit(key,ticket,a),"blank miss");
    auto copy=cache.lookup(key,ticket);
    copy[0]=-8;
    require(cache.lookup(key,ticket)==a,"blank storage must not alias a request");
    for(int i=0;i<5;++i) {
        auto other=key;
        if(i==0) other.identity="changed";
        if(i==1) other.device="cuda";
        if(i==2) other.root="replacement";
        if(i==3) other.joined=false;
        if(i==4) other.packed=false;
        require(cache.lookup(other,ticket).empty(),"stale blank encoding");
    }
    clear_blank_cache();
    require(!cache.commit(key,ticket,a) && cache.lookup(key,ticket).empty(),"expired validation lease");
    {
        TextOptionsScope active({true,true,"test","cpu"});
        require(umt5_detail::options.joined,"text options");
    }
    require(!umt5_detail::options.cache_blank,"text scope leak");
}

Json difference(Data ref,Data actual) {
    require(ref.size()==actual.size() && !ref.empty(),"comparison shape");
    double peak=0,square=0,base=0;
    int first=-1;
    for(size_t i=0;i<ref.size();++i) {
        double v=ref[i],d=std::abs(double(actual[i])-v);
        require(std::isfinite(d),"non-finite UMT5 value");
        if(first==-1 && d>1e-5+1e-4*std::abs(v)) first=int(i);
        peak=std::max(d,peak);
        square+=d*d;
        base+=v*v;
    }
    return {{"max_abs",peak},{"relative_l2",std::sqrt(square/std::max(base,1e-30))},
            {"first_outside_unit_tolerance",first}};
}

struct Args {
    Path root;
    string device="all",projection="q";
    int repeats=5,rows=0;
    bool benchmark=false,compare=false;
};

Args parse(int argc,char** argv) {
    Args args;
    for(int i=1;i<argc;++i) {
        string arg=argv[i];
        if(arg=="--benchmark") args.benchmark=true;
        else if(arg=="--compare") args.compare=true;
        else {
            require(i+1<argc,"missing argument");
            string value=argv[++i];
            auto integer=[&] {
                int n=0;
                auto end=value.data()+value.size();
                auto [stop,ec]=std::from_chars(value.data(),end,n);
                require(ec==std::errc{} && stop==end && n>0,"invalid integer");
                return n;
            };
            if(arg=="--device") args.device=value;
            else if(arg=="--projection") args.projection=value;
            else if(arg=="--root") args.root=Path(std::u8string(value.begin(),value.end()));
            else if(arg=="--rows") args.rows=integer();
            else if(arg=="--repeats") args.repeats=integer();
            else require(false,"unknown UMT5 option");
        }
    }
    require(args.benchmark!=args.compare,"choose --benchmark or --compare");
    require(!args.compare || !args.root.empty(),"--compare requires --root");
    require(args.device=="cpu" || args.device=="cuda" || args.device=="auto" || args.device=="all","device");
    require(args.projection=="q" || args.projection=="wi" || args.projection=="wo","projection");
    require(args.repeats>0 && args.repeats<=100 && args.rows>=0 && args.rows<=512,"measurement limits");
    return args;
}

// Map a single deterministic matrix for the optional checkpoint-free benchmark.
// Creation time is separate from the cold GPU upload and per-call measurements.
struct TestFile {
    Path path;
    ~TestFile() {
        if(!path.empty()) {std::error_code ec;std::filesystem::remove(path,ec);}
    }
    void create(const string& name,int in,int out) {
        wchar_t temp[MAX_PATH];
        require(GetTempFileNameW(std::filesystem::temp_directory_path().c_str(),L"drt",0,temp)!=0,
                "create temporary benchmark matrix");
        path=temp;
        std::ofstream stream(path,std::ios::binary);
        auto header=Json{{name,{{"dtype","F32"},{"shape",{out,in}},{"data_offsets",{0,4ull*in*out}}}}}.dump();
        while(header.size()%8) header+=' ';
        uint64_t n=header.size();
        stream.write(reinterpret_cast<const char*>(&n),sizeof(n));
        stream<<header;
        Vec row(in);
        for(int j=0;j<out;++j) {
            for(int i=0;i<in;++i) row[i]=float((i*17+j*43)%127-63)/4096;
            stream.write(reinterpret_cast<const char*>(row.data()),std::streamsize(row.size()*sizeof(float)));
        }
        stream.close();
        require(bool(stream),"write benchmark matrix");
    }
};

void benchmark(const Args& args) {
    const int in=args.projection=="wo"?10240:4096;
    const int out=args.projection=="wi"?10240:4096;
    const string name="encoder.block.0.layer."+string(args.projection=="q"?"0.SelfAttention.q":
                      args.projection=="wi"?"1.DenseReluDense.wi_0":"1.DenseReluDense.wo")+".weight";
    TestFile temporary;
    if(args.root.empty()) temporary.create(name,in,out);
    Progress p;
    Weights weights(args.root.empty()?temporary.path:args.root/"text_encoder/model.safetensors.index.json",p);
    auto matrix=weights.get(name,{uint64_t(out),uint64_t(in)});
    bool gpu=args.device=="cuda" || (args.device=="all" && !device_info().starts_with("CUDA unavailable")
                                                          && !device_info().starts_with("CPU build"));
    Json report={{"projection",args.projection},{"in",in},{"out",out},{"synthetic",args.root.empty()},
                 {"cpu_avx2",cpu::has_avx2() && cpu::features().fma},{"repeats",args.repeats},{"warmups",2}};
    for(int rows:args.rows?std::vector<int>{args.rows}:std::vector<int>{1,13,14,31,32,33,128,512}) {
        Vec x(size_t(rows)*in),ref;
        for(size_t i=0;i<x.size();++i) x[i]=float(int(i%97)-48)/64;
        auto run=[&](Device device,const char* label,bool resident,int pair=0) {
            tensor::configure(device,4);
            Vec y(size_t(rows)*out);
            Json row={{"rows",rows},{"path",label}};
            {
                auto start=Clock::now();
                tensor::Workspace ws([&]{p.check();});
                tensor::WeightCache cache(weights.weights,resident?matrix.size_bytes():0);
                auto call=[&] {
                    if(pair==1) {
                        tensor::linear(x.data(),matrix.data(),nullptr,y.data(),rows-1,in,out);
                        tensor::linear(x.data()+(rows-1)*in,matrix.data(),nullptr,y.data()+(rows-1)*out,1,in,out);
                    } else if(pair==2) {
                        tensor::linear_with_single(x.data(),matrix.data(),y.data(),rows,in,out);
                    } else tensor::linear(x.data(),matrix.data(),nullptr,y.data(),rows,in,out);
                };
                call();
                row["cold_ms"]=elapsed(start);
                row["cold_h2d"]=tensor::counters().h2d;
                for(int i=0;i<2;++i) call();
                auto before=tensor::counters();
                std::vector<double> times;
                for(int i=0;i<args.repeats;++i) {
                    start=Clock::now();
                    call();
                    times.push_back(elapsed(start));
                }
                auto after=tensor::counters();
                std::sort(times.begin(),times.end());
                row["min_ms"]=times.front();
                row["max_ms"]=times.back();
                row["median_ms"]=(times[times.size()/2]+times[(times.size()-1)/2])*.5;
                row["metrics"]=tensor::stats_json(before,after);
                if(resident) row["resident_hit"]=after.cache_hits>before.cache_hits;
            }
            require(tensor::counters().live==0,"projection cache lifetime");
            if(ref.empty()) {
                require(std::all_of(y.begin(),y.end(),[](float v){return std::isfinite(v);}),"invalid benchmark");
                ref=std::move(y);
            } else row["vs_first_path"]=difference(ref,y);
            report["measurements"].push_back(std::move(row));
        };
        if(args.device=="all" || args.device=="cpu") {
            run(Device::Cpu,"cpu",false);
            if(rows==14) {
                run(Device::Cpu,"cpu_separate_13_1",false,1);
                run(Device::Cpu,"cpu_joined_13_1",false,2);
            }
        }
        if(args.device=="auto") run(Device::Auto,"auto",false);
        if(gpu) {
            run(Device::Cuda,"cuda_transfer",false);
            run(Device::Cuda,"cuda_resident",true);
        }
    }
    std::cout<<report.dump()<<'\n';
}

void compare(const Args& args) {
    // Hold the verified files through every mapping and invalidate the fixed
    // blank before closing them, even if a comparison throws.
    service::VerifiedFiles files;
    struct Reset { ~Reset(){clear_blank_cache();} } reset;
    auto manifest=read("configs/manifests/skyreels-i2v.json");
    for(auto& f:manifest.at("files")) {
        auto path=f.at("path").get<string>();
        if(path.starts_with("text_encoder/") || path.starts_with("tokenizer/"))
            require(service::file_digest(args.root/path,files,{})==f.at("sha256").get<string>(),"UMT5 checksum");
    }
    auto selected=args.device=="all"?string("auto"):args.device;
    Device device=selected=="cpu"?Device::Cpu:selected=="cuda"?Device::Cuda:Device::Auto;
    Json report;
    auto run=[&](const char* mode,bool joined,bool cache) {
        tensor::configure(device,4);
        Progress p;
        TextOptionsScope options({joined,cache,manifest.dump(),selected});
        Conditions c;
        auto start=Clock::now();
        auto& row=report[mode];
        {
            tensor::Workspace workspace([&]{p.check();});
            tensor::ProfileScope profile("umt5");
            encode_text(args.root,"The train slowly moves to the right. Fixed camera.",c,p,row);
        }
        row["elapsed_ms"]=elapsed(start);
        row["metrics"]=tensor::stats_json();
        require(tensor::counters().live==0,"leaked UMT5 workspace");
        require(c.text.size()==512*4096 && c.blank.size()==c.text.size(),"padding shape");
        require(row.at("prompt_tokens")==13 && std::all_of(c.text.begin()+13*4096,c.text.end(),
            [](float v){return v==0;}) && std::all_of(c.blank.begin()+4096,c.blank.end(),
            [](float v){return v==0;}),"padding content");
        return c;
    };
    clear_blank_cache();
    auto base=run("separate",false,false);
    auto joined=run("joined",true,true);
    auto reused=run("reused",true,true);
    report["prompt"]=difference(base.text,joined.text);
    report["blank"]=difference(base.blank,joined.blank);
    report["cache_prompt"]=difference(joined.text,reused.text);
    report["cache_blank"]=difference(joined.blank,reused.blank);
    std::cout<<report.dump()<<'\n';
    for(auto name:{"prompt","blank","cache_prompt","cache_blank"})
        require(report[name]["relative_l2"].get<double>()<=1e-3,"UMT5 encoding diverged");
    require(report["reused"]["umt5"]["blank_cache_hit"]==true && joined.blank==reused.blank,
            "blank was not reused");
}
}

int main(int argc,char** argv) {
    try {
        unit_tests();
        if(argc>1) {
            auto args=parse(argc,argv);
            if(args.benchmark) benchmark(args);
            else compare(args);
        }
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
