#pragma once
#include "model/skyreels/pipeline.h"
#include "model/skyreels/umt5.h"
#include "media/media.h"
#include "service/synthesis.h"
#include <windows.h>
#include <bcrypt.h>
#include <charconv>
#include <iostream>
#include <set>

// Native, offline replay of the production network. Only this test target
// knows about fixture tensors or file outputs for intermediate activations.
namespace dr::gen::sky::replay {
namespace fs=std::filesystem;
constexpr const char* revision="2ebddae5eaa54f0902c00656b5f705d9aa8c47f4";
constexpr const char* prompt="The train slowly moves to the right. Fixed camera.";

struct Options {
    string mode,size="544x544",motion=prompt;
    Path config="configs/generation.json",model,out,image,conditions,compare;
    int ms=250,seed=42;
    tensor::Device device=tensor::Device::Cpu;
    bool decode=false,matrix=false,blas=false;
    Replay run;
    Options(int argc,char** argv) {
        std::set<string> seen;
        for(int i=1;i<argc;++i) {
            string key=argv[i];
            require(seen.insert(key).second,"duplicate replay option");
            auto take=[&] {require(i+1<argc,"missing option value");return string(argv[++i]);};
            auto integer=[&](int limit) {
                auto arg=take();
                int n=-1;
                auto end=arg.data()+arg.size();
                auto [stop,err]=std::from_chars(arg.data(),end,n);
                require(stop==end && err==std::errc{} && n>=0 && n<=limit,"invalid number for "+key);
                return n;
            };
            if(key=="--replay") mode=take();
            else if(key=="--config") config=take();
            else if(key=="--model") model=take();
            else if(key=="--out") out=take();
            else if(key=="--image") image=take();
            else if(key=="--conditions") conditions=take();
            else if(key=="--compare") compare=take();
            else if(key=="--prompt") motion=take();
            else if(key=="--size") size=take();
            else if(key=="--duration-ms") ms=integer(4000);
            else if(key=="--seed") seed=integer(INT_MAX);
            else if(key=="--kv-blocks") run.kv_blocks=integer(30);
            else if(key=="--ffn-bits") run.ffn_bits=integer(32);
            else if(key=="--path") run.path=take();
            else if(key=="--auto") device=tensor::Device::Auto;
            else if(key=="--cuda") device=tensor::Device::Cuda;
            else if(key=="--warmup") run.warmup=integer(100);
            else if(key=="--repeat") run.repeats=integer(100);
            else if(key=="--single") continue;
            else if(key=="--all-steps") run.all_steps=true;
            else if(key=="--decode") decode=true;
            else if(key=="--matrix") matrix=true;
            else if(key=="--with-cublas") blas=true;
            else require(false,"unknown replay option: "+key);
        }
        require(mode=="block" || mode=="step" || mode=="full" || mode=="prepare",
                "--replay block|step|full|prepare required");
        require(!out.empty() && !fs::exists(out),"use --out with a new output directory");
        require(!(seen.contains("--auto") && seen.contains("--cuda")),"select only one device");
        require(image.empty() || conditions.empty(),"choose either --image or --conditions");
        require(mode!="prepare" || (!image.empty() && compare.empty()),"prepare requires --image");
        require(!seen.contains("--prompt") || !image.empty(),"--prompt requires --image");
        require(run.ffn_bits==32 || (mode!="prepare" && (run.ffn_bits==16 || run.ffn_bits==8)),
                "--ffn-bits requires 32, 16 or 8");
        require(size=="544x544" || size=="960x544" || size=="544x960","unsupported video size");
        require(ms>=250 && (mode=="full" || (!decode && !run.all_steps)),"invalid duration or replay mode");
        require(!seen.contains("--single") || (!seen.contains("--warmup") && !seen.contains("--repeat")),
                "--single excludes repeats");
        run.block=mode=="block";
        run.steps=mode=="full"?30:1;
        if(run.block && !seen.contains("--single")) {
            if(!seen.contains("--warmup")) run.warmup=2;
            if(!seen.contains("--repeat")) run.repeats=5;
        }
        require(!run.warmup || run.repeats,"warm-up needs a measured repetition");
        require(!blas || matrix,"--with-cublas requires --matrix");
        require(!matrix || ((run.block || mode=="step") && image.empty() && compare.empty() && run.path.empty() &&
                run.ffn_bits==32 && run.kv_blocks<0 && device!=tensor::Device::Cpu),
                "--matrix requires a CUDA block or step replay without path, KV or precision overrides");
#ifndef DR_CUDA
        require(device!=tensor::Device::Cuda,"CUDA build required");
#endif
    }
};

string digest(const Path& path) {
    service::VerifiedFiles locks;
    return service::file_digest(path,locks,{});
}
string sha(const void* data,size_t size) {
    unsigned char value[32];
    require(size<=ULONG_MAX && BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,
        static_cast<PUCHAR>(const_cast<void*>(data)),ULONG(size),value,32)>=0,"SHA256 failed");
    string result;
    for(auto byte:value) {
        constexpr char hex[]="0123456789abcdef";
        result+=hex[byte/16]; result+=hex[byte%16];
    }
    return result;
}
void write_report(const Path& out,const Json& report) {
    std::ofstream file(out/"report.json",std::ios::binary);
    file<<report.dump(2)<<'\n';
    file.close();
    require(bool(file),"cannot write replay report");
}

void save(const Path& out,const string& name,Data x,Json& files) {
    require(!x.empty() && std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);}),
            "invalid tensor "+name);
    std::ofstream file(out/(name+".f32"),std::ios::binary);
    file.write(reinterpret_cast<const char*>(x.data()),std::streamsize(x.size_bytes()));
    file.close();
    require(bool(file),"cannot write "+name);
    files[name]={{"elements",x.size()},{"sha256",sha(x.data(),x.size_bytes())}};
}
Vec load(const Path& dir,const string& name,size_t n,const Json& files) {
    const auto& info=files.at(name);
    auto file=dir/(name+".f32");
    require(info.at("elements")==n && fs::file_size(file)==n*sizeof(float),"shape mismatch "+name);
    Vec x(n);
    std::ifstream input(file,std::ios::binary);
    input.read(reinterpret_cast<char*>(x.data()),std::streamsize(n*sizeof(float)));
    require(input && sha(x.data(),n*sizeof(float))==info.at("sha256").get<string>() &&
            std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);}),"invalid tensor "+name);
    return x;
}

Json errors(Data got,Data ref) {
    require(got.size()==ref.size() && !ref.empty(),"comparison shape mismatch");
    double largest=0,err=0,norm=0;
    size_t count=0,first=0;
    for(size_t i=0;i<ref.size();++i) {
        const double a=got[i],b=ref[i],diff=std::abs(a-b);
        require(std::isfinite(diff),"nonfinite comparison");
        largest=std::max(largest,diff);
        err+=diff*diff;
        norm+=b*b;
        if(diff>1e-5+1e-4*std::abs(b)) {
            if(!count) first=i;
            ++count;
        }
    }
    auto relative=std::sqrt(err)/std::max(1e-12,std::sqrt(norm));
    return {{"max_abs",largest},{"relative_l2",relative},{"exceedances",count},
            {"first_excess",count?Json(first):Json(nullptr)},{"within_unit_tolerance",count==0},
            {"within_relative_l2",relative<=.001}};
}

void same(const Json& current,const Json& reference,std::initializer_list<const char*> keys) {
    for(const char* key:keys)
        require(current.at(key)==reference.at(key),string("replay input mismatch: ")+key);
}

Conditions inputs(const Options& args,Shape shape,Progress& p,Json& report) {
    Conditions c;
    auto latent=size_t(shape.tokens())*64;
    if(!args.conditions.empty()) {
        auto old=read(args.conditions/"report.json");
        same(report,old,{"revision","manifest_sha256","precision","latent_shape_thwc","duration_ms"});
        require(old.at("status")=="complete" && old.at("conditioning")=="image",
                "expected completed, image-conditioned preparation");
        for(auto key:{"input_sha256","prompt_sha256","padded_sha256"}) report[key]=old.at(key);
        auto& info=old.at("conditions");
        c.text=load(args.conditions,"text",512*4096,info);
        c.blank=load(args.conditions,"blank",512*4096,info);
        c.vision=load(args.conditions,"vision",257*1280,info);
        c.first=load(args.conditions,"first",latent,info);
        report["conditioning"]="image";
        report["condition_source"]="reused";
    } else if(!args.image.empty()) {
        auto size=fs::file_size(args.image);
        require(size>0 && size<=media::max_bytes,"invalid source size");
        std::ifstream file(args.image,std::ios::binary);
        Pixels bytes(static_cast<size_t>(size));
        require(bool(file.read(reinterpret_cast<char*>(bytes.data()),std::streamsize(size))),"cannot read image");
        auto decoded=media::decode(bytes);
        require(decoded.is_image && decoded.frames.size()==1,"expected one PNG or JPEG");
        auto& frame=decoded.frames.front();
        auto image=pad(frame.rgb,frame.width,frame.height,shape.width*8,shape.height*8);
        report["conditioning"]="image";
        report["condition_source"]="encoded";
        report["input_sha256"]=sha(bytes.data(),bytes.size());
        report["prompt_sha256"]=sha(args.motion.data(),args.motion.size());
        report["padded_sha256"]=sha(image.data(),image.size());
        char joined[8]{};
        size_t count=0;
        bool together=getenv_s(&count,joined,sizeof joined,"DR_SKY_JOINED")==0 &&
                      (!count || (count==2 && joined[0]=='1'));
        // Replays run in a fresh process. Do not retain any text across trials.
        TextOptionsScope options({together,false,{},{}});
        c=condition(args.model,shape,image,args.motion,p,report);
    } else {
        // Deterministic controls for the short benchmark prompt (13 valid
        // tokens and one empty-prompt token). Never report as image results.
        c.text=noise(13*4096,101);
        c.blank=noise(4096,102);
        c.text.resize(512*4096);
        c.blank.resize(512*4096);
        c.vision=noise(257*1280,103);
        c.first=noise(latent,104);
        report["conditioning"]="synthetic";
        report["condition_source"]="synthetic";
    }
    auto& info=report["conditions"];
    save(args.out,"text",c.text,info);
    save(args.out,"blank",c.blank,info);
    save(args.out,"vision",c.vision,info);
    save(args.out,"first",c.first,info);
    return c;
}

void verify(Options& args,service::VerifiedFiles& locks,Json& report) {
    auto hash=[&](const Path& path) {return service::file_digest(path,locks,{});};
    report["config_sha256"]=hash(args.config);
    auto config=read(args.config);
    const auto& entry=config.at("generators").at("video");
    auto base=args.config.parent_path();
    const Path file=base/entry.at("manifest").get<string>();
    report["manifest_sha256"]=hash(file);
    require(report["manifest_sha256"]==entry.at("manifest_sha256"),"unverified manifest");
    if(args.model.empty()) args.model=base/entry.at("path").get<string>();
    auto manifest=read(file);
    require(entry.at("revision")==revision && manifest.at("revision")==revision &&
            manifest.at("precision")=="fp32" && manifest.at("kind")=="video","wrong model profile");
    uint64_t checked=0;
    for(const auto& item:manifest.at("files")) {
        auto name=item.at("path").get<string>();
        if(name.starts_with("transformer/")) {
            if(args.mode=="prepare") continue;
        } else if(args.image.empty() && !(args.decode && name.starts_with("vae/"))) continue;
        Path relative(name);
        require(relative.is_relative() && relative.lexically_normal()==relative &&
                std::find(relative.begin(),relative.end(),"..")==relative.end(),"invalid model filename");
        auto path=args.model/relative;
        require(fs::file_size(path)==item.at("bytes") && hash(path)==item.at("sha256").get<string>(),
                "wrong component "+name);
        checked+=fs::file_size(path);
    }
    require(checked>0,"missing checkpoint manifest");
    report["verified_bytes"]=checked;
    report["threads"]=config.value("threads",4);
    report["reserve_mib"]=config.value("reserve_mib",512);
}

Json summary(const Json& runs) {
    Json stats=Json::object();
    for(const char* key:{"ms","activation_bytes","weight_bytes","h2d_bytes","d2h_bytes"}) {
        std::vector<double> values;
        for(const auto& row:runs) if(row.at("stage")=="repeat")
            values.push_back(row.at(key).get<double>());
        if(values.empty()) break;
        std::sort(values.begin(),values.end());
        auto n=values.size();
        stats[key]={{"median",(values[n/2]+values[(n-1)/2])*.5},{"min",values.front()},{"max",values.back()}};
    }
    return stats;
}

void compare(const Options& args,const Json& current,Json& result) {
    auto ref=read(args.compare/"report.json");
    require(ref.at("status")=="complete","baseline incomplete");
    same(current,ref,{"revision","manifest_sha256","precision","mode","width","height","seed",
                      "duration_ms","conditioning","conditions","latent_shape_thwc","all_steps"});
    if(current.at("conditioning")=="image") same(current,ref,{"input_sha256","prompt_sha256"});
    const auto& files=ref.at("tensors");
    bool ok=true;
    for(const auto& [key,x]:args.run.tensors) {
        const auto y=load(args.compare,key,x.size(),files);
        bool input=key=="initial" || key=="tokens" || key=="context" || key=="image_context" || key=="modulation";
        if(input) require(x==y,"block or initial input mismatch: "+key);
        auto error=errors(x,y);
        if(!error.at(args.run.block?"within_unit_tolerance":"within_relative_l2").get<bool>()) ok=false;
        result["errors"][key]=std::move(error);
    }
    result["numeric_target"]=ok;
    result["baseline_ffn_bits"]=ref.at("ffn_bits");
    result["candidate_ffn_bits"]=args.run.ffn_bits;
    result["reference_sha256"]=digest(args.compare/"report.json");
    if(args.run.block && args.run.repeats>=5 && args.run.warmup>=2 && ref.value("repeats",0)>=5 &&
       ref.value("warmup",0)>=2 && current.at("device")==ref.at("device") &&
       current.at("profiling")==ref.at("profiling")) {
        auto reduction=[&](const char* key) {
            return 1.-current.at("summary").at(key).at("median").get<double>()/
                      ref.at("summary").at(key).at("median").get<double>();
        };
        if(ref.at("summary").at("activation_bytes").at("median").get<double>()>0) {
            auto a=reduction("activation_bytes"),t=reduction("ms");
            result["activation_reduction"]=a;
            result["time_reduction"]=t;
            result["performance_target"]=a>=.5 && t>=.2;
        }
    }
}

void decode(const Options& args,Shape shape,Data latent,Progress& p,Json& report) {
    tensor::ProfileScope phase("vae_decode");
    auto t=service::Clock::now();
    std::ofstream out(args.out/"video.rgb",std::ios::binary);
    int seen=0,count=report.at("frames").get<int>();
    decode_vae(args.model,shape,latent,[&](auto rgb) {
        if(++seen<=count) out.write(reinterpret_cast<const char*>(rgb.data()),std::streamsize(rgb.size()));
        require(bool(out),"cannot write packed RGB");
    },p);
    out.close();
    auto bytes=uint64_t(shape.width*8)*(shape.height*8)*count*3;
    require(out && seen==report.at("inference_frames").get<int>() &&
            fs::file_size(args.out/"video.rgb")==bytes,"incomplete RGB output");
    report["rgb"]={{"bytes",bytes},{"sha256",digest(args.out/"video.rgb")}};
    report["vae_decode_ms"]=service::elapsed(t);
}

void run_one(Options args,const Path& exe,service::VerifiedFiles& locks,Json& verified) {
    auto t=service::Clock::now();
    int width=std::stoi(args.size.substr(0,3)),height=std::stoi(args.size.substr(4));
    auto frames=service::frame_count(args.ms);
    Shape shape{width/8,height/8,1+(frames.inference-1)/4};
    require(fs::create_directories(args.out),"cannot create replay directory");
    Json report={{"mode",args.mode},{"kind","video"},{"precision","fp32"},{"scheduler","UniPC-bh2"},
                 {"ffn_bits",args.run.ffn_bits},{"experimental_storage",args.run.ffn_bits!=32},
                 {"revision",revision},{"steps",30},{"flow_shift",5},{"guidance",5},{"seed",args.seed},
                 {"duration_ms",args.ms},{"width",width},{"height",height},{"fps",24},{"tokens",shape.tokens()},
                 {"inference_frames",frames.inference},{"frames",frames.output},
                 {"latent_shape_thwc",{shape.frames,shape.height,shape.width,16}},
                 {"all_steps",args.run.all_steps},{"warmup",args.run.warmup},{"repeats",args.run.repeats},
                 {"device",args.device==tensor::Device::Auto?"auto":args.device==tensor::Device::Cuda?"cuda":"cpu"},
                 {"status","running"},{"stage","verify"}};
    try {
        write_report(args.out,report);
        if(verified.empty()) {
            Json checked;
            checked["executable_sha256"]=digest(exe);
            verify(args,locks,checked);
            verified=std::move(checked);
            report["verification_reused"]=false;
        } else report["verification_reused"]=true;
        report.update(verified);
        report["verification_ms"]=service::elapsed(t);
        Progress p;
        tensor::configure(args.device,report.at("threads").get<int>(),
                          uint64_t(report.at("reserve_mib").get<int>())<<20);
        report["profiling"]=tensor::profiling();
        {
            tensor::Workspace workspace([&]{p.check();});
            report["stage"]="conditioning";
            write_report(args.out,report);
            auto c=inputs(args,shape,p,report);
            if(args.mode!="prepare") {
                report["stage"]="diffusion";
                write_report(args.out,report);
                args.run.storage_digest=sha;
                args.run.measured=[&](int i,double ms,const Json& stats) {
                    const auto& copies=stats.at("copies");
                    auto bytes=[&](const char* type) {
                        const auto& copy=copies.at(type);
                        return copy.at("h2d_bytes").get<uint64_t>()+copy.at("d2h_bytes").get<uint64_t>();
                    };
                    Json row={{"stage",!i?"first":i<=args.run.warmup?"warmup":"repeat"},{"ms",ms},
                              {"activation_bytes",bytes("activation")+bytes("result")},{"weight_bytes",bytes("weight")},
                              {"h2d_bytes",stats.at("h2d_bytes")},{"d2h_bytes",stats.at("d2h_bytes")},
                              {"metrics",stats}};
                    report["runs"].push_back(std::move(row));
                    write_report(args.out,report);
                };
                auto x=diffuse(args.model,shape,c,uint32_t(args.seed),p,report,&args.run);
                report["summary"]=summary(report.at("runs"));
                for(const auto& [name,data]:args.run.tensors) save(args.out,name,data,report["tensors"]);
                if(args.decode) {
                    report["stage"]="decode";
                    write_report(args.out,report);
                    decode(args,shape,x,p,report);
                }
            }
        }
        report["metrics"]=tensor::stats_json();
        if(!args.compare.empty()) {
            report["stage"]="comparison";
            compare(args,report,report["comparison"]);
        }
        report["stage"]="complete";
        report["status"]="complete";
        report["wall_ms"]=service::elapsed(t);
        write_report(args.out,report);
        Json brief={{"mode",args.mode},{"wall_ms",report["wall_ms"]}};
        for(auto key:{"effective_path","summary","comparison","rgb"}) if(report.contains(key)) brief[key]=report[key];
        std::cout<<brief.dump()<<std::endl;
    } catch(...) {
        report["status"]="failed";
        report["wall_ms"]=service::elapsed(t);
        write_report(args.out,report);
        throw;
    }
}

void run(int argc,char** argv) {
    Options base(argc,argv);
    service::VerifiedFiles locks;
    Json verified;
    auto exe=fs::absolute(argv[0]);
    if(!base.matrix) return run_one(base,exe,locks,verified);
    // One process and pinned checkpoint, fresh model mapping, device buffers,
    // scheduler and counters per case. The comparison excludes file hashing.
    if(base.model.empty()) base.model=base.config.parent_path()/
        read(base.config).at("generators").at("video").at("path").get<string>();
    require(fs::create_directories(base.out),"cannot create matrix output");
    auto set=[](const char* key,const char* value) {
        require(!_putenv_s(key,value),string("cannot set ")+key);
    };
    auto variant=[&](const char* name,const char* path,int kv=0,int bits=32,
                     const char* backend="native",bool qkv=false,bool fuse=false,bool pinned=false) {
        set("DR_SKY_GEMM",backend);
        set("DR_SKY_QKV",qkv?"1":"0");
        set("DR_SKY_FUSE",fuse?"1":"0");
        set("DR_SKY_PINNED",pinned?"1":"0");
        Options trial=base;
        trial.out/=name;
        trial.run.path=path;
        trial.run.kv_blocks=kv;
        trial.run.ffn_bits=bits;
        if(trial.run.path!="legacy") trial.compare=base.out/"legacy";
        std::cout<<name<<std::endl;
        run_one(trial,exe,locks,verified);
    };
    set("DR_SKY_CACHE_POLICY","ffn");
    set("DR_SKY_KEY_TILE","0");
    set("DR_SKY_RESIDUAL_NORM","0");
    variant("legacy","legacy");
    variant("native","resident");
    if(base.mode=="step") {
        variant("partial-kv","resident",6);
        variant("full-kv","resident",30);
        if(base.blas) variant("cublas","resident",30,32,"cublas",false,true);
        return;
    }
    if(base.blas) variant("cublas","resident",0,32,"cublas");
    for(auto section:{"self","residual","cross","block"}) variant(section,section);
    set("DR_SKY_CACHE_POLICY","first");
    variant("first","resident");
    set("DR_SKY_CACHE_POLICY","ffn");
    variant("partial-kv","resident",6);
    variant("full-kv","resident",30);
    variant("qkv","resident",0,32,"native",true);
    set("DR_SKY_RESIDUAL_NORM","1");
    variant("residual-norm","resident");
    set("DR_SKY_RESIDUAL_NORM","0");
    variant("pinned","resident",0,32,"native",false,false,true);
    set("DR_SKY_KEY_TILE","1024");
    variant("split-keys","resident");
    set("DR_SKY_KEY_TILE","0");
    variant("fp16","resident",0,16);
    variant("int8","resident",0,8);
    if(base.blas) {
        variant("bias-gelu","resident",0,32,"cublas",false,true);
        set("DR_SKY_RESIDUAL_NORM","1");
        variant("combined","resident",6,32,"cublas",true,true,true);
    }
}
} // namespace dr::gen::sky::replay
