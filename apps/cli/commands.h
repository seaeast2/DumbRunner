#pragma once
#include "service/generation.h"
#ifdef DR_SERVICE
#include "service/service.h"
#endif
#ifdef DR_GENERATION
#include "service/synthesis.h"
#endif
#ifdef DR_MODELS
#include "safetensors/safetensors.h"
#endif
#ifdef _WIN32
#include <bcrypt.h>
#include <psapi.h>
#else
#include <openssl/sha.h>
#include <sys/resource.h>
#include <sys/sysinfo.h>
#include <thread>
#include <unicode/ustring.h>
#endif
#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <cmath>

namespace {
using namespace dr;
using Clock=std::chrono::steady_clock;
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
bool complete_utf8(const std::string& s) {
#ifdef _WIN32
    return MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),int(s.size()),nullptr,0)>0;
#else
    UErrorCode status=U_ZERO_ERROR;
    int32_t length=0;
    u_strFromUTF8(nullptr,0,&length,s.data(),int32_t(s.size()),&status);
    return status==U_BUFFER_OVERFLOW_ERROR;
#endif
}
#ifdef _WIN32
std::string utf8(const wchar_t* p) {
    int length=WideCharToMultiByte(CP_UTF8,0,p,-1,nullptr,0,nullptr,nullptr);
    if(!length) throw std::invalid_argument("invalid UTF-16 argument");
    std::string result(size_t(length),'\0');
    WideCharToMultiByte(CP_UTF8,0,p,-1,result.data(),length,nullptr,nullptr);
    result.pop_back();
    return result;
}
#else
std::string utf8(const char* p) { return p; }
#endif
int number(std::string_view arg) {
    int n=0;
    auto [ptr,err]=std::from_chars(arg.data(),arg.data()+arg.size(),n);
    if(err!=std::errc() || ptr!=arg.data()+arg.size() || n<0)
        throw std::invalid_argument("expected nonnegative integer: "+std::string(arg));
    return n;
}
struct Args {
    std::map<std::string,std::string> options;
    Args(int argc,std::filesystem::path::value_type** argv,int start) {
        const std::set<std::string> flags={"--chat","--thinking","--strict-backend","--dump-logits","--verbose","--no-eos","--overwrite"};
        const std::set<std::string> parameters={"--ctx","--threads","--gpu-layers","--chunk","--reserve-mib",
            "--activation","--backend","--kv","--tile","--op","--compare","--repeats","--warmup",
            "--ids","--max-new","--prompt","--system","--json","--logits-file","--layer","--prefill","--decode","--config",
            "--input","--task","--language","--response-format","--model","--port","--host","--preload",
            "--voice","--instructions","--emotion","--intensity","--negative-prompt","--seed","--output",
            "--size","--image","--duration-ms","--output-format","--image-prompt","--first-output","--image-model"};
        for(int i=start;i<argc;++i) {
            auto key=utf8(argv[i]);
            if(options.contains(key)) throw std::invalid_argument("duplicate option "+key);
            if(flags.contains(key)) options[key]="1";
            else if(parameters.contains(key) && i+1<argc) options[key]=utf8(argv[++i]);
            else throw std::invalid_argument("unknown or incomplete option "+key);
        }
    }
    bool has(std::string key) const { return options.contains(key); }
    std::string get(std::string key,std::string def="") const {
        auto i=options.find(key);
        return i==options.end()?def:i->second;
    }
    int n(std::string key,int def) const { return has(key)?number(get(key)):def; }
    Settings settings(const Model& m) const {
        Settings s;
        std::string b=get("--backend","auto");
        if(b=="auto" || b=="hybrid") s.gpu_layers=-1;
        else if(b=="cuda") s.gpu_layers=int(m.layers.size());
        else if(b=="scalar") s.mode=cpu::Mode::Scalar;
        else if(b=="generated") s.mode=cpu::Mode::Generated;
        else if(b=="interpreter") s.mode=cpu::Mode::Interpreter;
        else if(b=="npu") s.mode=cpu::Mode::Npu;
        else if(b!="avx2") throw std::invalid_argument("unknown backend");
        if(has("--gpu-layers")) {
            s.gpu_layers=get("--gpu-layers")=="auto"?-1:n("--gpu-layers",0);
            if(b=="cuda" && s.gpu_layers!=int(m.layers.size()))
                throw std::invalid_argument("--backend cuda requires all GPU layers, use --backend hybrid for partial offload");
        }
        s.ctx=n("--ctx",std::min(m.context,2048));
        s.chunk=n("--chunk",32);
        s.threads=n("--threads",4);
        s.tile=n("--tile",4);
        s.strict=has("--strict-backend");
        s.reserve=size_t(n("--reserve-mib",512))<<20;
        auto act=get("--activation",b=="generated" || b=="interpreter" || b=="npu" ? "i8x32":"f32");
        if(act!="f32" && act!="i8x32") throw std::invalid_argument("expected --activation f32|i8x32");
        s.i8=act=="i8x32";
        auto kv=get("--kv","f16");
        if(kv!="f16" && kv!="f32") throw std::invalid_argument("expected --kv f16|f32");
        s.half=kv=="f16";
        return s;
    }
};
void usage() {
    std::cout<<R"(DumbRunner - x64 GGUF inference
  DumbRunner doctor
  DumbRunner inspect MODEL [--verbose]
  DumbRunner plan MODEL [--ctx 8192] [--gpu-layers auto|N] [--reserve-mib 512]
  DumbRunner tokenize MODEL --prompt TEXT [--chat] [--system TEXT] [--thinking]
  DumbRunner run MODEL (--prompt TEXT [--chat] | --ids 1,42,123) [--max-new 32]
    [--backend auto|scalar|avx2|cuda|hybrid|generated|interpreter|npu]
    [--gpu-layers N|auto] [--kv f16|f32] [--ctx N] [--threads 1..64] [--chunk N]
    A CPU backend with --gpu-layers N runs that backend on the CPU prefix.
    [--activation f32|i8x32] [--tile 1|2|4] [--strict-backend] [--no-eos]
    [--dump-logits] [--logits-file PATH] [--json PATH]
  DumbRunner bench kernel MODEL --op blk.0.ffn_gate.weight [--compare scalar,avx2,generated]
  DumbRunner bench model MODEL [--prefill 128] [--decode 64] [--warmup 2] [--repeats 5]
  DumbRunner bench ffn MODEL [--layer 0] [--repeats 5]
  DumbRunner bench npu [--config configs/npu.ini]
)";
#ifdef DR_MEDIA
    std::cout<<R"(  DumbRunner transcribe --input FILE [--language ko] [--response-format json|verbose_json]
  DumbRunner analyze --input FILE [--task summary|qa|voice_chat] [--prompt TEXT]
    [--config configs/multimodal.json] [--json PATH]
)";
#endif
#ifdef DR_SERVER
    std::cout<<"  DumbRunner serve [--config configs/multimodal.json] [--host 127.0.0.1] [--port 1234] [--preload MODEL_ID[,MODEL_ID...]]\n";
#endif
#ifdef DR_GENERATION
    std::cout<<R"(  DumbRunner speak --model tts-ko --input TEXT --voice Sohee [--instructions TEXT] --output line.wav
  DumbRunner image --model sd15-dev --prompt TEXT --size 512x512 [--negative-prompt TEXT] --output scene.png
  DumbRunner video --model skyreels-i2v --image scene.png --prompt TEXT --size 960x544 --duration-ms 2000 --seed 42 --output shot.mp4
    Or replace --image with --image-prompt TEXT --first-output scene.png [--image-model sd15-dev]
    Generation options: [--config configs/generation.json] [--seed N] [--overwrite] [--json PATH]
)";
#endif
}
std::filesystem::path dest(std::string path) {
    auto p=std::filesystem::path(std::u8string(path.begin(),path.end()));
    if(p.empty() || std::filesystem::exists(p)) throw std::runtime_error("use a new output path: "+path);
    return p;
}
void report(const Args& args,const std::string& json) {
    if(args.has("--json")) {
        std::ofstream out(dest(args.get("--json")));
        if(!(out<<json<<'\n')) throw std::runtime_error("cannot write JSON");
    }
    std::cout<<json<<'\n';
}
void inspect(const ModelIndex& f,bool verbose) {
    auto prefix=f.architecture()+".";
    std::cout<<"architecture="<<f.architecture()<<" name="<<f.str("general.name")
             <<" bytes="<<f.file_size()<<" tensors="<<f.tensors().size()
             <<" tokenizer="<<f.str("tokenizer.ggml.pre")<<"\n";
    for(auto key:{"block_count","context_length","embedding_length","feed_forward_length","attention.head_count",
                  "attention.head_count_kv","attention.key_length","rope.dimension_count","ssm.group_count",
                  "ssm.state_size","ssm.time_step_rank","nextn_predict_layers"}) {
        if(f.has(prefix+key)) std::cout<<key<<"="<<f.integer(prefix+key)<<'\n';
    }
    std::map<std::string,int> types;
    std::map<int,size_t> layers;
    size_t total=0;
    for(auto& t:f.tensors()) {
        ++types[std::string(type_name(t.type))];
        auto n=t.name;
        if(n.starts_with("blk.")) layers[std::atoi(n.c_str()+4)]+=t.bytes;
        total+=t.bytes;
        if(verbose) std::cout<<n<<" "<<type_name(t.type)<<" ["<<t.cols()<<","<<t.rows()<<"] "<<t.bytes<<" bytes\n";
    }
    for(auto& [type,count]:types) std::cout<<type<<"="<<count<<" ";
    std::cout<<"\nweight_bytes="<<total<<'\n';
    for(auto& [i,bytes]:layers) std::cout<<"blk."<<i<<"="<<bytes<<" bytes\n";
#ifdef DR_MODELS
    if(f.architecture()=="clip" || f.architecture()=="whisper") {
        std::cout<<"encoder metadata: "<<f.architecture()<<" (validate weights on load)\n";
        return;
    }
#endif
    Model model(f);
    uint64_t cache=0;
    for(auto& l:model.layers) cache+=model.cache(l,std::min(model.context,8192),true);
    std::cout<<"supported graph, text layers="<<model.layers.size()<<" vocab="<<model.vocab
             <<" head_dim="<<model.dim<<" recurrent+KV bytes at "<<std::min(model.context,8192)<<"="<<cache<<'\n';
}
std::vector<int> input(const Args& args,const Tokenizer* tok) {
    if(args.has("--ids")) {
        if(args.has("--prompt") || args.has("--chat")) throw std::invalid_argument("choose --ids or --prompt");
        std::istringstream stream(args.get("--ids"));
        std::string x;
        std::vector<int> ids;
        while(std::getline(stream,x,',')) ids.push_back(number(x));
        return ids;
    }
    if(!tok || !args.has("--prompt")) throw std::invalid_argument("provide --prompt or --ids");
    return args.has("--chat") ? tok->chat(args.get("--prompt"),args.get("--system"),args.has("--thinking")) :
                               tok->encode(args.get("--prompt"));
}
void print_ids(std::span<const int> ids,std::ostream& os) {
    os<<'[';
    for(size_t i=0;i<ids.size();++i) os<<(i?",":"")<<ids[i];
    os<<']';
}
void top(const std::vector<float>& scores){
    std::vector<int> perm(scores.size());
    std::iota(perm.begin(),perm.end(),0);
    auto k=std::min<size_t>(5,scores.size());
    std::partial_sort(perm.begin(),perm.begin()+k,perm.end(),[&](int a,int b){
        return scores[a]==scores[b] ? a<b : scores[a]>scores[b]; });
    std::cerr<<"top logits";
    for(size_t j=0;j<k;++j) std::cerr<<" "<<perm[j]<<"="<<std::setprecision(8)<<scores[perm[j]];
    std::cerr<<'\n';
}
double percentile(std::vector<double> v,double f) {
    if(v.empty()) return 0;
    std::sort(v.begin(),v.end());
    return v[size_t(std::ceil(v.size()*f))-1];
}
std::string stats(const Session& session,const Settings& s) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS mem{};
    GetProcessMemoryInfo(GetCurrentProcess(),&mem,sizeof(mem));
    auto peak=mem.PeakWorkingSetSize;
    auto faults=mem.PageFaultCount;
#else
    rusage mem{};
    getrusage(RUSAGE_SELF,&mem);
    auto peak=mem.ru_maxrss*1024;
    auto faults=mem.ru_minflt+mem.ru_majflt;
#endif
    const auto& t=session.stats();
    std::ostringstream out;
    out<<"\"cpu_layers\":"<<session.placement().split<<",\"threads\":"<<s.threads<<",\"ctx\":"<<s.ctx
       <<",\"chunk\":"<<s.chunk<<",\"kv\":\""<<(s.half?"f16":"f32")<<"\",\"activation\":\""<<(s.i8?"i8x32":"f32")
       <<"\",\"cpu_gemv\":"<<t.cpu_calls<<",\"gpu_gemv\":"<<t.gpu_calls<<",\"generated_gemv\":"<<t.generated_calls
       <<",\"fallbacks\":"<<t.fallbacks<<",\"h2d_bytes\":"<<t.h2d<<",\"d2h_bytes\":"<<t.d2h
       <<",\"peak_ram\":"<<peak<<",\"page_faults\":"<<faults
       <<",\"reserved_gpu\":"<<t.resident<<",\"device_used_after_init\":"<<t.peak_gpu
       <<",\"cpu_ms\":"<<t.cpu_ms<<",\"gpu_ms\":"<<t.gpu_ms<<",\"overlap_estimate_ms\":"<<t.prefill_overlap_ms
       <<",\"prepare_ms\":"<<t.upload_ms;
    return out.str();
}

std::string sha256(const void* ptr,size_t size) {
#ifdef _WIN32
    BCRYPT_HASH_HANDLE h{};
    if(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE,&h,nullptr,0,nullptr,0,0)<0)
        throw std::runtime_error("SHA256 unavailable");
    unsigned char digest[32];
    const auto* p=static_cast<const unsigned char*>(ptr);
    while(size){
        auto len=ULONG(std::min<size_t>(1<<24,size));
        if(BCryptHashData(h,const_cast<unsigned char*>(p),len,0)<0){
            BCryptDestroyHash(h); throw std::runtime_error("SHA256 failed");
        }
        size-=len;
        p+=len;
    }
    auto result=BCryptFinishHash(h,digest,32,0);
    BCryptDestroyHash(h);
    if(result<0) throw std::runtime_error("SHA256 failed");
#else
    unsigned char digest[SHA256_DIGEST_LENGTH];
    if(!SHA256(static_cast<const unsigned char*>(ptr),size,digest))
        throw std::runtime_error("SHA256 failed");
#endif
    std::ostringstream os;
    for(auto b:digest) os<<std::hex<<std::setw(2)<<std::setfill('0')<<int(b);
    return os.str();
}
std::string weight_hash(const Model& m) {
    std::string manifest;
    for(const auto& w:m.index.tensors())
        manifest+=w.name+" "+sha256(w.data,w.bytes)+"\n";
    return sha256(manifest.data(),manifest.size());
}
void benchmark(const Args& args,const Model& m,const Settings& s,double load_ms) {
    int prefill=args.n("--prefill",128), decode=args.n("--decode",64), warm=args.n("--warmup",2), repeats=args.n("--repeats",5);
    if(!prefill || !decode || !repeats || int64_t(prefill)+decode>s.ctx || int64_t(warm)+repeats>10000)
        throw std::invalid_argument("invalid benchmark lengths or repeat count");
    std::vector<int> ids(prefill+decode);
    for(int i=0;i<int(ids.size());i++) ids[i]=(42+i*17)%m.vocab;
    auto digest=weight_hash(m);
    Session session(m,s);
    std::cerr<<session.placement().describe(m)<<'\n';
    std::vector<double> pre,dec,tokens;
    for(int rep=-warm;rep<repeats;++rep) {
        session.reset();
        auto start=Clock::now();
        session.forward(std::span(ids).first(prefill));
        double elapsed=milliseconds(start);
        if(rep>=0) pre.push_back(elapsed);
        auto loop=Clock::now();
        for(int i=prefill;i<prefill+decode;i++){
            auto tick=Clock::now();
            session.forward(std::span(ids).subspan(i,1));
            if(rep>=0) tokens.push_back(milliseconds(tick));
        }
        if(rep>=0) dec.push_back(milliseconds(loop));
        std::cerr<<"completed "<<rep+1<<"/"<<repeats<<" (warmup="<<warm<<")\n";
    }
    std::ostringstream out;
    out<<"{\"benchmark\":\"model\",\"arch\":\""<<m.arch<<"\",\"weights_sha256\":\""<<digest
       <<"\",\"ids_sha256\":\""<<sha256(ids.data(),ids.size()*sizeof(int))
#ifdef _MSC_VER
       <<"\",\"msvc\":"<<_MSC_FULL_VER
#else
       <<"\",\"compiler\":\""<<__VERSION__<<"\""
#endif
       <<",\"backend\":\""<<args.get("--backend","auto")<<"\",\"load_ms\":"<<load_ms
       <<",\"prefill\":"<<prefill<<",\"decode\":"<<decode<<",\"warmup\":"<<warm<<",\"repeats\":"<<repeats
       <<",\"prefill_tps\":"<<1000*prefill/percentile(pre,.5)<<",\"decode_tps\":"<<1000*decode/percentile(dec,.5)
       <<",\"ttft_ms\":"<<percentile(pre,.5)<<",\"p50_ms\":"<<percentile(tokens,.5)
       <<",\"p95_ms\":"<<percentile(tokens,.95)<<",\"counters_include_warmup\":true,"<<stats(session,s)<<"}";
    report(args,out.str());
}
void generate(const Args& args,const Model& m,const Settings& s,double load_ms) {
    std::unique_ptr<Tokenizer> tok;
    if(!args.has("--ids")) tok=std::make_unique<Tokenizer>(m.index);
    auto ids=input(args,tok.get());
    int limit=args.n("--max-new",32);
    if(limit<1 || ids.empty() || ids.size()>size_t(s.ctx)) throw std::invalid_argument("invalid prompt or token limit");
    std::ofstream file;
    if(args.has("--logits-file")) {
        file.open(dest(args.get("--logits-file")),std::ios::binary);
        if(!file) throw std::runtime_error("cannot write logits");
    }
    bool dump=args.has("--dump-logits") || file.is_open();
    Session session(m,s);
    std::cerr<<session.placement().describe(m)<<"\ninput_tokens="<<ids.size()<<" prepare_ms="<<session.stats().upload_ms<<'\n';
    if(args.has("--verbose")) { print_ids(ids,std::cerr); std::cerr<<'\n'; }
    auto eos=m.index.integer("tokenizer.ggml.eos_token_id",-1);
    service::Generation options;
    options.max_new=limit;
    options.context=s.ctx;
    options.need_scores=dump;
    options.stop=[&](int id){return !args.has("--no-eos") && (tok ? tok->is_eog(id) : id==eos);};
    std::string pending;
    options.emit=[&](int next,bool stop,const std::vector<float>& scores) {
        if(file.is_open() && !file.write(reinterpret_cast<const char*>(scores.data()),scores.size()*sizeof(float)))
            throw std::runtime_error("failed to write logits");
        if(args.has("--dump-logits")) top(scores);
        if(tok && !stop) {
            pending+=tok->piece(next);
            if(!pending.empty() && complete_utf8(pending)){
                std::cout<<pending<<std::flush;
                pending.clear();
            }
        }
    };
    auto result=service::generate_tokens(session,ids,options);
    auto& generated=result.ids;
    auto& reason=result.reason;
    if(tok) std::cout<<'\n';
    double ttft=result.ttft_ms,dt=result.decode_ms/1000;
    std::ostringstream out;
    out<<"{\"input_tokens\":"<<ids.size()<<",\"backend\":\""<<args.get("--backend","auto")
       <<"\",\"gpu_layers\":"<<m.layers.size()-session.placement().split<<",\"ids\":";
    print_ids(generated,out);
    out<<",\"stop\":\""<<reason<<"\",\"load_ms\":"<<load_ms<<",\"ttft_ms\":"<<ttft<<",\"prefill_tps\":"
       <<1000.*ids.size()/ttft<<",\"decode_tps\":"<<(dt>0?(generated.size()-1)/dt:0)<<","<<stats(session,s)<<"}";
    if(args.has("--json") || !tok) report(args,out.str());
    else std::cerr<<out.str()<<'\n';
}
}
#ifdef DR_GENERATION
namespace {
// A console control event runs on a Windows-created thread. Keep the flag
// alive for the process lifetime and let the inference thread unwind the file.
service::Progress cli_progress;
BOOL WINAPI cancel_generation(DWORD signal) {
    if(signal!=CTRL_C_EVENT && signal!=CTRL_BREAK_EVENT) return FALSE;
    cli_progress.cancel=true;
    return TRUE;
}
std::filesystem::path cli_path(const std::string& s) {
    if(s.empty()) throw std::invalid_argument("missing file path");
    return std::filesystem::absolute(std::filesystem::path(std::u8string(s.begin(),s.end()))).lexically_normal();
}
bool same_file(const std::filesystem::path& a,const std::filesystem::path& b) {
    namespace fs=std::filesystem;
    if(fs::exists(a) && fs::exists(b) && fs::equivalent(a,b)) return true;
    // Future outputs can have different spelling through a directory junction,
    // different case, or a trailing period/space ignored by Win32.
    auto key=[](const fs::path& p) {
        // The parent must already exist for atomic publication. Resolve it
        // directly to avoid enumerating restricted ancestors of a new file.
        auto s=(fs::canonical(p.parent_path())/p.filename()).wstring();
        s.erase(s.find_last_not_of(L" .")+1);
        return s;
    };
    auto left=key(a),right=key(b);
    return CompareStringOrdinal(left.c_str(),-1,right.c_str(),-1,TRUE)==CSTR_EQUAL;
}
int generate_media(const std::string& cmd,const Args& args) {
    namespace fs=std::filesystem;
    using service::Input;
    auto config=cli_path(args.get("--config","configs/generation.json"));
    service::Engine engine(config);
    SetConsoleCtrlHandler(cancel_generation,TRUE);
    Input input{cmd=="speak"?Input::Speech:cmd=="image"?Input::Image:Input::Video};
    auto target=cli_path(args.get("--output"));
    bool overwrite=args.has("--overwrite");
    std::vector<fs::path> paths{config};
    auto distinct=[&](const fs::path& p) {
        for(auto& previous:paths)
            if(same_file(previous,p)) throw std::invalid_argument("use distinct input and output paths");
        paths.push_back(p);
    };
    auto check_path=[&](const fs::path& p) {
        if(fs::exists(p) && (!overwrite || !fs::is_regular_file(p)))
            throw std::invalid_argument("use a new output path or specify --overwrite");
    };
    distinct(target);
    check_path(target);
    if(args.has("--json")) {
        auto json=cli_path(args.get("--json"));
        distinct(json);
        if(fs::exists(json)) throw std::invalid_argument("use a new JSON path");
    }
    auto execute=[&](Input& req,const fs::path& path) {
        auto admission=service::admit(engine.config,req);
        auto& progress=cli_progress;
        progress.queued=Clock::now();
        progress.completed=0;
        progress.total=0;
        progress.deadline=progress.queued+std::chrono::seconds(admission.seconds);
        progress.check();
        service::Output out(path.parent_path(),admission.bytes);
        auto result=engine.execute(req,progress,&out);
        progress.check();
        out.publish(path,overwrite);
        return result;
    };
    for(const auto& [option,value]:args.options) {
        if(option=="--config" || option=="--output" || option=="--overwrite" || option=="--json") continue;
        if(input.kind==Input::Video && (option=="--image" || option=="--image-prompt" ||
            option=="--first-output" || option=="--image-model")) continue;
        auto key=option.substr(2);
        std::replace(key.begin(),key.end(),'-','_');
        if(key=="duration_ms" || key=="seed" || key=="intensity") input.fields[key]=number(value);
        else input.fields[key]=value;
    }
    service::Json first;
    if(input.kind==Input::Video) {
        const bool make=args.has("--image-prompt");
        if(make==args.has("--image") || make!=args.has("--first-output") || (!make && args.has("--image-model")))
            throw std::invalid_argument("provide --image or --image-prompt with --first-output");
        auto source=cli_path(args.get(make?"--first-output":"--image"));
        distinct(source);
        // Validate both stages before publishing a first image or reading a
        // large file. Normal execution rechecks the supplied image and limits.
        auto admission=service::admit(engine.config,input,true);
        if(make) {
            check_path(source);
            if(fs::space(target.parent_path()).available<admission.bytes)
                throw service::Error(507,"storage_full","insufficient space for video");
            Input scene{Input::Image,{{"prompt",args.get("--image-prompt")},{"model",args.get("--image-model","sd15-dev")},
                {"size",args.get("--size")=="960x544"?"1024x576":"512x512"},{"seed",args.n("--seed",42)}}};
            first=execute(scene,source);
        }
        std::ifstream file(source,std::ios::binary|std::ios::ate);
        auto bytes=file.tellg();
        if(!file || bytes<=0 || bytes>100*1024*1024) throw std::invalid_argument("invalid image or exceeds 100 MiB");
        input.file.resize(size_t(bytes));
        if(!file.seekg(0).read(reinterpret_cast<char*>(input.file.data()),bytes)) throw std::runtime_error("cannot read image");
    }
    auto result=execute(input,target);
    if(!first.is_null()) result["first_image"]=first;
    report(args,result.dump());
    return 0;
}
}
#endif
int run_cli(int argc,std::filesystem::path::value_type** argv) {
    if(argc<2) {usage();return 0;}
    auto cmd=utf8(argv[1]);
    if(cmd=="--help" || cmd=="help") {usage();return 0;}
#ifdef DR_GENERATION
    if(cmd=="speak" || cmd=="image" || cmd=="video") return generate_media(cmd,Args(argc,argv,2));
#endif
#ifdef DR_SERVICE
    if(cmd=="serve" || cmd=="transcribe" || cmd=="analyze") {
        Args args(argc,argv,2);
        std::set<std::string> allowed={"--config"};
        if(cmd=="serve") allowed.insert({"--host","--port","--preload"});
        else {
            allowed.insert({"--input","--language","--json"});
            if(cmd=="analyze") allowed.insert({"--task","--prompt"});
            else allowed.insert({"--model","--response-format"});
        }
        for(auto& [key,value]:args.options)
            if(!allowed.contains(key)) throw std::invalid_argument("unsupported option "+key);
        const auto cfg=args.get("--config","configs/multimodal.json");
        service::Engine engine{std::filesystem::path(std::u8string(cfg.begin(),cfg.end()))};
        if(cmd=="serve") {
#ifdef DR_SERVER
            if(args.has("--preload")) {
                auto ids=args.get("--preload");
                for(size_t pos=0;;) {
                    auto end=ids.find(',',pos);
                    engine.preload(ids.substr(pos,end-pos));
                    if(end==std::string::npos) break;
                    pos=end+1;
                }
            }
            service::serve(engine,args.get("--host","127.0.0.1"),args.n("--port",1234));
            return 0;
#else
            throw std::invalid_argument("server support disabled");
#endif
        }
        auto name=args.get("--input");
        if(name.empty()) throw std::invalid_argument("--input required");
        std::ifstream file(std::filesystem::path(std::u8string(name.begin(),name.end())),std::ios::binary|std::ios::ate);
        auto size=file.tellg();
        if(!file || size<=0 || size>100*1024*1024) throw std::runtime_error("invalid input or file exceeds 100 MiB");
        service::Input req{cmd=="transcribe"?service::Input::Transcribe:service::Input::Analyze};
        req.file.resize(size_t(size));
        if(!file.seekg(0).read(reinterpret_cast<char*>(req.file.data()),size)) throw std::runtime_error("cannot read input");
        if(args.has("--language")) req.fields["language"]=args.get("--language");
        if(cmd=="transcribe") {
            req.fields["model"]=args.get("--model",engine.config.get("speech").id);
            req.fields["response_format"]=args.get("--response-format","verbose_json");
        } else {
            if(args.has("--task")) req.fields["task"]=args.get("--task");
            if(args.has("--prompt")) req.fields["prompt"]=args.get("--prompt");
        }
        service::Progress progress;
        progress.deadline=Clock::now()+std::chrono::seconds(engine.config.timeout);
        auto response=engine.execute(req,progress);
        report(args,response.dump(-1,' ',false,service::Json::error_handler_t::replace));
        return 0;
    }
#endif
    if(cmd=="doctor"){
        auto f=cpu::features();
#ifdef _WIN32
        MEMORYSTATUSEX mem{};
        mem.dwLength=sizeof(mem);
        GlobalMemoryStatusEx(&mem);
        std::cout<<"DumbRunner x64 MSVC "<<_MSC_FULL_VER<<" AVX2="<<f.avx2<<" FMA="<<f.fma<<" F16C="<<f.f16c
                 <<" threads="<<GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)<<" RAM="<<(mem.ullTotalPhys>>20)
                 <<" MiB free="<<(mem.ullAvailPhys>>20)<<" MiB\n"<<device_info()<<'\n';
#else
        struct sysinfo mem{};
        sysinfo(&mem);
        std::cout<<"DumbRunner Linux x64 "<<__VERSION__<<" AVX2="<<f.avx2<<" FMA="<<f.fma<<" F16C="<<f.f16c
                 <<" threads="<<std::thread::hardware_concurrency()<<" RAM="<<(mem.totalram*mem.mem_unit>>20)
                 <<" MiB free="<<(mem.freeram*mem.mem_unit>>20)<<" MiB\n"<<device_info()<<'\n';
#endif
        return 0;
    }
    auto sub=cmd=="bench" && argc>2 ? utf8(argv[2]) : "";
    if(sub=="npu"){
        Args args(argc,argv,3);
        report(args,cpu::npu_test(args.get("--config")));
        return 0;
    }
    int path=cmd=="bench"?3:2;
    if(argc<=path) throw std::invalid_argument("expected GGUF model path, see --help");
    Args args(argc,argv,path+1);
    auto start=Clock::now();
#ifdef DR_MODELS
    if(cmd=="inspect" && (std::filesystem::path(argv[path]).extension()==".safetensors" ||
                          std::filesystem::path(argv[path]).extension()==".json")) {
        safetensors::ModelIndex idx(argv[path]);
        std::cout<<"Safetensors bytes="<<idx.file_size()<<" tensors="<<idx.tensors().size()
                 <<" shards="<<idx.shard_count()<<"\n";
        if(args.has("--verbose")) for(auto& t:idx.tensors()) {
            std::cout<<t.name<<" "<<tensor::type_name(t.view.dtype)<<" [";
            for(size_t i=0;i<t.view.shape.size();++i) std::cout<<(i?",":"")<<t.view.shape[i];
            std::cout<<"] "<<t.view.bytes()<<" bytes\n";
        }
        return 0;
    }
#endif
    ModelIndex index(argv[path]);
    if(cmd=="inspect") {inspect(index,args.has("--verbose"));return 0;}
    if(cmd=="tokenize"){
        Tokenizer tok(index);
        auto ids=input(args,&tok);
        print_ids(ids,std::cout);
        std::cout<<'\n'<<tok.decode(ids,true)<<'\n';
        return 0;
    }
    if(sub=="kernel") {
        auto& w=index.tensor(args.get("--op","blk.0.ffn_gate.weight"));
        report(args,cpu::bench(int(w.type),w.data,int(w.rows()),int(w.cols()),args.get("--compare","scalar,avx2"),
                         args.get("--activation")=="i8x32",args.has("--strict-backend"),args.n("--repeats",5),args.n("--tile",4)));
        return 0;
    }
    Model m(index);
    auto s=args.settings(m);
    double load=milliseconds(start);
    if(cmd=="plan"){
        auto p=plan(m,s);
        std::cout<<p.describe(m)<<'\n';
        return p.fits?0:2;
    }
    if(cmd=="run") generate(args,m,s,load);
    else if(sub=="model") benchmark(args,m,s,load);
    else if(sub=="ffn") {
        s.gpu_layers=0;
        Session sess(m,s);
        report(args,sess.bench_ffn(args.n("--layer",0),args.n("--repeats",5)));
    } else throw std::invalid_argument("unknown command, see --help");
    return 0;
}
