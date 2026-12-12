#include "synthesis.h"
#include "media/encode.h"
#include "media/media.h"
#include "model/qwen3_tts/tts.h"
#include "model/diffusion/image.h"
#include "model/skyreels/video.h"
#include "tensor/ops.h"
#include <windows.h>
#include <bcrypt.h>
#include <algorithm>
#include <fstream>
#ifdef DR_CUDA
#include <cuda_runtime_api.h>
#endif

namespace dr::service {
namespace fs=std::filesystem;
namespace {
constexpr uint64_t mib=1ull<<20;
constexpr uint64_t image_limit=12000000;
constexpr uint64_t video_limit=256*mib;
constexpr uint64_t audio_limit=128*mib;

[[noreturn]] void bad(const char* msg) { throw Error(400,"invalid_request",msg); }
[[noreturn]] void unsupported(const char* msg) { throw Error(422,"unsupported_profile",msg); }
fs::path local(const std::string& s) {
    if(s.empty() || s.find('\0')!=s.npos) bad("invalid configuration path");
    return fs::path(std::u8string(s.begin(),s.end()));
}
bool hex(const std::string& s,size_t n) {
    return s.size()==n && s.find_first_not_of("0123456789abcdef")==s.npos;
}
std::string kind(std::string_view role) { return role=="tts"?"speech":std::string(role); }
Json sizes(std::string_view role) {
    if(role=="video") return Json::array({"960x544","544x960","544x544"});
    if(role=="image") return Json::array({"512x512","1024x576"});
    return Json::array();
}
void parse_manifest(Generator& g,const fs::path& path) {
    std::ifstream stream(path,std::ios::binary);
    auto& m=g.manifest;
    m=Json::parse(stream);
    if(!hex(g.revision,40) || m.at("revision")!=g.revision || m.at("kind")!=kind(g.role) ||
       string_field(m,"repo").empty() || string_field(m,"license").empty() ||
       string_field(m,"precision").empty() || !m.at("files").is_array() || m.at("files").empty() ||
       !m.at("devices").is_array() || !std::count(m["devices"].begin(),m["devices"].end(),g.backend))
        bad("invalid generator manifest");
    std::set<std::string> names;
    for(const auto& f:m.at("files")) {
        const auto s=string_field(f,"path");
        auto p=local(s);
        if(s.find_first_of("\\:")!=s.npos || p.has_root_path() || p.lexically_normal()!=p ||
           std::find(p.begin(),p.end(),"..")!=p.end() || !p.has_filename() ||
           !names.insert(s).second || !hex(string_field(f,"sha256"),64) ||
           !f.at("bytes").is_number_unsigned() || f.at("bytes")==0)
            bad("invalid generator file");
    }
    if(g.role=="tts" && (m.at("sample_rate")!=24000 || m.at("speakers")!=Json::array({"Sohee"})))
        bad("invalid speech profile");
#ifndef DR_CUDA
    if(g.backend=="cuda") g.reason="cuda_disabled";
#endif
}
// Python str.strip() treats four ASCII separators as whitespace in addition
// to Unicode White_Space. Keep byte positions to preserve internal spacing.
std::string_view stripped(std::string_view text) {
    if(text.empty()) return {};
    if(text.size()>INT_MAX || !MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,
            text.data(),int(text.size()),nullptr,0)) bad("invalid UTF-8");
    size_t first=text.size(),last=0;
    for(size_t i=0;i<text.size();) {
        const size_t start=i;
        auto v=static_cast<uint8_t>(text[i++]);
        uint32_t cp=v<128?v:v<224?v&31:v<240?v&15:v&7;
        while(i<text.size() && (text[i]&0xc0)==0x80) cp=(cp<<6)|(text[i++]&63);
        if((cp>=9 && cp<=13) || (cp>=28 && cp<=32) || cp==0x85 || cp==0xa0 ||
           cp==0x1680 || (cp>=0x2000 && cp<=0x200a) || cp==0x2028 || cp==0x2029 ||
           cp==0x202f || cp==0x205f || cp==0x3000) continue;
        if(first==text.size()) first=start;
        last=i;
    }
    return last?text.substr(first,last-first):std::string_view{};
}
void validate_text(const std::string& text,size_t limit,bool optional=false) {
    if(text.find('\0')!=text.npos || (!optional && stripped(text).empty())) bad("empty or invalid text");
    if(size_t(std::count_if(text.begin(),text.end(),[](unsigned char c){return (c&192)!=128;}))>limit)
        throw Error(413,"text_too_long","text exceeds character limit");
}
std::string input_digest(const void* data,size_t size) {
    unsigned char digest[32];
    auto bytes=static_cast<PUCHAR>(const_cast<void*>(data));
    if(size>ULONG_MAX || BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,bytes,ULONG(size),digest,32)<0)
        throw std::runtime_error("SHA256 failed");
    std::string hex;
    for(auto b:digest) {
        constexpr char digits[]="0123456789abcdef";
        hex+=digits[b/16]; hex+=digits[b%16];
    }
    return hex;
}
const Generator& lookup(const Config& config,const Input& req) {
    auto id=string_field(req.fields,"model");
    if(id.empty()) bad("model required");
    auto it=config.generators.find(id);
    if(it==config.generators.end()) throw Error(404,"model_not_found","unregistered generator");
    auto& g=*it->second;
    if(g.role!=(req.kind==Input::Speech?"tts":req.kind==Input::Image?"image":"video"))
        unsupported("model does not support this operation");
    return g;
}
std::pair<int,int> dimensions(const Json& fields) {
    auto s=string_field(fields,"size");
    auto sep=s.find('x');
    return {std::stoi(s.substr(0,sep)),std::stoi(s.substr(sep+1))};
}
uint64_t validate(const Generator& g,const Input& req,bool pending_image=false) {
    const auto& f=req.fields;
    if(req.kind==Input::Speech) {
        only_keys(f,{"model","input","voice","instructions","instruction","language","response_format",
                     "emotion","intensity","seed"});
        validate_text(string_field(f,"input"),8000);
        if(!f.contains("voice")) bad("voice required");
        if(f.contains("instructions") && f.contains("instruction")) bad("ambiguous instructions");
        for(auto key:{"instruction","instructions","emotion"}) validate_text(string_field(f,key),2048,true);
        number(f,"intensity",0,0,5);
        if(string_field(f,"response_format","wav")!="wav") unsupported("expected PCM WAV");
        gen::speech_instruction(f);
        gen::phrases(string_field(f,"input"));
        return audio_limit;
    }
    validate_text(string_field(f,"prompt"),8000);
    auto allowed=sizes(g.role);
    if(!f.contains("size")) bad("size required");
    if(!std::count(allowed.begin(),allowed.end(),string_field(f,"size"))) unsupported("unsupported size");
    if(req.kind==Input::Image) {
        only_keys(f,{"model","prompt","negative_prompt","size","seed","n"});
        validate_text(string_field(f,"negative_prompt"),8000,true);
        if(number(f,"n",1,1,INT_MAX)!=1) unsupported("one image per request");
        return image_limit;
    }
    only_keys(f,{"model","prompt","duration_ms","size","seed","output_format"});
    if(!f.contains("duration_ms") || !f.contains("seed")) bad("duration_ms and seed required");
    auto count=frame_count(number(f,"duration_ms",0,250,4000));
    const auto format=string_field(f,"output_format","mp4");
    if(format!="mp4" && format!="rgb24") unsupported("expected mp4 or rgb24");
    if(!pending_image) {
        if(req.file.empty()) bad("input_reference required");
        if(req.file.size()>media::max_bytes) throw Error(413,"payload_too_large","input exceeds 100 MiB");
        if(req.file.size()<8 || !((req.file[0]==0xff && req.file[1]==0xd8) ||
                                  std::memcmp(req.file.data(),"\x89PNG\r\n\x1a\n",8)==0))
            throw Error(415,"unsupported_media","expected PNG or JPEG");
    }
    auto [w,h]=dimensions(f);
    return format=="rgb24"?uint64_t(w)*h*3*count.output:video_limit;
}
Json memory_plan(const Generator& g,const Input& req,int reserve) {
    uint64_t weights=0,largest=0;
    for(auto& file:g.manifest.at("files")) {
        auto n=file.at("bytes").get<uint64_t>();
        weights+=n;
        largest=std::max(largest,n);
    }
    // Mapped files can be paged out. Count the active tile separately from
    // uncompressed work areas, including the condition and scheduler state.
    uint64_t workspace=0;
    if(req.kind==Input::Speech) workspace=1536*mib+audio_limit*2;
    else {
        auto [w,h]=dimensions(req.fields);
        if(req.kind==Input::Video) {
            const auto n=frame_count(req.fields.at("duration_ms").get<int>()).inference;
            workspace=(w==544 && h==544?4608:7168)*mib+uint64_t(n/4+1)*(w/16)*(h/16)*85*1024;
        } else workspace=1024*mib+uint64_t(w)*h*3072;
    }
    MEMORYSTATUSEX ram{};
    ram.dwLength=sizeof ram;
    if(!GlobalMemoryStatusEx(&ram)) throw Error(503,"memory_unavailable","cannot query RAM");
    auto required=workspace+std::min(largest,512*mib);
    if(required>ram.ullAvailPhys) throw Error(503,"insufficient_ram","required bytes "+
        std::to_string(required)+", available "+std::to_string(ram.ullAvailPhys));
    Json plan={{"estimated_ram_bytes",required},{"available_ram_bytes",ram.ullAvailPhys},
               {"file_bytes",weights},{"largest_file_bytes",largest},{"gpu_reserve_bytes",reserve*mib}};
#ifdef DR_CUDA
    if(g.backend!="cpu") {
        size_t free=0,total=0;
        if(cudaMemGetInfo(&free,&total)!=cudaSuccess) { cudaGetLastError(); free=0; }
        plan["available_gpu_bytes"]=free;
        if(g.backend=="cuda" && free<=reserve*mib)
            throw Error(503,"insufficient_vram","required more than "+std::to_string(reserve*mib)+
                        " bytes, available "+std::to_string(free));
    }
#endif
    return plan;
}
}

FrameCount frame_count(int ms) {
    if(ms<250 || ms>4000) bad("duration_ms outside 250..4000");
    int t=ms*24,n=(t+999)/1000,q=t/1000,r=t%1000;
    return {std::max(9,4*((n+2)/4)+1),q+(r>500 || (r==500 && q%2))};
}
void register_generators(Config& cfg,const Json& items,const fs::path& source,std::set<std::string>& ids) {
    only_keys(items,{"tts","image","video"});
    auto base=fs::absolute(source).parent_path();
    for(const auto& [role,item]:items.items()) {
        only_keys(item,{"id","path","manifest","manifest_sha256","revision","backend","timeout_seconds"});
        auto g=std::make_shared<Generator>();
        g->id=string_field(item,"id");
        g->role=role;
        g->backend=string_field(item,"backend","auto");
        g->revision=string_field(item,"revision");
        g->timeout=number(item,"timeout_seconds",role=="video"?3600:900,1,86400);
        if(g->id.empty() || !ids.insert(g->id).second) bad("invalid or duplicate generator alias");
        try {
            g->root=(base/local(string_field(item,"path"))).lexically_normal();
            auto manifest=base/local(string_field(item,"manifest"));
            VerifiedFiles locks;
            if((g->backend!="auto" && g->backend!="cuda" && g->backend!="cpu") ||
               fs::file_size(manifest)>1024*1024 ||
               file_digest(manifest,locks,{})!=string_field(item,"manifest_sha256"))
                bad("unverified generator manifest");
            parse_manifest(*g,manifest);
        } catch(const std::exception&) {
            g->manifest=Json::object();
            g->reason="invalid_manifest";
        }
        cfg.generators.emplace(g->id,g);
    }
}
bool Generator::installed() const {
    if(!manifest.contains("files")) return false;
    for(auto& f:manifest.at("files")) {
        std::error_code ec;
        auto path=root/local(f.at("path"));
        if(!fs::is_regular_file(path,ec) || fs::file_size(path,ec)!=f.at("bytes").get<uint64_t>() || ec)
            return false;
    }
    return true;
}
Json Generator::describe() const {
    const bool present=installed();
    const std::string issue=!reason.empty()?reason:!present?"files_missing_or_wrong_size":"";
    return {{"id",id},{"role",role},{"object","model"},{"owned_by","local"},{"backend",backend},
            {"kind",kind(role)},{"revision",revision},{"repo",manifest.value("repo","")},
            {"precision",manifest.value("precision","")},{"devices",manifest.value("devices",Json::array())},
            {"speakers",manifest.value("speakers",Json::array())},{"sizes",sizes(role)},
            {"timeout_seconds",timeout},{"files_present",present},{"sha256_verified",present && verified.load()},
            {"execution_verified",present && executed.load()},{"ready",issue.empty() && verified.load()},
            {"reason",issue.empty() && !verified.load()?"pending_verification":issue}};
}

Admission admit(const Config& cfg,Input& req,bool pending_image) {
    const auto& g=lookup(cfg,req);
    auto& f=req.fields;
    if(req.kind==Input::Speech && f.contains("text")) {
        if(f.contains("input")) bad("ambiguous speech input");
        f["input"]=f.at("text");
        f.erase("text");
    }
    if(req.kind==Input::Video) {
        const auto s=string_field(f,"prompt");
        f["prompt"]=std::string(stripped(s));
    }
    auto bytes=validate(g,req,pending_image);
    f["seed"]=number(f,"seed",42,0,INT32_MAX);
    if(!g.reason.empty()) throw Error(503,g.reason,"generator unavailable");
    if(!g.installed()) throw Error(503,"model_unavailable","missing or incomplete generator files");
    return {g.timeout,bytes};
}

Output::Output(const fs::path& dir,uint64_t required) {
    std::error_code ec;
    if(fs::space(dir,ec).available<required || ec)
        throw Error(507,"storage_full","insufficient space for generation");
    unsigned char random[16];
    if(BCryptGenRandom(nullptr,random,sizeof random,BCRYPT_USE_SYSTEM_PREFERRED_RNG)<0)
        throw Error(500,"random_failed","cannot create output ID");
    std::string name="dr-";
    for(auto b:random) {
        constexpr char hex[]="0123456789abcdef";
        name+=hex[b/16]; name+=hex[b%16];
    }
    path=dir/(name+".partial");
    auto file=CreateFileW(path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(file==INVALID_HANDLE_VALUE) throw Error(507,"storage_error","cannot create output file");
    CloseHandle(file);
}
Output::~Output() {
    if(!path.empty()) { std::error_code ec; fs::remove(path,ec); }
}
void Output::publish(const fs::path& dest,bool overwrite) {
    if(!MoveFileExW(path.c_str(),dest.c_str(),MOVEFILE_WRITE_THROUGH|(overwrite?MOVEFILE_REPLACE_EXISTING:0)))
        throw Error(507,"publish_failed","cannot publish output, check path and --overwrite");
    path.clear();
}

Json synthesize(const Config& cfg,const Input& req,Progress& p,Output& out) {
    const auto& g=lookup(cfg,req);
    auto& f=req.fields;
    auto limit=validate(g,req);
    if(!g.reason.empty() || !g.installed()) throw Error(503,"model_unavailable","generator unavailable");
    p.stage="loading";
    auto start=Clock::now();
    Json info={{"model",g.id},{"revision",g.revision},{"kind",kind(g.role)},{"precision",g.manifest.at("precision")},
               {"seed",number(f,"seed",42,0,INT_MAX)},{"plan",memory_plan(g,req,cfg.reserve_mib)}};
    VerifiedFiles files;
    try {
        for(auto& file:g.manifest.at("files")) {
            if(file_digest(g.root/local(file.at("path")),files,[&]{p.check();})!=file.at("sha256"))
                throw Error(503,"hash_mismatch","generator component SHA-256 mismatch");
        }
    } catch(const Error& e) {
        if(e.status==503) { g.verified=false; g.executed=false; }
        throw;
    }
    g.verified=true;
    tensor::configure(g.backend=="auto"?tensor::Device::Auto:g.backend=="cuda"?tensor::Device::Cuda:
                      tensor::Device::Cpu,cfg.threads,cfg.reserve_mib*mib);
    const double load=elapsed(start);
    tensor::Workspace workspace([&]{p.check();});
    p.stage="conditioning";
    double encode=0;
    auto record=[&](auto fn) {
        p.check();
        auto begin=Clock::now();
        try { fn(); }
        catch(const media::WriteError&) { throw Error(507,"storage_error","cannot store generated output"); }
        encode+=elapsed(begin);
    };
    if(req.kind==Input::Speech) {
        auto samples=gen::speak(g.root,f,p,info);
        if(samples.size()>(limit-44)/2) throw Error(413,"output_limit","waveform too large");
        p.stage="encoding";
        record([&]{info["clipped_fraction"]=media::write_wav(out.path,samples,24000);});
        info["sample_rate"]=24000; info["samples"]=samples.size(); info["format"]="wav";
        out.type="audio/wav";
    } else {
        auto [w,h]=dimensions(f);
        info["width"]=w; info["height"]=h;
        if(req.kind==Input::Image) {
            auto rgb=gen::image(g.root,f,w,h,p,info);
            p.stage="encoding";
            record([&]{media::write_png(out.path,rgb,w,h);});
            out.type="image/png"; info["format"]="png";
            p.stage="verifying";
            std::ifstream png(out.path,std::ios::binary);
            std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(png),{}};
            auto decoded=media::decode(bytes);
            if(decoded.frames.size()!=1 || decoded.frames[0].width!=w || decoded.frames[0].height!=h ||
               decoded.frames[0].rgb!=rgb) throw Error(500,"verification_failed","PNG round trip failed");
        } else {
            const auto count=frame_count(f.at("duration_ms"));
            const bool raw=string_field(f,"output_format")=="rgb24";
            const auto& prompt=f.at("prompt").get_ref<const std::string&>();
            info["input_sha256"]=input_digest(req.file.data(),req.file.size());
            info["prompt_sha256"]=input_digest(prompt.data(),prompt.size());
            info["duration_ms"]=f.at("duration_ms");
            media::Options options;
            options.cancelled=[&]{return p.cancel.load() || Clock::now()>=p.deadline;};
            auto decoded=media::decode(req.file,options);
            if(!decoded.is_image || decoded.frames.size()!=1)
                throw Error(415,"unsupported_media","expected a single still image");
            const auto& frame=decoded.frames.front();
            media::VideoWriter writer(out.path,w,h,raw);
            int seen=0;
            gen::video(g.root,f,w,h,count.inference,frame.rgb,frame.width,frame.height,
                [&](std::span<const uint8_t> rgb) {
                    p.check();
                    if(++seen<=count.output) record([&]{writer.push(rgb);});
                },p,info);
            p.stage="encoding";
            if(seen!=count.inference) throw Error(500,"frame_count","incorrect number of generated frames");
            record([&]{writer.finish(count.output);});
            info["frames"]=count.output; info["inference_frames"]=count.inference; info["fps"]=24;
            info["format"]=raw?"rgb24":"mp4";
            out.type=raw?"application/octet-stream":"video/mp4";
        }
    }
    const double inference=elapsed(start)-load-encode;
    p.stage="verifying";
    auto bytes=fs::file_size(out.path);
    if(!bytes || bytes>limit) throw Error(413,"output_limit","invalid output size");
    info["bytes"]=bytes;
    info["sha256"]=file_digest(out.path,files,[&]{p.check();});
    auto stats=tensor::counters();
    info["device"]=stats.gpu_linear?(stats.cpu_linear?"hybrid":"cuda"):"cpu";
    info["metrics"]={{"load_ms",load},{"inference_ms",inference},{"encode_ms",encode},
                     {"h2d_bytes",stats.h2d},{"d2h_bytes",stats.d2h},{"peak_gpu_allocated_bytes",stats.peak_workspace},
                     {"cpu_linear",stats.cpu_linear},{"gpu_linear",stats.gpu_linear},
                     {"gpu_attention",stats.gpu_attention},{"gpu_allocations",stats.allocations}};
    g.executed=true;
    p.stage="complete";
    return info;
}
}
