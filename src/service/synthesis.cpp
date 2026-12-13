#include "synthesis.h"
#include "media/encode.h"
#include "media/media.h"
#include "model/qwen3_tts/tts.h"
#include "model/diffusion/image.h"
#include "model/skyreels/video.h"
#include "model/skyreels/umt5.h"
#include "tensor/ops.h"
#include <windows.h>
#include <psapi.h>
#include <bcrypt.h>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#ifdef DR_CUDA
#include <cuda_runtime_api.h>
#endif

namespace dr::service {
namespace fs=std::filesystem;

// A cached digest is valid only while these exact deny-write/deny-delete
// handles remain open. Ordinary timestamps and lengths cannot prove identity.
struct Verification {
    VerifiedFiles files,dirs;
    std::vector<fs::path> paths;
    uint64_t ttl=0;
    bool pinned=false;
    enum class Identity { Same, Changed, Unsupported };

    bool pin_directories() {
        std::set<fs::path> seen;
        for(auto& path:paths) {
            if(GetDriveTypeW(path.root_path().c_str())!=DRIVE_FIXED) return false;
            for(auto dir=path.parent_path();dir!=dir.root_path();dir=dir.parent_path()) {
                if(!seen.insert(dir).second) break;
                // Attribute-only opens do not participate in Windows share
                // checks. Request directory read access to deny renames.
                HANDLE h=CreateFileW(dir.c_str(),FILE_LIST_DIRECTORY|FILE_READ_ATTRIBUTES,FILE_SHARE_READ|FILE_SHARE_WRITE,
                                     nullptr,OPEN_EXISTING,FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
                if(h==INVALID_HANDLE_VALUE) return false;
                dirs.emplace_back(h,[](HANDLE handle){ CloseHandle(handle); });
                FILE_ATTRIBUTE_TAG_INFO attributes{};
                if(!GetFileInformationByHandleEx(h,FileAttributeTagInfo,&attributes,sizeof attributes) ||
                   (attributes.FileAttributes&FILE_ATTRIBUTE_REPARSE_POINT)) return false;
            }
        }
        return true;
    }
    Identity identity() const {
        if(paths.empty() || files.size()!=paths.size()) return Identity::Changed;
        for(size_t i=0;i<files.size();++i) {
            HANDLE h=CreateFileW(paths[i].c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                                 FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
            if(h==INVALID_HANDLE_VALUE) return Identity::Changed;
            FILE_ID_INFO old{},now{};
            FILE_ATTRIBUTE_TAG_INFO attributes{};
            bool comparable=GetFileInformationByHandleEx(h,FileAttributeTagInfo,&attributes,sizeof attributes) &&
                      !(attributes.FileAttributes&FILE_ATTRIBUTE_REPARSE_POINT) &&
                      GetFileInformationByHandleEx(files[i].get(),FileIdInfo,&old,sizeof old) &&
                      GetFileInformationByHandleEx(h,FileIdInfo,&now,sizeof now);
            CloseHandle(h);
            if(!comparable) return Identity::Unsupported;
            if(old.VolumeSerialNumber!=now.VolumeSerialNumber ||
               std::memcmp(&old.FileId,&now.FileId,sizeof old.FileId)!=0)
                return Identity::Changed;
        }
        return Identity::Same;
    }
};
namespace {
constexpr uint64_t mib=1ull<<20;
constexpr uint64_t image_limit=12000000;
constexpr uint64_t video_limit=256*mib;
constexpr uint64_t audio_limit=128*mib;

bool enabled(const char* option,bool fallback=false) {
    char value[8]{};
    size_t size=0;
    if(getenv_s(&size,value,sizeof(value),option)!=0) return false;
    return size?size==2 && value[0]=='1':fallback;
}
uint64_t setting(const char* option,uint64_t fallback,uint64_t limit) {
    char value[32]{};
    size_t size=0;
    if(getenv_s(&size,value,sizeof value,option)!=0 || size<2) return fallback;
    char* end=nullptr;
    const auto n=std::strtoull(value,&end,10);
    return *end || n>limit?fallback:n;
}
struct ProcessSample {
    DWORD faults=0;
    uint64_t reads=0,working_set=0;
    bool has_memory=false,has_io=false;
    ProcessSample() {
        PROCESS_MEMORY_COUNTERS memory{};
        IO_COUNTERS io{};
        has_memory=GetProcessMemoryInfo(GetCurrentProcess(),&memory,sizeof memory)!=FALSE;
        has_io=GetProcessIoCounters(GetCurrentProcess(),&io)!=FALSE;
        working_set=memory.WorkingSetSize;
        faults=memory.PageFaultCount;
        reads=io.ReadTransferCount;
    }
    void append(const ProcessSample& before,Json& j) const {
        if(has_memory && before.has_memory) {
            j["working_set_before_bytes"]=before.working_set;
            j["working_set_after_bytes"]=working_set;
            j["process_page_faults"]=faults-before.faults;
        }
        // Windows process I/O includes cache hits. This is not physical disk traffic.
        if(has_io && before.has_io) j["process_read_bytes"]=reads-before.reads;
    }
};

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
    Json plan={{"file_bytes",weights},{"largest_file_bytes",largest},{"gpu_reserve_bytes",reserve*mib}};
    uint64_t available_gpu=0;
#ifdef DR_CUDA
    if(g.backend!="cpu") {
        const auto started=Clock::now();
        size_t free=0,total=0;
        auto status=cudaMemGetInfo(&free,&total);
        if(status!=cudaSuccess) { cudaGetLastError(); free=total=0; }
        available_gpu=free;
        plan["gpu_init_ms"]=elapsed(started);
        plan["available_gpu_bytes"]=free;
        plan["total_gpu_bytes"]=total;
        if(g.backend=="cuda" && free<=reserve*mib)
            throw Error(503,"insufficient_vram","required more than "+std::to_string(reserve*mib)+
                        " bytes, available "+std::to_string(free));
    }
#endif
    // Mapped files can be paged out. Model stages have disjoint lifetimes.
    // Account for host-side fallback even while a CUDA path is requested.
    uint64_t workspace=0;
    if(req.kind==Input::Speech) workspace=1536*mib+audio_limit*2;
    else {
        auto [w,h]=dimensions(req.fields);
        if(req.kind==Input::Video) {
            const auto n=frame_count(req.fields.at("duration_ms").get<int>()).inference;
            const uint64_t area=uint64_t(w)*h,tokens=area/256*(n/4+1),d=1536,latent=4*tokens*64;
            // Count two past planes per causal/temporal convolution in Wan.
            // Encoder and decoder own separate histories, never both at once.
            const uint64_t enc_history=8*(area*(3+4*96)+area/4*(96+3*192)+
                area/16*(192+3*384+192)+area/64*(4*384+384+4*384+384));
            const uint64_t dec_history=8*(area*7*96+area/4*6*192+
                area/16*(192+5*384+384)+area/64*(16+4*384+6*384+384));
            const uint64_t packed_vae=512*mib,active_vae=4*area*96*5+128*mib+packed_vae;
            const uint64_t contexts=4*(2*512*4096+257*1280);
            const uint64_t vae_gpu=4*area*96*3+64*mib;
            const uint64_t usable=available_gpu>reserve*mib?available_gpu-reserve*mib:0;
            const uint64_t row=4*d*tokens;
            const uint64_t tile=4*std::min<uint64_t>(tokens,1024)*8960;
            const uint64_t umt5_gpu=4ull*(4096*10240+1024*(4096+10240)+10240);
            Json stages=Json::object();
            uint64_t peak_gpu=0;
            auto stage=[&](const char* name,uint64_t host,uint64_t gpu,uint64_t matrices=0) {
                workspace=std::max(workspace,host);
                const auto cache=std::min(matrices,usable>gpu?usable-gpu:0);
                peak_gpu=std::max(peak_gpu,gpu+cache);
                stages[name]={{"ram_bytes",host},{"gpu_workspace_bytes",gpu},
                              {"gpu_weight_budget_bytes",cache},{"gpu_target_bytes",gpu+cache}};
            };
            stage("umt5",1024*mib+contexts,umt5_gpu);
            stage("clip",512*mib+contexts,64*mib);
            stage("vae_encode",enc_history+active_vae+contexts+latent,vae_gpu);
            stage("vae_decode",dec_history+active_vae+latent,vae_gpu);
            stages["vae_encode"]["history_bytes"]=enc_history;
            stages["vae_decode"]["history_bytes"]=dec_history;

            char value[32]{};
            size_t length=0;
            const bool legacy=getenv_s(&length,value,sizeof value,"DR_SKY_PATH")==0 &&
                              std::string_view(value)=="legacy";
            const bool host_cross=legacy || std::string_view(value)=="self" || std::string_view(value)=="residual";
            const uint64_t blocks=host_cross?0:setting("DR_SKY_KV_BLOCKS",30,30);
            const uint64_t key_limit=legacy?0:setting("DR_SKY_KEY_TILE",tokens>16384?4096:0,65536);
            const uint64_t key_tile=key_limit?std::min(tokens,key_limit):tokens;
            const uint64_t keys=std::max<uint64_t>(512,key_tile);
            const uint64_t kv=4*blocks*1281*2*d;
            const uint64_t projection=4*2*d*8960,conditions=4*(2*512+2*512+257)*d;
            const uint64_t scratch=112*mib;
            // Match SkyRunner::Impl::plan. All FP32 slots through kvArea are
            // multiples of 256 bytes. The score, partial state and error flag
            // each have their own aligned reservation.
            auto rounded=[](uint64_t bytes){return (bytes+255)&~uint64_t(255);};
            auto queries=[&](uint64_t limit){return std::min(tokens,std::max<uint64_t>(1,limit/4/12/keys));};
            auto scores_for=[&](uint64_t q){return rounded(4*q*12*keys);};
            auto query_storage=[&](uint64_t q){return rounded(4*q*d)+rounded(4*q*4*12);};
            auto arena=[&](uint64_t rows,uint64_t cached_kv,uint64_t limit) {
                const auto q=queries(limit);
                return 5*row+4*(128*tokens+6*d+30*(18*d+8960)+rows*8960)+
                       projection+conditions+cached_kv+scores_for(q)+query_storage(q)+rounded(4);
            };
            const uint64_t query=queries(64*mib);
            const uint64_t scores=scores_for(query);
            const uint64_t runner=arena(std::min<uint64_t>(tokens,1024),kv,64*mib)+scratch;
            const uint64_t host_tiles=std::max<uint64_t>(2*row+scores+8*query*d,projection+tile+8*1024*d);
            const uint64_t gpu=legacy?std::max<uint64_t>(768*mib,host_tiles):runner;
            const uint64_t matrix_limit=4*(30*2*d*8960+(300-4*blocks)*d*d);
            const uint64_t cap=legacy?matrix_limit:std::min(matrix_limit,setting("DR_SKY_CACHE_MIB",8192,65536)*mib);
            stage("diffusion",8*row+9*latent+tile+contexts+256*mib,gpu,cap);
            stages["diffusion"]["key_tile"]=key_tile;
            stages["diffusion"]["query_tile"]=query;
            stages["diffusion"]["gpu_matrix_cap_bytes"]=cap;
            stages["diffusion"]["gpu_arena_bytes"]=legacy?0:runner-scratch;
            stages["diffusion"]["components"]={{"qkv_bytes",3*row},{"activation_bytes",2*row},
                {"attention_scores_bytes",scores},{"query_tile_bytes",legacy?8*query*d:query_storage(query)},
                {"ffn_tile_bytes",tile},
                {"condition_bytes",conditions},{"condition_cache_bytes",kv},{"projection_buffer_bytes",projection},
                {"patch_scratch_bytes",scratch},{"scheduler_and_latents_bytes",9*latent}};
            // The fully resident path can shrink its FFN and score tiles
            // before falling back to the host-interfaced CUDA projections.
            // Their attention fallback keeps one query, K/V, output, partial,
            // a score and a float4 softmax state per head at minimum.
            const uint64_t streamed_attention=4*(5*d+5*12);
            const uint64_t resident_min=arena(64,0,4*mib)+scratch;
            stages["diffusion"]["gpu_resident_minimum_bytes"]=resident_min;
            stages["diffusion"]["gpu_streamed_attention_minimum_bytes"]=streamed_attention;
            plan["tokens"]=tokens;
            plan["stages"]=std::move(stages);
            plan["gpu_target_with_reserve_bytes"]=peak_gpu+reserve*mib;
            plan["gpu_tiling_or_fallback_expected"]=available_gpu>0 && peak_gpu>usable;
            // A tiled, uncached linear operation still needs its input,
            // one weight row, bias and one output column. The largest such
            // inputs are the 1024-row FFN contraction and the first VAE
            // shortcut at half resolution in each spatial dimension.
            const uint64_t ffn_min=4*(1024*8960+1024+8960+1);
            const uint64_t vae_min=4*(area/4*96+area/4+96+1);
            const uint64_t minimum=std::max({streamed_attention,ffn_min,vae_min})+reserve*mib;
            plan["gpu_minimum_with_reserve_bytes"]=minimum;
            if(g.backend=="cuda" && minimum>available_gpu)
                throw Error(503,"insufficient_vram","required bytes "+std::to_string(minimum)+
                            ", available "+std::to_string(available_gpu));
        } else workspace=1024*mib+uint64_t(w)*h*3072;
    }
    MEMORYSTATUSEX ram{};
    ram.dwLength=sizeof ram;
    if(!GlobalMemoryStatusEx(&ram)) throw Error(503,"memory_unavailable","cannot query RAM");
    auto required=workspace+std::min(largest,512*mib);
    if(required>ram.ullAvailPhys) throw Error(503,"insufficient_ram","required bytes "+
        std::to_string(required)+", available "+std::to_string(ram.ullAvailPhys));
    plan["estimated_ram_bytes"]=required;
    plan["available_ram_bytes"]=ram.ullAvailPhys;
    plan["mapped_window_bytes"]=std::min(largest,512*mib);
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
            g->manifest_path=(base/local(string_field(item,"manifest"))).lexically_normal();
            g->manifest_sha256=string_field(item,"manifest_sha256");
            VerifiedFiles locks;
            if((g->backend!="auto" && g->backend!="cuda" && g->backend!="cpu") ||
               fs::file_size(g->manifest_path)>1024*1024 ||
               file_digest(g->manifest_path,locks,{})!=g->manifest_sha256)
                bad("unverified generator manifest");
            parse_manifest(*g,g->manifest_path);
        } catch(const std::exception&) {
            g->manifest=Json::object();
            g->reason="invalid_manifest";
        }
        cfg.generators.emplace(g->id,g);
    }
}
void Generator::invalidate_locked() const {
    if(role=="video" && cached) gen::sky::clear_blank_cache();
    cached.reset();
    expires=Clock::time_point::max();
    executed=unpinned=false;
}
void Generator::release() const {
    std::lock_guard guard(mutex);
    invalidate_locked();
}
void Generator::complete() const {
    // Keep file identity handles only. No model mapping or GPU storage is
    // needed for the Worker to check readiness of all registered generators.
    std::lock_guard guard(mutex);
    if(cached) {
        expires=Clock::now()+std::chrono::seconds(cached->ttl);
        executed=true;
    } else unpinned=true;
}
Clock::time_point Generator::expire() const {
    std::lock_guard guard(mutex);
    if(!cached || cached.use_count()!=1) return Clock::time_point::max();
    if(Clock::now()>=expires) invalidate_locked();
    return expires;
}
Clock::time_point expire_generators(const Config& cfg) {
    auto next=Clock::time_point::max();
    for(const auto& [id,g]:cfg.generators) next=std::min(next,g->expire());
    return next;
}
void clear_generation_context() { gen::sky::clear_blank_cache(); }
std::shared_ptr<const Verification> Generator::verify(const Check& poll,Json& metrics) const {
    const auto start=Clock::now();
    const bool use_cache=enabled("DR_SKY_VERIFY_CACHE",true);
    const auto ttl=setting("DR_SKY_VERIFY_TTL_SECONDS",86400,86400);
    DigestStats io;
    auto report=[&](const Verification& v,bool hit) {
        metrics={{"enabled",use_cache},{"reusable",v.pinned && use_cache},{"hit",hit},
                 {"identity_pinned",v.pinned},{"idle_ttl_seconds",v.ttl},
                 {"file_count",v.files.size()},{"read_bytes",io.bytes},
                 {"read_ms",io.read_ms},{"hash_ms",io.hash_ms},{"total_ms",elapsed(start)}};
    };
    try {
        poll();
        expire();
        std::shared_ptr<const Verification> old;
        {
            std::lock_guard guard(mutex);
            old=cached;
        }
        bool valid=old && old->ttl==ttl && old->identity()==Verification::Identity::Same;
        if(use_cache && valid) {
            poll();
            report(*old,true);
            return old;
        }
        // When only digest skipping is disabled, keep the proven identity
        // live during re-hashing. TTL zero opts out of retaining any handle.
        if(!valid) {
            release();
            old.reset();
        }
        auto current=std::make_shared<Verification>();
        auto verify_path=[&](const fs::path& path,const std::string& hash) {
            if(file_digest(path,current->files,poll,&io)!=hash)
                throw Error(503,"hash_mismatch","generator component SHA-256 mismatch");
            current->paths.push_back(path);
        };
        std::error_code ec;
        if(fs::file_size(manifest_path,ec)>1024*1024 || ec)
            throw Error(503,"invalid_manifest","generator manifest unavailable");
        verify_path(manifest_path,manifest_sha256);
        for(const auto& file:manifest.at("files"))
            verify_path(root/local(file.at("path")),file.at("sha256"));
        // Reparse points, network paths or filesystems lacking stable IDs
        // retain only this request's read handles and never skip hashing.
        current->ttl=ttl;
        if(ttl && current->pin_directories()) {
            auto identity=current->identity();
            if(identity==Verification::Identity::Changed)
                throw Error(503,"model_changed","generator component changed during verification");
            current->pinned=identity==Verification::Identity::Same;
        }
        if(!current->pinned) current->dirs.clear();
        poll();
        report(*current,false);
        {
            std::lock_guard guard(mutex);
            if(current->pinned) cached=current;
            else invalidate_locked();
        }
        return current;
    } catch(...) {
        release();
        throw;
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
    expire();
    const bool present=installed();
    std::lock_guard guard(mutex);
    if(cached && (!present || cached->identity()!=Verification::Identity::Same)) invalidate_locked();
    const bool verified=present && bool(cached);
    const std::string issue=!reason.empty()?reason:!present?"files_missing_or_wrong_size":"";
    const auto pending=unpinned?"verification_not_pinned":"pending_verification";
    return {{"id",id},{"role",role},{"object","model"},{"owned_by","local"},{"backend",backend},
            {"kind",kind(role)},{"revision",revision},{"repo",manifest.value("repo","")},
            {"precision",manifest.value("precision","")},{"devices",manifest.value("devices",Json::array())},
            {"speakers",manifest.value("speakers",Json::array())},{"sizes",sizes(role)},
            {"timeout_seconds",timeout},{"files_present",present},{"sha256_verified",verified},
            {"execution_verified",verified && executed},{"ready",issue.empty() && verified},
            {"reason",issue.empty() && !verified?pending:issue}};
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
    finish(false);
    if(!path.empty()) { std::error_code ec; fs::remove(path,ec); }
}
void Output::finish(bool success) {
    if(!pending_model) return;
    if(success) pending_model->complete();
    else pending_model->release();
    pending_verification.reset();
    pending_model.reset();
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
    if(g.role!="video") clear_generation_context();
    struct Cleanup {
        const Generator& model;
        bool keep=false;
        ~Cleanup(){ if(!keep) model.release(); }
    } cleanup{g};
    if(!g.reason.empty() || !g.installed()) throw Error(503,"model_unavailable","generator unavailable");
    p.stage="loading";
    auto start=Clock::now();
    ProcessSample initial;
    Json info={{"model",g.id},{"revision",g.revision},{"kind",kind(g.role)},{"precision",g.manifest.at("precision")},
               {"seed",number(f,"seed",42,0,INT_MAX)},{"manifest_sha256",g.manifest_sha256},
               {"plan",memory_plan(g,req,cfg.reserve_mib)}};
    p.stage="verifying_model";
    Json verification;
    ProcessSample before_hash;
    auto lease=g.verify([&]{p.check();},verification);
    ProcessSample{}.append(before_hash,verification);
    tensor::configure(g.backend=="auto"?tensor::Device::Auto:g.backend=="cuda"?tensor::Device::Cuda:
                      tensor::Device::Cpu,cfg.threads,cfg.reserve_mib*mib,p.http);
    const double load=elapsed(start);
    p.stage="conditioning";
    double encode=0;
    auto record=[&](auto fn) {
        p.check();
        auto begin=Clock::now();
        tensor::ProfileScope stage("encoding");
        try { fn(); }
        catch(const media::WriteError&) { throw Error(507,"storage_error","cannot store generated output"); }
        encode+=elapsed(begin);
    };
    {
    tensor::Workspace workspace([&]{p.check();});
    tensor::ProfileScope synthesis(kind(g.role).c_str());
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
            gen::sky::TextOptionsScope text({enabled("DR_SKY_JOINED",true),
                lease->pinned && enabled("DR_SKY_BLANK_CACHE",true),
                g.id+"/"+g.revision+"/"+g.manifest_sha256,g.backend});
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
    }
    const double inference=elapsed(start)-load-encode;
    p.stage="verifying";
    auto verify_output=Clock::now();
    auto bytes=fs::file_size(out.path);
    if(!bytes || bytes>limit) throw Error(413,"output_limit","invalid output size");
    info["bytes"]=bytes;
    VerifiedFiles files;
    info["sha256"]=file_digest(out.path,files,[&]{p.check();});
    auto stats=tensor::counters();
    info["device"]=stats.gpu_linear?(stats.cpu_linear?"hybrid":"cuda"):"cpu";
    auto& metrics=info["metrics"];
    const double output_verify_ms=elapsed(verify_output);
    metrics=tensor::stats_json();
    metrics["load_ms"]=load;
    metrics["verification"]=std::move(verification);
    metrics["gpu_init_ms"]=info.at("plan").value("gpu_init_ms",0.);
    metrics["inference_ms"]=inference;
    metrics["encode_ms"]=encode;
    metrics["output_verify_ms"]=output_verify_ms;
    ProcessSample{}.append(initial,metrics);
    p.check();
    if(p.http) {
        out.pending_model=cfg.generators.at(g.id);
        out.pending_verification=std::move(lease);
    } else g.complete();
    cleanup.keep=true;
    p.stage="complete";
    return info;
}
}
