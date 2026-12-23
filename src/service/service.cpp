#include "service.h"
#include "direction.h"
#include "decision.h"
#ifdef DR_GENERATION
#include "synthesis.h"
#include "media/encode.h"
#endif
#include "runtime/budget.h"
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#include <bcrypt.h>
#else
#include <openssl/evp.h>
#include <unicode/utf8.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <fstream>
#include <set>
#include <cmath>
#include <random>
#include <optional>
#include <ctime>
#ifdef DR_MEDIA
#include "media/media.h"
#endif

namespace dr::service {
namespace {
bool valid_utf8(std::string_view text) {
#ifdef _WIN32
    return text.empty() || MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,text.data(),int(text.size()),nullptr,0);
#else
    for(size_t i=0;i<text.size();) {
        UChar32 c;
        U8_NEXT(text.data(),i,text.size(),c);
        if(c<0) return false;
    }
    return true;
#endif
}
[[noreturn]] void invalid(std::string message) {
    throw Error(400,"invalid_request",std::move(message));
}
std::string sha256(std::string hash) {
    if(hash.size()!=64 || hash.find_first_not_of("0123456789abcdefABCDEF")!=std::string::npos)
        invalid("invalid model SHA-256");
    for(auto& c:hash) if(c>='A' && c<='F') c=char(c-'A'+'a');
    return hash;
}
bool sibling(const std::string& name) {
    return name.find_first_of("/\\:")==std::string::npos && name.find('\0')==std::string::npos &&
           (name.ends_with(".safetensors") || name.ends_with(".gguf"));
}
std::filesystem::path sibling_path(const Entry& entry,const std::string& name) {
    return entry.path.parent_path()/std::filesystem::path(std::u8string(name.begin(),name.end()));
}
}
std::string file_digest(const std::filesystem::path& path,VerifiedFiles& locks,const Check& poll,DigestStats* stats) {
    if(poll) poll();
#ifdef _WIN32
    // Deny writes and renames until the loader has mapped this exact file.
    HANDLE handle=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                              FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
    if(handle==INVALID_HANDLE_VALUE)
        throw Error(503,"model_unavailable","model file missing or in use");
    std::shared_ptr<void> file(handle,[](HANDLE h){CloseHandle(h);});
    if(GetFileType(handle)!=FILE_TYPE_DISK)
        throw Error(503,"model_unavailable","expected regular weight file");
    struct Hash {
        BCRYPT_HASH_HANDLE value{};
        ~Hash(){if(value)BCryptDestroyHash(value);}
    } h;
    auto check=[](NTSTATUS status){ if(status<0) throw std::runtime_error("SHA256 failed"); };
    check(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE,&h.value,nullptr,0,nullptr,0,0));
#else
    auto file=std::shared_ptr<int>(new int(-1),[](int* fd){ if(*fd>=0) close(*fd); delete fd; });
    *file=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    struct stat info{};
    if(*file<0 || fstat(*file,&info) || !S_ISREG(info.st_mode) || flock(*file,LOCK_SH|LOCK_NB))
        throw Error(503,"model_unavailable","model file missing, invalid or in use");
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> h(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    auto check=[](int ok){ if(ok!=1) throw std::runtime_error("SHA256 failed"); };
    check(h && EVP_DigestInit_ex(h.get(),EVP_sha256(),nullptr));
#endif
    std::vector<unsigned char> block(1<<20);
    for(;;) {
        auto t=stats?Clock::now():Clock::time_point{};
#ifdef _WIN32
        DWORD n=0;
        if(!ReadFile(handle,block.data(),DWORD(block.size()),&n,nullptr))
#else
        auto n=read(*file,block.data(),block.size());
        if(n<0 && errno==EINTR) continue;
        if(n<0)
#endif
            throw Error(503,"model_unavailable","cannot read model file");
        if(stats) {
            stats->read_ms+=elapsed(t);
            stats->bytes+=n;
            t=Clock::now();
        }
        if(!n) break;
#ifdef _WIN32
        check(BCryptHashData(h.value,block.data(),n,0));
#else
        check(EVP_DigestUpdate(h.get(),block.data(),n));
#endif
        if(stats) stats->hash_ms+=elapsed(t);
        if(poll) poll();
    }
    unsigned char hash[32];
#ifdef _WIN32
    locks.push_back(std::move(file));
    check(BCryptFinishHash(h.value,hash,32,0));
#else
    locks.emplace(path,std::move(file));
    check(EVP_DigestFinal_ex(h.get(),hash,nullptr));
#endif
    std::string hex;
    for(auto b:hash) {
        constexpr char digits[]="0123456789abcdef";
        hex+=digits[b/16];hex+=digits[b%16];
    }
    return hex;
}
namespace {
std::set<std::string> shard_names(const Entry& entry,const Check& poll) {
    std::set<std::string> names;
    auto reject=[] { throw Error(503,"invalid_shard_index","invalid model shard index"); };
    if(entry.path.extension()==L".json") {
        // The primary digest has already authenticated this index. Follow
        // exactly the sibling filenames referenced by its weight_map.
        std::error_code ec;
        if(std::filesystem::file_size(entry.path,ec)>100000000 || ec) reject();
        std::ifstream stream(entry.path,std::ios::binary);
        if(!stream) reject();
        auto index=Json::parse(stream,[&](int depth,Json::parse_event_t,Json&) {
            if(depth>=16) reject();
            return true;
        },false);
        if(!index.is_object() || !index.contains("weight_map") ||
           !index.at("weight_map").is_object() || index.at("weight_map").empty()) reject();
        for(const auto& value:index.at("weight_map")) {
            if(!value.is_string()) reject();
            const auto& name=value.get_ref<const std::string&>();
            if(!sibling(name) || !name.ends_with(".safetensors")) reject();
            names.insert(name);
            if(names.size()>65535) reject();
            if(poll) poll();
        }
    } else if(entry.path.extension()==L".gguf") {
        // ModelIndex accepts split GGUF only with this exact five-digit
        // suffix and cross-checks its count against the embedded split.count.
        const auto bytes=entry.path.filename().u8string();
        const std::string name(bytes.begin(),bytes.end());
        constexpr std::string_view first="-00001-of-";
        const auto marker=name.rfind(first);
        if(marker==std::string::npos || marker+first.size()+10!=name.size()) return names;
        auto digits=name.substr(marker+first.size(),5);
        if(digits.find_first_not_of("0123456789")!=std::string::npos) return names;
        int count=std::stoi(digits);
        if(count<1 || count>65535) reject();
        for(int n=2;n<=count;++n)
            names.insert(name.substr(0,marker)+"-"+std::to_string(100000+n).substr(1)+"-of-"+digits+".gguf");
    }
    return names;
}
Settings settings_for(const Model& m,const Entry& entry,const Config& config,uint64_t budget) {
    Settings s;
    s.gpu_budget=budget;
    s.threads=config.threads;
    s.ctx=std::min(m.context,entry.context);
    s.reserve=size_t(config.reserve_mib)<<20;
    if(entry.backend=="auto") s.gpu_layers=-1;
    if(entry.backend=="cuda") s.gpu_layers=int(m.layers.size());
    if(entry.backend=="scalar" || !cpu::has_avx2()) s.mode=cpu::Mode::Scalar;
    return s;
}
}
void Progress::check() const {
    if(cancel) throw Error(409,"cancelled","request cancelled");
    if(Clock::now()>=std::min(deadline,step_deadline)) throw Error(504,"deadline_exceeded","request timed out");
}
int number(const Json& j,const char* key,int fallback,int lo,int hi) {
    if(!j.contains(key)) return fallback;
    const auto& value=j.at(key);
    if(!value.is_number_integer() || value.get<double>()<lo || value.get<double>()>hi)
        invalid(std::string("out of range: ")+key);
    return value.get<int>();
}
std::string string_field(const Json& j,const char* key,const std::string& fallback) {
    if(!j.contains(key)) return fallback;
    if(!j.at(key).is_string()) invalid(std::string("expected string: ")+key);
    return j.at(key).get<std::string>();
}
void only_keys(const Json& j,std::initializer_list<std::string_view> allowed) {
    if(!j.is_object()) invalid("expected JSON object");
    for(auto& [key,value]:j.items())
        if(std::find(allowed.begin(),allowed.end(),std::string_view(key))==allowed.end())
            invalid("unsupported field");
}
bool Entry::ready() const {
    std::error_code ec;
    if(!std::filesystem::is_regular_file(path,ec)) return false;
    for(const auto& [name,_]:shard_hashes)
        if(!std::filesystem::is_regular_file(sibling_path(*this,name),ec)) return false;
    return true;
}
VerifiedFiles verify_file(const Entry& entry,const Check& check) {
    if(!entry.ready()) throw Error(503,"model_unavailable","model file missing: "+entry.id);
    VerifiedFiles locks;
    if(file_digest(entry.path,locks,check)!=entry.hash)
        throw Error(503,"hash_mismatch","invalid model SHA-256: "+entry.id);
    auto names=shard_names(entry,check);
    if(names.size()!=entry.shard_hashes.size() ||
       !std::all_of(names.begin(),names.end(),[&](const auto& n){return entry.shard_hashes.contains(n);}))
        throw Error(503,"shard_manifest_mismatch","shard_sha256 must cover every additional weight file: "+entry.id);
    for(const auto& name:names)
        if(file_digest(sibling_path(entry,name),locks,check)!=entry.shard_hashes.at(name))
            throw Error(503,"hash_mismatch","invalid model shard SHA-256: "+entry.id);
    return locks;
}
Config::Config(const std::filesystem::path& path) {
    std::ifstream file(path,std::ios::binary);
    if(!file) invalid("could not open --config");
    const auto j=Json::parse(file);
    only_keys(j,{"text","speech","vision","radio","languages","threads","reserve_mib","max_waiting",
                 "max_resident_models","resident_vram_mib",
                 "result_ttl_seconds","analysis_timeout_seconds","generators"});
    threads=number(j,"threads",4,1,64);
    reserve_mib=number(j,"reserve_mib",512,0,1048576);
    max_resident=number(j,"max_resident_models",4,1,64);
    auto limit=number(j,"resident_vram_mib",0,0,1048576);
    resident_budget=limit?uint64_t(limit)<<20:UINT64_MAX;
    max_waiting=number(j,"max_waiting",4,1,16);
    ttl=number(j,"result_ttl_seconds",600,1,86400);
    timeout=number(j,"analysis_timeout_seconds",1800,1,86400);
    std::set<std::string> names;
    auto add=[&](const std::string& role,const Json& item) {
        only_keys(item,{"id","path","sha256","shard_sha256","backend","revision","context","max_pixels","thinking_tokens"});
        auto& e=models[role];
        e.id=string_field(item,"id");
        e.backend=string_field(item,"backend","auto");
        e.revision=string_field(item,"revision");
        auto p=string_field(item,"path");
        e.hash=sha256(string_field(item,"sha256"));
        if(e.id.empty() || !names.insert(e.id).second || p.empty() || p.find('\0')!=std::string::npos)
            invalid("invalid model registration");
        if(item.contains("shard_sha256")) {
            const auto& hashes=item.at("shard_sha256");
            if(!hashes.is_object() || hashes.size()>65535) invalid("invalid shard_sha256");
            for(const auto& [name,hash]:hashes.items()) {
                if(!sibling(name) || !hash.is_string()) invalid("expected sibling shard filename and digest");
                e.shard_hashes.emplace(name,sha256(hash.get<std::string>()));
            }
        }
        if(e.backend!="auto" && e.backend!="cpu" && e.backend!="cuda" && e.backend!="scalar")
            invalid("invalid backend");
        e.path=(std::filesystem::absolute(path).parent_path()/std::filesystem::path(std::u8string(p.begin(),p.end()))).lexically_normal();
        if(role=="text" || role.starts_with("language/"))
            e.thinking_tokens=number(item,"thinking_tokens",256,0,4096);
        else if(item.contains("thinking_tokens")) invalid("thinking_tokens requires text model");
        e.context=number(item,"context",8192,128,262144);
        e.max_pixels=number(item,"max_pixels",65536,1024,1048576);
    };
    for(std::string role:{"text","speech","vision","radio"})
        if(j.contains(role)) add(role,j.at(role));
    if(j.contains("languages")) {
        const auto& more=j.at("languages");
        if(!more.is_array()) invalid("expected languages array");
        for(auto& item:more) add("language/"+string_field(item,"id"),item);
    }
#ifdef DR_GENERATION
    if(j.contains("generators")) register_generators(*this,j.at("generators"),path,names);
    if(models.empty() && generators.empty()) invalid("no models registered");
#else
    if(models.empty()) invalid("no models registered");
#endif
    if(models.contains("vision") && (!models.contains("text") || get("vision").revision.empty() ||
       get("text").revision!=get("vision").revision)) invalid("vision and language revisions must match");
}
const Entry& Config::get(const std::string& role) const {
    auto it=models.find(role);
    if(it==models.end()) throw Error(503,"model_unavailable","missing registration for "+role);
    return it->second;
}
Language::Language(const Entry& entry,const Config& config,uint64_t budget,const ModelIndex::Resolve& resolve)
    :model(ModelIndex(entry.path,resolve)),tokenizer(model.index),settings(settings_for(model,entry,config,budget)),session(model,settings) {}

size_t Language::length(const std::string& prompt,const std::string& system) const {
    return tokenizer.chat(prompt,system).size();
}
Json Language::complete(const std::string& prompt,const std::string& system,float temperature,int limit,
                        uint32_t seed,const Check& check,VisualInput image,const std::string& assistant_prefix,
                        const ChatOptions& chat) {
    const bool thinking=chat.thinking_tokens>0 && model.arch=="qwen35" && !image.rows && assistant_prefix.empty();
    auto ids=tokenizer.chat(prompt,system,thinking);
    if(image.rows) {
        if(model.arch!="qwen35" || model.rotary!=64 || !system.empty())
            throw Error(422,"model_mismatch","expected Qwen3.5 with interleaved 11/11/10 M-RoPE");
        // Special markers are chosen by the trusted template, never parsed out of the prompt.
        auto image_prefix=tokenizer.encode("<|im_start|>user\n",false,true);
        if(ids.size()<image_prefix.size() || !std::equal(image_prefix.begin(),image_prefix.end(),ids.begin()))
            throw Error(422,"template_mismatch","unexpected image chat template");
        auto marker=[&](const std::string& name) {
            auto r=tokenizer.encode(name,false,true);
            if(r.size()!=1 || tokenizer.piece(r.front(),true)!=name)
                throw Error(422,"template_mismatch","missing visual marker");
            return r.front();
        };
        image.offset=int(image_prefix.size())+1;
        std::vector<int> visual(size_t(image.rows)*image.cols+2,marker("<|image_pad|>"));
        visual.front()=marker("<|vision_start|>");
        visual.back()=marker("<|vision_end|>");
        ids.insert(ids.begin()+image_prefix.size(),visual.begin(),visual.end());
    }
    if(!assistant_prefix.empty()) {
        auto begin=tokenizer.encode(assistant_prefix,false);
        ids.insert(ids.end(),begin.begin(),begin.end());
    }
    if(limit<1 || ids.size()+limit>size_t(settings.ctx))
        throw Error(400,"context_length_exceeded","split input or reduce reserved output tokens");
    const auto prefill_start=Clock::now();
    session.reset();
    // A single entry is the LRU. It cannot survive replacing this Language,
    // switching sessions, disabling the feature, or failed generation.
    auto tentative=std::exchange(prefix,Prefix{});
    size_t reused=0;
    constexpr size_t max_prefix_bytes=128ULL<<20;
    if(!chat.scope.empty() && !image.rows && ids.size()>1 && session.placement().gpu_weights==0) {
        if(tentative.scope==chat.scope && tentative.tokens.size()<ids.size() &&
           std::equal(tentative.tokens.begin(),tentative.tokens.end(),ids.begin()) &&
           session.restore(tentative.state)) reused=tentative.tokens.size();
        if(!reused) {
            tentative={};
            const size_t n=ids.size()>128 ? ((ids.size()-1)/128)*128 : ids.size()-1;
            for(size_t i=0;i<n;i+=128) {
                if(check) check();
                session.forward(std::span<const int>(ids).subspan(i,std::min<size_t>(128,n-i)));
            }
            tentative.state=session.snapshot(max_prefix_bytes-n*sizeof(int));
            if(tentative.state.position) {
                tentative.scope=chat.scope;
                tentative.tokens.assign(ids.begin(),ids.begin()+n);
            }
        }
    } else tentative={};
    auto before=session.stats();
    Generation options;
    options.context=settings.ctx;
    options.max_new=limit;
    options.seed=seed;
    options.temperature=temperature;
    options.check=check;
    DirectionPrefix object(assistant_prefix,assistant_prefix.empty()?Json{}:Json::parse(prompt,nullptr,false));
    if(!assistant_prefix.empty()) {
        options.accept=[&](int id){return !tokenizer.is_eog(id) && object.accept(tokenizer.piece(id));};
    }
    options.stop=[&](int id){return object.complete() || tokenizer.is_eog(id);};
    ObjectPrefix action;
    if(!chat.names.empty()) {
        options.accept=[&](int id){
            if(tokenizer.is_eog(id)) return false;
            const auto old=action.bytes.size();
            if(!action.accept(tokenizer.piece(id))) return false;
            if(!action.complete) return true;
            const auto value=Json::parse(action.bytes);
            if(value.size()==2 && (value.contains("kind") && (value.at("kind")=="ask" || value.at("kind")=="final")) &&
               value.contains("text") && value.at("text").is_string() && !value.at("text").get_ref<const std::string&>().empty())
                return true;
            if(value.size()==3 && value.contains("kind") && value.at("kind")=="tool" &&
               value.contains("args") && value.at("args").is_object() && value.at("args").dump().size()<=65536 &&
               value.contains("name") && value.at("name").is_string() &&
               std::find(chat.names.begin(),chat.names.end(),value.at("name").get<std::string>())!=chat.names.end())
                return true;
            action.complete=false;
            action.bytes.resize(old);
            return false;
        };
        options.stop=[&](int){return action.complete;};
    }
    if(chat.accept) {
        options.accept=[&](int id){ return !tokenizer.is_eog(id) && chat.accept(tokenizer.piece(id)); };
        options.stop=[&](int){ return chat.complete(); };
    }
    std::string pending;
    if(chat.emit) options.emit=[&](int id,bool,const std::vector<float>&){
        pending+=tokenizer.piece(id);
        if(pending.size()>8192) throw Error(422,"invalid_output","invalid UTF-8 sequence");
        if(!pending.empty() && valid_utf8(pending)){
            chat.emit(pending);
            pending.clear();
        }
    };
    options.visual=image;
    // Keep the private prefill in this session. Never stream, cache as a reusable
    // prefix, return token IDs, or apply the answer grammar to the reasoning.
    auto input=std::span<const int>(ids).subspan(session.position());
    std::vector<int> boundary;
    size_t thought_count=0;
    if(thinking) {
        auto close=tokenizer.encode("</think>",false,true);
        auto suffix=tokenizer.encode("\n\n",false);
        if(close.size()!=1 || !tokenizer.piece(close.front()).empty())
            throw Error(422,"template_mismatch","missing thinking control token");
        const int spare=settings.ctx-int(ids.size())-limit-int(suffix.size())-1;
        if(spare<1) throw Error(400,"context_length_exceeded","reserve room for thinking");
        Generation reasoning;
        reasoning.context=settings.ctx;
        reasoning.max_new=std::min(chat.thinking_tokens,spare);
        reasoning.check=check;
        reasoning.seed=seed;
        reasoning.temperature=temperature;
        reasoning.stop=[&](int id){return id==close.front() || tokenizer.is_eog(id);};
        auto thought=generate_tokens(session,input,reasoning);
        thought_count=thought.ids.size();
        // generate_tokens leaves the last sampled token out of the KV state.
        if(thought.reason=="limit") boundary.push_back(thought.ids.back());
        boundary.push_back(close.front());
        boundary.insert(boundary.end(),suffix.begin(),suffix.end());
        input=boundary;
    }
    const double prefix_ms=elapsed(prefill_start);
    auto out=generate_tokens(session,input,options);
    out.ttft_ms+=prefix_ms;
    const auto& after=session.stats();
    auto content=assistant_prefix+tokenizer.decode(out.ids);
    // At the output cap a UTF-8 character can be split between BPE pieces.
    if(out.reason!="eos") {
        for(int i=0;i<3 && !content.empty() && !valid_utf8(content);++i) content.pop_back();
    }
    if(!content.empty() && !valid_utf8(content))
        throw Error(422,"invalid_output","invalid UTF-8 output");
    if(check) check();
    if(out.reason=="eos" || (out.reason=="limit" && chat.names.empty())) prefix=std::move(tentative);
    return {{"text",content},{"finish_reason",out.reason=="eos"?"stop":"length"},
            {"ids",out.ids},{"prompt_tokens",ids.size()},
            {"metrics",{{"thinking_tokens",thought_count},{"ttft_ms",out.ttft_ms},{"decode_ms",out.decode_ms},
                        {"reused_tokens",reused},{"prefix_bytes",prefix.state.data.size()+prefix.tokens.size()*sizeof(int)},
                        {"gpu_available_at_model_load_bytes",session.placement().available},
                        {"decode_tps",out.decode_ms>0 ? 1000.*(out.ids.size()-1)/out.decode_ms:0.},
                        {"h2d_bytes",after.h2d-before.h2d},{"d2h_bytes",after.d2h-before.d2h},
                        {"cpu_layers",session.placement().split},{"gpu_layers",model.layers.size()-session.placement().split},{"gpu_pool",after.resident}}}};
}
std::string Language::ask(const std::string& prompt,const Check& check,int limit,
                          const std::string& system,VisualInput image,Json* metrics) {
    auto result=complete(prompt,system,0,limit,42,check,image);
    if(metrics) *metrics=result.at("metrics");
    return result.at("text").get<std::string>();
}
Json Engine::models() const {
    Json data=Json::array(),memory;
    decltype(published) snapshot;
    {
        std::lock_guard lock(status_mutex);
        snapshot=published;
        memory={{"max_resident_models",config.max_resident},{"resident_gpu_bytes",pool_bytes},
                {"resident_vram_mib",config.resident_budget==UINT64_MAX?0:config.resident_budget>>20},
                {"reserve_mib",config.reserve_mib},{"evictions",evictions}};
    }
    for(const auto& [role,e]:config.models) {
#ifndef DR_MEDIA
        if(role=="speech" || role=="vision") continue;
#endif
        data.push_back({{"id",e.id},{"object","model"},{"owned_by","local"},{"role",role.starts_with("language/")?"text":role},
                        {"ready",e.ready()},{"resident",snapshot.contains(&e)},
                        {"resident_gpu_bytes",snapshot.contains(&e)?snapshot.at(&e):0},{"backend",e.backend},
                        {"sha256",e.hash},{"revision",e.revision},{"context",e.context},
                        {"decision_v1",role=="text" || role.starts_with("language/")},{"thinking_tokens",e.thinking_tokens},{"sha256_verified",snapshot.contains(&e)}});
    }
#ifdef DR_GENERATION
    for(const auto& [id,g]:config.generators) data.push_back(g->describe());
#endif
    return {{"object","list"},{"data",data},{"memory",memory}};
}
Json Engine::capabilities() const {
    Json entries=Json::array();
    for(const auto& [role,e]:config.models) {
        if(role=="speech" || role=="vision") continue;
        const bool text=role!="radio";
        entries.push_back({{"id",e.id},{"max_context",e.context},{"stream_text",text},
            {"stream_format","dr_ndjson_v1"},{"structured_output",text?"agent_action_v1":"json_object"},
            {"multi_message",text},{"native_tools",text},{"tool_format","agent_tool_v1"},
            {"prefix_cache",text && e.backend=="cpu"},{"cache_scope","session_v1"}});
    }
    return {{"version",1},{"models",entries}};
}
std::shared_ptr<void> Engine::find(const Entry& entry) {
    for(auto it=slots.begin();it!=slots.end();++it) {
        if(it->entry!=&entry) continue;
        slots.splice(slots.end(),slots,it);
        return it->model;
    }
    return {};
}
void Engine::discard(const Entry& entry) {
    for(auto it=slots.begin();it!=slots.end();++it) {
        if(it->entry!=&entry) continue;
        {
            std::lock_guard lock(status_mutex);
            published.erase(&entry);
            pool_bytes-=it->gpu;
            ++evictions;
        }
        slots.erase(it);
        break;
    }
}
bool Engine::evict(bool gpu_only) {
    for(const auto& slot:slots) {
        if(gpu_only && !slot.gpu) continue;
        discard(*slot.entry);
        return true;
    }
    return false;
}
void Engine::remember(const Entry& entry,std::shared_ptr<void> model,uint64_t bytes) {
    while(slots.size()>=config.max_resident) evict();
    slots.push_back({&entry,std::move(model),bytes});
    std::lock_guard lock(status_mutex);
    published.emplace(&entry,bytes);
    pool_bytes+=bytes;
}
void Engine::unload() {
    while(evict()) {}
}
void Engine::preload(const std::string& alias) {
    for(const auto& [role,entry]:config.models)
        if(role!="speech" && role!="vision" && entry.id==alias) {
            load(role,{});
            return;
        }
    throw Error(404,"model_not_found","expected a registered language model for preload");
}
Language& Engine::load(const std::string& role,const Check& check) {
    auto& entry=config.get(role);
    auto model=std::static_pointer_cast<Language>(find(entry));
    if(!model) {
        auto started=Clock::now();
        const auto verified=verify_file(entry,check);
        ModelIndex::Resolve resolve;
#ifndef _WIN32
        // Pin each verified inode across renames. Linux flock is advisory.
        resolve=[&verified](const std::filesystem::path& path) {
            return std::filesystem::path("/proc/self/fd")/std::to_string(*verified.at(path));
        };
#endif
        while(slots.size()>=config.max_resident) evict();
        for(;;) {
            if(check) check();
            try {
                model=std::make_shared<Language>(entry,config,config.resident_budget-pool_bytes,resolve);
                break;
            } catch(const DeviceOOM&) {
                if(!evict(true)) throw;
            } catch(const BudgetExceeded&) {
                if(!evict()) throw;
            }
        }
        remember(entry,model,model->session.stats().resident);
        text_load_ms+=elapsed(started);
    }
    active=&entry;
    device_at_load=model->session.stats().peak_gpu;
    return *model;
}
Json Engine::chat(const Json& f,const Check& check,const TextSink& emit) {
    only_keys(f,{"model","messages","temperature","max_tokens","max_completion_tokens","stream","seed","response_format","tools","dr_session","dr_thinking_tokens"});
    if(f.contains("stream") && f["stream"]!=false) invalid("streaming unavailable");
    auto alias=string_field(f,"model");
    std::string role;
    for(auto& [key,entry]:config.models)
        if(key!="vision" && key!="speech" && entry.id==alias) role=key;
    if(role.empty()) throw Error(404,"model_not_found","unregistered chat model");
    if(!f.contains("messages") || !f["messages"].is_array()) invalid("missing messages");
    auto& messages=f["messages"];
    if(messages.empty() || messages.size()>(role=="radio"?2U:32U)) invalid("invalid message count");
    std::string prompt,system;
    Json history=Json::array();
    for(size_t i=0;i<messages.size();++i) {
        const auto& msg=messages[i];
        only_keys(msg,{"content","role"});
        const auto r=string_field(msg,"role"),s=string_field(msg,"content");
        if(i+1==messages.size() && r=="user") prompt=s;
        else if(i==0 && r=="system") system=s;
        else if(role!="radio" && r==(history.size()%2==0?"user":"assistant")) history.push_back(msg);
        else invalid("unsupported role or history");
    }
    if(history.size()%2 || prompt.empty()) invalid("invalid history or missing final user");
    if(!history.empty()) prompt=Json{{"history",history},{"user",prompt}}.dump();
    if(prompt.empty() || prompt.size()+system.size()>1024*1024) invalid("invalid prompt length");
    if(f.contains("max_tokens") && f.contains("max_completion_tokens")) invalid("ambiguous output limit");
    int limit=number(f,"max_tokens",number(f,"max_completion_tokens",role=="radio"?1536:128,1,32768),1,32768);
    auto seed=number(f,"seed",int(std::random_device{}()&0x7fffffff),0,INT32_MAX);
    if(f.contains("temperature") && !f["temperature"].is_number()) invalid("invalid temperature");
    float temp=f.value("temperature",0.f);
    if(!(temp>=0 && temp<=2)) invalid("invalid temperature");
    bool structured=role=="radio";
    ChatOptions options;
    std::optional<DecisionPrefix> decision;
    if(emit && (role=="radio" || f.contains("response_format") || f.contains("tools"))) invalid("plain text streaming only");
    options.emit=emit;
    options.thinking_tokens=number(f,"dr_thinking_tokens",0,0,config.get(role).thinking_tokens);
    if(f.contains("dr_session")) {
        options.scope=string_field(f,"dr_session");
        if(role=="radio" || config.get(role).backend!="cpu" || options.scope.empty() || options.scope.size()>192 ||
           options.scope.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")!=std::string::npos)
            invalid("invalid prefix cache scope");
    }
    if(f.contains("response_format")) {
        const auto& format=f["response_format"];
        if(role!="radio" && format.contains("type") && format.at("type")=="agent_action_v1") {
            only_keys(format,{"type","names"});
            if(!format.contains("names") || !format.at("names").is_array() || format.at("names").empty() ||
               format.at("names").size()>128) invalid("expected action names");
            for(const auto& name:format.at("names")) {
                if(!name.is_string() || name.get_ref<const std::string&>().empty() ||
                    name.get_ref<const std::string&>().size()>256) invalid("invalid tool name");
                options.names.push_back(name.get<std::string>());
            }
        } else if(role!="radio" && (format==Json{{"type","knowledge_v1"}} ||
                  format==Json{{"type","replan_v1"}})) {
            decision.emplace(format.at("type")=="replan_v1");
            options.accept=[&](std::string_view piece){return decision->accept(piece);};
            options.complete=[&](){return decision->complete;};
        } else if(format!=Json{{"type","json_object"}}) invalid("unsupported response_format");
        structured=true;
    }
    if(f.contains("tools")) {
        const auto& tools=f.at("tools");
        if(options.names.empty() || !tools.is_array() || tools.size()!=options.names.size()) invalid("invalid tools");
        for(size_t i=0;i<tools.size();++i) {
            const auto& tool=tools[i];
            only_keys(tool,{"type","function"});
            if(string_field(tool,"type")!="function" || !tool.contains("function")) invalid("expected function");
            const auto& fn=tool.at("function");
            only_keys(fn,{"name","description","parameters"});
            if(fn.contains("parameters") && (!fn.at("parameters").is_object() ||
                string_field(fn.at("parameters"),"type")!="object" || fn.at("parameters").dump().size()>65536))
                invalid("expected bounded object parameters");
            if(string_field(fn,"name")!=options.names[i] || string_field(fn,"description").size()>16384)
                invalid("unexpected function");
        }
    }
    std::string assistant_prefix;
    // Only the Worker's line-direction request has this schema. Scene
    // summaries and other JSON calls retain their own instructions.
    if(role=="radio" && system.find("sourceCharacterId")!=std::string::npos &&
       system.find("\"direction\"")!=std::string::npos) {
        const auto data=Json::parse(prompt,[](int depth,Json::parse_event_t,Json&) {
            if(depth>32) invalid("excessive nesting in radio request");
            return true;
        },false);
        if(data.contains("sceneContext") && data.contains("lines") && data["lines"].is_array()) {
            // Limit the generated entries to this group's ordered IDs and
            // evidence. Never use context lines to satisfy coverage.
            assistant_prefix=R"({"lines":[)";
            system+=R"(
출력 형식 예시. 꺾쇠 안의 설명은 실제 입력과 연기 지도로 바꾸세요.
{"lines":[{"id":"<id>","direction":{"characterId":"<sourceCharacterId>","listener":"<듣는 대상>","intent":"<발화 의도>","emotion":"<감정>","intensity":2,"instruction":"<호흡과 속도, 강세를 지정하는 한국어 문장>","evidence":["<blockId>"],"review":false}}]}
입력 lines의 각 항목을 한 번씩만 작성하세요. id와 해당 항목의 blockId를 그대로 사용하세요. evidence는 비어 있지 않은 배열입니다.
listener, intent, emotion, instruction은 모두 비어 있지 않은 문자열입니다. 듣는 대상을 알 수 없으면 listener는 "불명"으로 적고 review를 true로 설정하세요.
null은 characterId에만 허용합니다. intensity는 상황에 맞는 0~5 정수, review는 true 또는 false입니다.)";
        }
    }
    // complete() tokenizes the final system prompt before reserving output.
    if(structured) system+="\nJSON 객체 하나만 출력하세요. 코드 블록이나 해설은 생략하세요.";
    auto& lm=load(role,check);
    auto r=lm.complete(prompt,system,temp,limit,uint32_t(seed),check,{},assistant_prefix,options);
    std::string content=r["text"];
    if(structured && r["finish_reason"]=="stop") {
        auto parsed=output_object(content);
        if(!parsed.is_object()) throw Error(422,"invalid_json_output","model did not return a complete JSON object");
        content=parsed.dump();
    }
    size_t in=r["prompt_tokens"],out=r["ids"].size();
    Json choice={{"index",0},{"finish_reason",r["finish_reason"]},
                 {"message",{{"role","assistant"},{"content",content}}}};
    if(f.contains("tools") && r["finish_reason"]=="stop") {
        auto action=Json::parse(content);
        if(action.at("kind")=="tool") {
            Json call={{"id","call-"+std::to_string(Clock::now().time_since_epoch().count())},{"type","function"},
                       {"function",{{"name",action.at("name")},{"arguments",action.at("args").dump()}}}};
            choice["finish_reason"]="tool_calls";
            choice["message"]={{"role","assistant"},{"content",nullptr},{"tool_calls",Json::array({call})}};
        }
    }
    return {{"id","chatcmpl-"+std::to_string(Clock::now().time_since_epoch().count())},
            {"object","chat.completion"},{"created",std::time(nullptr)},{"model",alias},
            {"choices",Json::array({choice})},{"usage",{{"prompt_tokens",in},{"completion_tokens",out},{"total_tokens",in+out}}},
            {"dr_metrics",r["metrics"]},{"dr_ids",r["ids"]}};
}
Json Engine::execute(const Input& request,Progress& progress,[[maybe_unused]] Output* output) {
    progress.check();
    const auto start=Clock::now();
    text_load_ms=0;
    active=nullptr;
    device_at_load=0;
    try {
        Json result;
#ifdef DR_GENERATION
        if(!request.generates()) clear_generation_context();
#endif
        if(request.kind==Input::Pipeline) {
            progress.stage="planning";
            return infer_plan(request,progress);
        }
        if(request.kind==Input::Chat) {
            progress.stage="chat";
            result=chat(request.fields,[&]{progress.check();},progress.emit);
        }
#ifdef DR_GENERATION
        else if(request.generates()) {
            if(!output) invalid("missing generation destination");
            for(;;) {
                progress.check();
                try {
                    result=synthesize(config,request,progress,*output);
                    break;
                } catch(const Error& e) {
                    if(e.code=="insufficient_vram" && evict(true)) continue;
                    if(e.code=="insufficient_ram" && evict()) continue;
                    throw;
                } catch(const BudgetExceeded&) {
                    if(!evict(true)) throw;
                }
            }
        }
#endif
        else {
#ifdef DR_MEDIA
            for(;;) {
                try {
                    result=analyze(request,progress);
                    break;
                } catch(const BudgetExceeded&) {
                    if(!evict(true)) throw;
                    active=nullptr;
                    device_at_load=0;
                    progress.check();
                }
            }
#else
            throw Error(501,"media_disabled","rebuild with DR_MEDIA");
#endif
        }
        progress.check();
        // Preserve the minimal {"text": ...} form of plain transcription.
        auto key=request.kind==Input::Analyze || request.generates()?"metrics":"dr_metrics";
        if(result.contains(key)) {
            auto& metrics=result[key];
            metrics["total_ms"]=elapsed(start);
            metrics["queue_ms"]=std::chrono::duration<double,std::milli>(start-progress.queued).count();
            metrics["text_load_ms"]=text_load_ms;
#ifdef _WIN32
            PROCESS_MEMORY_COUNTERS ram{};
            if(GetProcessMemoryInfo(GetCurrentProcess(),&ram,sizeof(ram))) {
                metrics["working_set_bytes"]=ram.WorkingSetSize;
                metrics["process_peak_ram_bytes"]=ram.PeakWorkingSetSize;
            }
#else
            struct rusage usage{};
            if(getrusage(RUSAGE_SELF,&usage)==0)
                metrics["process_peak_ram_bytes"]=uint64_t(usage.ru_maxrss)*1024;
            uint64_t total=0,rss=0;
            if(std::ifstream("/proc/self/statm")>>total>>rss)
                metrics["working_set_bytes"]=rss*sysconf(_SC_PAGESIZE);
#endif
            metrics["resident_gpu_bytes"]=pool_bytes;
            auto scratch=[&](const char* name)->uint64_t {
                return metrics.contains(name)?metrics.at(name).value("peak_workspace",uint64_t(0)):0;
            };
            if(!request.generates()) metrics["peak_gpu_allocated_bytes"]=pool_bytes+std::max(scratch("speech"),scratch("vision"));
            if(active) metrics["gpu_used_at_model_load_bytes"]=device_at_load;
        }
        return result;
    } catch(const Error& e) {
        if(active && e.status!=400 && e.status!=404 && e.code!="invalid_plan") discard(*active);
        throw;
#ifdef DR_GENERATION
    } catch(const media::WriteError&) {
        throw Error(507,"storage_error","cannot store generated output");
#endif
    } catch(const BudgetExceeded& e) {
        if(active) discard(*active);
        throw Error(503,"out_of_memory",e.what());
#ifdef DR_MEDIA
    } catch(const media::LimitExceeded&) {
        throw Error(413,"media_limit","decoded media exceeds limits");
    } catch(const media::Unsupported&) {
        throw Error(415,"unsupported_media","unsupported or damaged media");
#endif
    } catch(const std::invalid_argument& e) {
        if(active) discard(*active);
        throw Error(400,"invalid_request",e.what());
    } catch(...) {
        if(active) discard(*active);
        progress.check();
        throw;
    }
}
}
