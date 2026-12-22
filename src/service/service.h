#pragma once
#include "generation.h"
#include <json.hpp>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
#include <list>
#include <memory>
#include <mutex>

namespace dr::service {
using Json=nlohmann::json;
// A valid, but incomplete, object may stop inside a number, escape, or
// UTF-8 codepoint. Syntax errors before EOF reject only the new candidate.
struct ObjectPrefix {
    std::string bytes;
    bool complete=false;
    bool accept(std::string_view piece) {
        if(complete || piece.empty() || piece.find('\0')!=piece.npos) return false;
        auto size=bytes.size();
        bytes+=piece;
        try {
            auto value=Json::parse(bytes);
            if(value.is_object()) return complete=true;
        } catch(const Json::parse_error& e) {
            if(e.id==101 && e.byte==bytes.size()+1) return true;
        } catch(const Json::out_of_range&) {
            // Non-finite numeric literal.
        }
        bytes.resize(size);
        return false;
    }
};
// The radio client accepts a single JSON object inside an optional Markdown
// fence. Do not extract fragments from prose or repair incomplete output.
inline Json output_object(std::string_view text) {
    auto trim=[](std::string_view s) {
        auto pos=s.find_first_not_of(" \t\r\n");
        if(pos==s.npos) return std::string_view{};
        return s.substr(pos,s.find_last_not_of(" \t\r\n")-pos+1);
    };
    text=trim(text);
    if(text.starts_with("```") && text.ends_with("```") && text.size()>=6) {
        text.remove_prefix(3);
        text.remove_suffix(3);
        if(text.starts_with("json")) text.remove_prefix(4);
        text=trim(text);
    }
    if(text.empty() || text.front()!='{' || text.back()!='}') return {};
    return Json::parse(text,nullptr,false);
}
using Clock=std::chrono::steady_clock;
using Check=std::function<void()>;
using TextSink=std::function<void(const std::string&)>;
struct ChatOptions {
    TextSink emit;
    int thinking_tokens=0;
    std::string scope;
    std::vector<std::string> names;
    std::function<bool(std::string_view)> accept;
    std::function<bool()> complete;
};
struct Error : std::runtime_error {
    int status;
    std::string code;
    Error(int status_,std::string code_,std::string message):
        std::runtime_error(message),status(status_),code(std::move(code_)) {}
};
struct Input {
    enum Kind { Chat, Transcribe, Analyze, Pipeline, Speech, Image, Video } kind;
    bool generates() const { return kind>=Speech; }
    Json fields=Json::object();
    std::vector<uint8_t> file;
};
struct Progress {
    TextSink emit;
    bool http=false;
    std::atomic<bool> cancel=false;
    std::atomic<const char*> stage="queued";
    std::atomic<int> completed=0;
    std::atomic<int> total=0;
    Clock::time_point queued=Clock::now();
    Clock::time_point deadline=Clock::time_point::max();
    Clock::time_point step_deadline=Clock::time_point::max();
    std::atomic<size_t> step=0;
    void check() const;
    // A client may poll while a new stage maps its weights. Publish the
    // stage name and its counters together, before that work starts.
    struct Snapshot { const char* stage; int completed,total; };
    void begin_stage(const char* name,int count) {
        std::lock_guard guard(transition);
        completed=0;
        total=count;
        stage=name;
    }
    Snapshot snapshot() const {
        std::lock_guard guard(transition);
        return {stage.load(),completed.load(),total.load()};
    }
private:
    mutable std::mutex transition;
};
struct Entry {
    std::filesystem::path path;
    std::string id,hash,backend,revision;
    std::map<std::string,std::string> shard_hashes;
    int context=0,max_pixels=0,thinking_tokens=0;
    bool ready() const;
};
struct Generator;
struct Output;
struct Config {
    std::map<std::string,Entry> models;
#ifdef DR_GENERATION
    std::map<std::string,std::shared_ptr<Generator>> generators;
#endif
    int threads,reserve_mib,max_waiting,ttl,timeout;
    size_t max_resident;
    uint64_t resident_budget;
    explicit Config(const std::filesystem::path& path);
    const Entry& get(const std::string& role) const;
};
struct Language {
    Model model;
    Tokenizer tokenizer;
    Settings settings;
    Session session;
    struct Prefix {
        std::string scope;
        std::vector<int> tokens;
        Session::Snapshot state;
    } prefix;
    explicit Language(const Entry& entry,const Config& config,uint64_t budget=UINT64_MAX,
                      const ModelIndex::Resolve& resolve={});
    size_t length(const std::string& prompt,const std::string& system={}) const;
    std::string ask(const std::string& prompt,const Check& check,int limit=96,
                    const std::string& system={},VisualInput image={},Json* metrics=nullptr);
    Json complete(const std::string& prompt,const std::string& system,float temperature,int limit,
                  uint32_t seed,const Check& check,VisualInput image={},const std::string& assistant_prefix={},
                  const ChatOptions& chat={});
};
struct Engine {
    const Config config;
    explicit Engine(const std::filesystem::path& path):config(path){}
    Json execute(const Input& request,Progress& progress,Output* output=nullptr);
    Json models() const;
    Json capabilities() const;
    void preload(const std::string& alias);
    Json infer_plan(const Input& input,Progress& progress);
    void unload();
private:
    // Only the inference worker mutates the LRU. Readers use the published
    // byte counts, never the mutable sessions or their CUDA resources.
    struct Slot {
        const Entry* entry;
        std::shared_ptr<void> model;
        uint64_t gpu;
    };
    std::list<Slot> slots;
    mutable std::mutex status_mutex;
    std::map<const Entry*,uint64_t> published;
    uint64_t pool_bytes=0,evictions=0;
    std::shared_ptr<void> find(const Entry& entry);
    void remember(const Entry& entry,std::shared_ptr<void> model,uint64_t bytes);
    bool evict(bool gpu_only=false);
    void discard(const Entry& entry);
    const Entry* active=nullptr;
    uint64_t device_at_load=0;
    double text_load_ms=0;
    Language& load(const std::string& role,const Check& check);
    Json chat(const Json& fields,const Check& check,const TextSink& emit);
#ifdef DR_MEDIA
    Json analyze(const Input& input,Progress& progress);
#endif
};
void validate_pipeline(const Input& input);
Json run_pipeline(Engine& engine,const Input& input,Progress& progress,
                  const std::filesystem::path& directory,std::shared_ptr<Output>& output);
// Keep the read-only handles alive until the model loader has opened its mappings.
#ifdef _WIN32
using VerifiedFiles = std::vector<std::shared_ptr<void>>;
#else
using VerifiedFiles = std::map<std::filesystem::path,std::shared_ptr<int>>;
#endif
struct DigestStats {
    uint64_t bytes=0;
    double read_ms=0,hash_ms=0;
};
std::string file_digest(const std::filesystem::path& path,VerifiedFiles& locks,const Check& check,
                        DigestStats* stats=nullptr);
[[nodiscard]] VerifiedFiles verify_file(const Entry& entry,const Check& check={});
int number(const Json& fields,const char* key,int fallback,int lo,int hi);
void only_keys(const Json& fields,std::initializer_list<std::string_view> allowed);
std::string string_field(const Json& j,const char* key,const std::string& fallback={});
inline double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
#ifdef DR_SERVER
void serve(Engine& engine,const std::string& address,int port);
#endif
}
