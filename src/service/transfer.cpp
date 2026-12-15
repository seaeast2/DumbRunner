#include "service.h"
#include <algorithm>
#ifdef DR_GENERATION
#include "synthesis.h"
#include "media/media.h"
#include <fstream>
#endif

namespace dr::service {
namespace {
[[noreturn]] void invalid(const char* why) { throw Error(400,"invalid_pipeline",why); }

Input::Kind operation(const Json& step) {
    auto kind=string_field(step,"kind");
    if(kind=="chat") return Input::Chat;
#ifdef DR_MEDIA
    if(kind=="transcribe") return Input::Transcribe;
    if(kind=="analyze") return Input::Analyze;
#endif
#ifdef DR_GENERATION
    if(kind=="image") return Input::Image;
    if(kind=="speech") return Input::Speech;
    if(kind=="video") return Input::Video;
#endif
    invalid("unsupported operation in this build");
}

// Only data fields accept references. A model cannot select another model,
// change sampling options, inject a new reference, or name a local file.
template<class Fields,class Visit>
void references(Input::Kind kind,Fields& fields,Visit visit) {
    auto text=[&](auto& obj,const char* key) {
        if(!obj.contains(key) || obj.at(key).is_string()) return;
        auto& value=obj.at(key);
        only_keys(value,{"$from"});
        visit(value,string_field(value,"$from"));
    };
    if(kind==Input::Chat) {
        if(!fields.contains("messages") || !fields.at("messages").is_array() ||
           fields.at("messages").empty() || fields.at("messages").size()>32)
            invalid("expected 1-32 messages");
        for(auto& message:fields.at("messages")) text(message,"content");
    } else if(kind==Input::Speech) {
        for(auto key:{"input","instruction","instructions"}) text(fields,key);
    } else {
        text(fields,"prompt");
        if(kind==Input::Image) text(fields,"negative_prompt");
    }
}

void validate_steps(const Json& body,bool uploaded) {
    only_keys(body,{"steps","timeout_ms"});
    if(!body.contains("steps") || !body.at("steps").is_array() ||
       body.at("steps").empty() || body.at("steps").size()>16) invalid("expected 1-16 steps");
    std::map<std::string,Input::Kind> sources;
    bool used_file=false;
    for(const auto& step:body.at("steps")) {
        only_keys(step,{"id","kind","fields","file"});
        auto id=string_field(step,"id");
        if(id.empty() || id.size()>64 || sources.contains(id) ||
           id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=id.npos)
            invalid("invalid or duplicate step ID");
        auto kind=operation(step);
        if(!step.contains("fields") || !step.at("fields").is_object()) invalid("expected fields object");
        references(kind,step.at("fields"),[&](const Json&,const std::string& ref) {
            if(!sources.contains(ref) || sources.at(ref)>=Input::Speech)
                invalid("expected an earlier text result");
        });
        if(kind==Input::Transcribe || kind==Input::Analyze || kind==Input::Video) {
            auto ref=string_field(step,"file");
            if(ref=="$upload") {
                if(!uploaded) invalid("missing uploaded media");
                used_file=true;
            } else {
                if(!sources.contains(ref)) invalid("expected an earlier media result");
                auto from=sources.at(ref);
                if(from<Input::Speech || (kind==Input::Video && from!=Input::Image) ||
                   (kind==Input::Transcribe && from!=Input::Speech)) invalid("incompatible media type");
            }
        } else if(step.contains("file")) invalid("unexpected file");
        if(kind==Input::Video && string_field(step.at("fields"),"output_format")=="rgb24" &&
           &step!=&body.at("steps").back()) invalid("raw frames require a final step");
        sources.emplace(id,kind);
    }
    if(uploaded && !used_file) invalid("unused upload");
}

using Catalog=std::map<std::string,std::string>;
Catalog catalog(const Config& config) {
    Catalog result;
    for(const auto& [role,e]:config.models) {
        if(!e.ready()) continue;
        if(role=="vision" || role=="speech") {
#ifdef DR_MEDIA
            result[e.id]=role=="speech"?"transcribe":"analyze";
#endif
        } else result[e.id]="chat";
    }
#ifdef DR_GENERATION
    for(const auto& [id,g]:config.generators)
        if(g->reason.empty() && g->installed()) result[id]=g->role=="tts"?"speech":g->role;
#endif
    return result;
}

// Constrain decoding to [[registered_alias, instruction, optional_parameters], ...].
// A rejected BPE candidate must not advance the parser, even across delimiters.
struct PlanPrefix {
    enum State { Begin, Step, Model, Comma, Prompt, String, Options, Object, End, Next, Done };
    State state=Begin;
    size_t count=0;
    bool escape=false,quoted=false;
    std::string alias;
    size_t length=0;
    bool consume(char c,const std::vector<std::string>& aliases) {
        if(state!=String && state!=Model && state!=Object && (c==' ' || c=='\n' || c=='\t' || c=='\r'))
            return true;
        switch(state) {
        case Begin: state=Step; return c=='[';
        case Step: state=Model; alias.clear(); return c=='[' && ++count<=8;
        case Model:
            if(alias.empty() && c==' ') return true;
            alias+=c;
            for(const auto& name:aliases) if(name.starts_with(alias)) {
                if(name==alias) state=Comma;
                return true;
            }
            return false;
        case Comma: state=Prompt; return c==',';
        case Prompt: state=String; length=0; return c=='"';
        case String:
            if(!escape && c=='"') { state=Options; return true; }
            escape=!escape && c=='\\';
            return static_cast<unsigned char>(c)>=32 && ++length<=2048;
        case Options:
            if(c==']') { state=Next; return true; }
            state=Object; length=0; return c==',';
        case Object:
            if(!length && c==' ') return true;
            if(!length++) return c=='{';
            if(quoted) {
                if(!escape && c=='"') quoted=false;
                escape=!escape && c=='\\';
                return true;
            }
            if(c=='"') quoted=true;
            if(c=='}') state=End;
            return c!='{' && c!='[' && c!=']';
        case End: state=Next; return c==']';
        case Next:
            if(c==']') { state=Done; return true; }
            state=Step; return count<8 && c==',';
        case Done: return false;
        }
        return false;
    }
};

// Build all references on the server. Model-generated strings are always
// literal data, never file paths, request IDs or nested commands.
Json expand_plan(const Json& calls,const Catalog& models,bool upload) {
    if(!calls.is_array() || calls.empty() || calls.size()>8) invalid("expected 1-8 calls");
    Json steps=Json::array();
    std::string text,media=upload?"$upload":"";
    for(const auto& call:calls) {
        // Small planners sometimes repeat the same sequence until the
        // token limit. Never execute a duplicate generated call implicitly.
        if(std::find(calls.begin(),calls.begin()+steps.size(),call)!=calls.begin()+steps.size()) break;
        if(!call.is_array() || (call.size()!=2 && call.size()!=3) ||
           !call.at(0).is_string() || !call.at(1).is_string()) invalid("invalid call");
        const auto name=call.at(0).get<std::string>();
        if(!models.contains(name)) invalid("unknown model");
        const auto& kind=models.at(name);
        const auto prompt=call.at(1).get<std::string>();
        const auto id="s"+std::to_string(steps.size()+1);
        Json f=call.size()==3?call.at(2):Json::object();
        if(!f.is_object()) invalid("invalid parameters");
        Json step={{"id",id},{"kind",kind}};
        if(kind=="analyze" || kind=="transcribe" || kind=="video") step["file"]=media;
        Json source=text.empty()?Json(prompt):Json{{"$from",text}};
        if(kind=="chat") {
            only_keys(f,{"temperature","max_tokens","seed"});
            Json messages=Json::array();
            if(!text.empty() && !prompt.empty()) messages.push_back({{"role","system"},{"content",prompt}});
            messages.push_back({{"role","user"},{"content",source}});
            f["messages"]=std::move(messages);
            if(!f.contains("max_tokens")) f["max_tokens"]=128;
        } else if(kind=="speech") {
            only_keys(f,{"voice","seed","instructions","emotion","intensity"});
            f["input"]=source;
            if(!f.contains("voice")) f["voice"]="Sohee";
        } else if(kind=="image" || kind=="video") {
            only_keys(f,{"size","seed","negative_prompt","duration_ms"});
            f["prompt"]=kind=="image"?source:Json(prompt);
            if(!f.contains("size")) f["size"]=kind=="image"?"512x512":"544x544";
            if(!f.contains("seed")) f["seed"]=42;
            if(kind=="video" && !f.contains("duration_ms")) f["duration_ms"]=1000;
        } else {
            only_keys(f,{});
            if(kind=="analyze") f["prompt"]=prompt;
        }
        if(kind!="analyze") f["model"]=name;
        step["fields"]=std::move(f);
        steps.push_back(std::move(step));
        if(kind=="chat" || kind=="transcribe" || kind=="analyze") text=id;
        else media=id;
    }
    return {{"steps",std::move(steps)}};
}

void check_plan(const Config& config,const Json& plan,bool uploaded) {
    only_keys(plan,{"steps"});
    validate_steps(plan,uploaded);
    if(plan.at("steps").size()>8) invalid("planner exceeded 8 steps");
    for(const auto& step:plan.at("steps")) {
        Input test{operation(step),step.at("fields"),{}};
        auto& f=test.fields;
        references(test.kind,f,[](Json& v,const std::string&){ v="sample"; });
        if(test.kind==Input::Chat) {
            only_keys(f,{"model","messages","temperature","max_tokens","seed"});
            auto id=string_field(f,"model");
            const Entry* found=nullptr;
            for(auto& [role,e]:config.models)
                if(role!="vision" && role!="speech" && e.id==id && e.ready()) found=&e;
            if(!found) invalid("unknown chat model");
            number(f,"max_tokens",128,1,std::min(4096,found->context));
            number(f,"seed",42,0,INT32_MAX);
            if(f.contains("temperature") && (!f.at("temperature").is_number() ||
               f.at("temperature")<0 || f.at("temperature")>2)) invalid("invalid temperature");
            auto& messages=f.at("messages");
            if(messages.size()>2) invalid("use optional system and one user message");
            for(const auto& msg:messages) {
                only_keys(msg,{"role","content"});
                if(string_field(msg,"role")!=(&msg==&messages.back()?"user":"system") ||
                   string_field(msg,"content").empty()) invalid("invalid chat message");
            }
        } else if(test.kind==Input::Transcribe) {
            only_keys(f,{"model"});
            if(string_field(f,"model")!=config.get("speech").id || !config.get("speech").ready())
                invalid("unknown speech model");
        } else if(test.kind==Input::Analyze) {
            only_keys(f,{"prompt"});
            if(!config.get("text").ready() || string_field(f,"prompt").size()>16384)
                invalid("invalid analysis request");
        }
#ifdef DR_GENERATION
        else admit(config,test,true);
#endif
    }
}

}

Json Engine::infer_plan(const Input& input,Progress& progress) {
    auto& f=input.fields;
    auto planner=string_field(f,"planner");
    auto models=catalog(config);
    if(!models.contains(planner) || models.at(planner)!="chat")
        throw Error(404,"model_not_found","unknown planner");
    std::string role;
    for(const auto& [key,e]:config.models) if(e.id==planner) role=key;
    auto check=[&]{progress.check();};
    auto& lm=load(role,check);
    std::vector<std::string> aliases;
    std::string system=R"(Plan the user's task. Return a JSON array of calls in order. Do not answer the task yourself.
Each call is ["model ID","instruction"] or ["model ID","instruction",{"parameter":value}].
Each call receives the last compatible output automatically. Use the fewest calls possible.
Chat accepts max_tokens and temperature. Image and video accept size and seed. Video also needs an image and accepts duration_ms. Speech accepts voice. Omit optional parameters unless requested.
Available models:
)";
    for(auto& [name,kind]:models) {
        aliases.push_back(Json(name).dump());
        system+=aliases.back()+" ("+kind+")\n";
    }
    system+=input.file.empty()?"No uploaded file.":"Use the uploaded media.";
    for(int attempt=0;attempt<2;++attempt) {
        PlanPrefix prefix;
        ChatOptions opts;
        opts.accept=[&](std::string_view piece) {
            if(piece.empty()) return false;
            auto candidate=prefix;
            for(char c:piece) if(!candidate.consume(c,aliases)) return false;
            prefix=std::move(candidate);
            return true;
        };
        opts.complete=[&]{return prefix.state==PlanPrefix::Done;};
        auto completion=lm.complete(string_field(f,"goal"),system,0,1024,42,check,{}, {},opts);
        try {
            auto calls=Json::parse(completion.at("text").get_ref<const std::string&>(),nullptr,false);
            auto plan=expand_plan(calls,models,!input.file.empty());
            check_plan(config,plan,!input.file.empty());
            return plan;
        } catch(const Error& e) {
            if(attempt) throw Error(422,"invalid_plan",e.what());
            system+="\nPrevious attempt rejected: "+std::string(e.what())+". Omit optional parameters.";
        }
    }
    throw Error(422,"invalid_plan","invalid planner output");
}

void validate_pipeline(const Input& input) {
    const auto& f=input.fields;
    if(!f.contains("planner")) return validate_steps(f,!input.file.empty());
    only_keys(f,{"planner","goal","plan_only","timeout_ms"});
    auto goal=string_field(f,"goal");
    if(string_field(f,"planner").empty() || goal.empty() || goal.size()>16384 ||
       (f.contains("plan_only") && !f.at("plan_only").is_boolean())) invalid("invalid planning request");
}

Json run_pipeline(Engine& engine,const Input& input,Progress& progress,
                  [[maybe_unused]] const std::filesystem::path& directory,
                  [[maybe_unused]] std::shared_ptr<Output>& output) {
    // All references are local to this queued request. Intermediate media
    // uses the same private, self-deleting spool as direct generation jobs.
    std::map<std::string,std::string> texts;
#ifdef DR_GENERATION
    std::map<std::string,std::shared_ptr<Output>> files;
#endif
    Json inferred;
    if(input.fields.contains("planner")) {
        inferred=engine.execute(input,progress);
        if(input.fields.value("plan_only",false)) return inferred;
    }
    const auto& steps=(inferred.is_null()?input.fields:inferred).at("steps");
    Json result;
    for(const auto& step:steps) {
        progress.check();
        const auto id=string_field(step,"id");
        ++progress.step;
        Input next{operation(step),step.at("fields"),{}};
        size_t expanded=0;
        references(next.kind,next.fields,[&](Json& value,const std::string& ref) {
            auto& text=texts.at(ref);
            if((expanded+=text.size())>1024*1024)
                throw Error(413,"payload_too_large","expanded text exceeds 1 MiB");
            value=text;
        });
        if(step.contains("file")) {
            auto ref=string_field(step,"file");
            if(ref=="$upload") next.file=input.file;
#ifdef DR_GENERATION
            else {
                auto& path=files.at(ref)->path;
                auto size=std::filesystem::file_size(path);
                if(size>media::max_bytes) throw Error(413,"payload_too_large","intermediate media exceeds 100 MiB");
                next.file.resize(size);
                if(!std::ifstream(path,std::ios::binary).read(reinterpret_cast<char*>(next.file.data()),size))
                    throw Error(500,"read_failed","intermediate output unavailable");
            }
#endif
        }
        progress.begin_stage("starting",0);
        std::shared_ptr<Output> artifact;
#ifdef DR_GENERATION
        if(next.generates()) {
            auto limits=admit(engine.config,next);
            progress.step_deadline=Clock::now()+std::chrono::seconds(limits.seconds);
            artifact=std::make_shared<Output>(directory,limits.bytes);
        }
#endif
        result=engine.execute(next,progress,artifact.get());
        progress.check();
        progress.step_deadline=Clock::time_point::max();
        if(&step==&steps.back()) {
            output=std::move(artifact);
            break;
        }
#ifdef DR_GENERATION
        if(artifact) {
            artifact->finish(true);
            files.emplace(id,std::move(artifact));
            continue;
        }
#endif
        auto& value=next.kind==Input::Chat?result.at("choices").at(0).at("message").at("content"):
                    result.at(next.kind==Input::Transcribe?"text":"answer");
        if(!value.is_string()) throw Error(422,"missing_text","step did not produce text");
        texts.emplace(id,value.get<std::string>());
    }
    if(!inferred.is_null()) result["pipeline"]=std::move(inferred);
    return result;
}
}
