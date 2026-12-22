#include "service.h"
#include "evidence.h"
#include "media/media.h"
#include "media/palette.h"
#include "model/whisper/whisper.h"
#include "model/qwen35_vision/vision.h"
#include "tensor/ops.h"
#include "runtime/session.h"
#include <algorithm>
#include <cmath>
#include <cctype>
#include <charconv>
#include <cstring>
#include <set>
#include <sstream>

namespace dr::service {
namespace {
using whisper::Segment;
using Segments=std::vector<Segment>;
struct Observation { int64_t ms; std::string text; };
using evidence::Source;
using evidence::synthesize;
using evidence::insufficient;

Json counters() {
    auto c=tensor::counters();
    return {{"cpu_linear",c.cpu_linear},{"gpu_linear",c.gpu_linear},{"peak_workspace",c.peak_workspace},
            {"h2d_bytes",c.h2d},{"d2h_bytes",c.d2h}};
}
std::string flat(const std::string& input) {
    std::string s;
    for(unsigned char c:input)
        if(c>=128 || std::isalnum(c)) s+=char(c<128?std::tolower(c):c);
    return s;
}
std::string phrase(const std::string& prompt) {
    for(auto [left,right]:{std::pair{"“","”"},{"\"","\""},{"‘","’"},{"'","'"}}) {
        auto p=prompt.find(left);
        if(p==std::string::npos) continue;
        p+=std::strlen(left);
        auto q=prompt.find(right,p);
        if(q!=std::string::npos) return flat(prompt.substr(p,q-p));
    }
    // Parse an unquoted phrase only when the question actually names it.
    for(auto suffix:{"이라고 말","라고 말","이라고 할 때","라고 할 때","라고 했을 때"}) {
        auto end=prompt.find(suffix);
        if(end!=std::string::npos && end) return flat(prompt.substr(0,end));
    }
    return {};
}
bool needs_sync(const std::string& s) {
    for(auto needle:{"말할 때","말했을 때","말하는 순간","발화 시","라고 할 때","라고 했을 때",
                     "말한 시점","들릴 때","말할때","말했을때","외칠 때","들린 순간","말하는 동안",
                     "when they say","when the speaker","when I say"})
        if(s.find(needle)!=std::string::npos) return true;
    return false;
}
bool shape_and_color(const std::string& question) {
    auto contains=[&](std::initializer_list<std::string_view> words) {
        return std::any_of(words.begin(),words.end(),[&](auto w){return question.find(w)!=std::string::npos;});
    };
    return contains({"색","color","colour"}) && contains({"모양","형태","shape"}) &&
           !contains({"배경색","배경의","배경과","background color","몇 개","위치","글자","문구","어디","몇 가지"});
}
// Keep shape recognition with the vision model. A two-tone figure can have
// its actual RGB measured even when the decoder misnames that color.
std::string shape_name(std::string text) {
    if(flat(text)=="원") return "원형";
    for(char& ch:text) if(ch>='A' && ch<='Z') ch=char(ch-'A'+'a');
    static constexpr std::pair<std::string_view,std::string_view> names[]={
        {"원형","원형"},{"동그라미","원형"},{"圆形","원형"},{"circle","원형"},
        {"타원형","타원형"},{"ellipse","타원형"},{"oval","타원형"},
        {"정사각형","정사각형"},{"正方形","정사각형"},{"square","정사각형"},
        {"직사각형","직사각형"},{"长方形","직사각형"},{"rectangle","직사각형"},
        {"사각형","사각형"},{"네모","사각형"},{"삼각형","삼각형"},{"세모","삼각형"},
        {"三角形","삼각형"},{"triangle","삼각형"},{"오각형","오각형"},{"pentagon","오각형"},
        {"육각형","육각형"},{"hexagon","육각형"},{"별 모양","별 모양"},{"star","별 모양"},
        {"하트","하트"},{"heart","하트"},{"마름모","마름모"},{"diamond","마름모"}
    };
    std::string_view label;
    for(size_t i=0;i<text.size();) {
        size_t width=0;
        std::string_view found;
        for(auto [word,value]:names)
            if(word.size()>width && std::string_view(text).substr(i).starts_with(word)) {
                found=value;
                width=word.size();
            }
        if(width && !label.empty() && label!=found) return {};
        if(width) label=found;
        i+=width?width:1;
    }
    return std::string(label);
}
// A single playback timestamp, e.g. 4.5초 or 1분 8초. A time range needs
// multiple observations and goes through the general evidence selector.
int64_t timestamp(const std::string& question) {
    int64_t found=-1;
    int minutes=0;
    auto s=std::string_view(question);
    while(!s.empty()) {
        auto i=s.find_first_of("0123456789");
        if(i==s.npos) break;
        s.remove_prefix(i);
        double value=0;
        auto [end,err]=std::from_chars(s.data(),s.data()+s.size(),value,std::chars_format::fixed);
        if(err!=std::errc{}) return -1;
        s.remove_prefix(end-s.data());
        while(s.starts_with(' ')) s.remove_prefix(1);
        if(s.starts_with("분")) minutes=int(std::min(1000.,value));
        if(!s.starts_with("초") || s.starts_with("초간") || s.starts_with("초 동안")) continue;
        if(found>=0) return -1;
        found=minutes*60000+int64_t(std::llround(std::min(1e6,value)*1000));
    }
    return found;
}
Json transcript(const Segments& segments,const std::string& format,const std::string& lang,double duration) {
    std::string text;
    Json items=Json::array();
    for(auto& s:segments) {
        if(!text.empty()) text+=" ";
        text+=s.text;
        items.push_back({{"id",items.size()},{"start",s.start_ms/1000.},{"end",s.end_ms/1000.},{"text",s.text}});
    }
    if(format=="json") return {{"text",text}};
    return {{"task","transcribe"},{"text",text},{"language",lang},{"duration",duration},{"segments",items}};
}
// A language instruction can precede the sentence in the same ASR segment.
// Split only explicit Korean translation imperatives. Leave the transcript
// unchanged and keep the full user question when the command comes last.
std::pair<std::string,std::string> voice_prompt(const std::string& question) {
    static constexpr std::pair<std::string_view,std::string_view> languages[]={
        {"영어로","English"},{"일본어로","Japanese"},{"중국어로","Chinese"},
        {"프랑스어로","French"},{"스페인어로","Spanish"},{"독일어로","German"},
        {"한국어로","Korean"}
    };
    for(auto [name,lang]:languages) {
        auto pos=question.find(name);
        if(pos==question.npos) continue;
        const auto verb=question.find("번역해",pos+name.size());
        if(verb==question.npos) continue;
        std::string_view rest(question);
        rest.remove_prefix(verb+std::string_view("번역해").size());
        auto skip=[&] {
            while(!rest.empty() && (rest.front()==' ' || rest.front()=='.' || rest.front()==',' ||
                  rest.front()=='!' || rest.front()==':' || rest.front()=='?')) rest.remove_prefix(1);
        };
        skip();
        for(std::string_view end:{"주세요","줘요","줘","주십시오"}) if(rest.starts_with(end)) {
            rest.remove_prefix(end.size());
            skip();
            break;
        }
        const auto source=rest.empty()?question:std::string(rest);
        return {source,"Translate the Korean text into "+std::string(lang)+". Reply with only the "+
                       std::string(lang)+" translation."};
    }
    return {question,"질문에 한국어 한 문장으로 답하세요. 번역은 번역문만 쓰세요. "
                     "조건에 따라 답이 다르면 추측하지 말고 필요한 정보를 질문하세요."};
}
}
Json Engine::analyze(const Input& in,Progress& progress) {
    auto started=Clock::now();
    Check check=[&]{progress.check();};
    // A local shared owner keeps the encoder live while the language session
    // loads, even when max_resident_models is one.
    auto prepare=[&]<class T>(const Entry& e,uint64_t required) {
        while(available_host_memory()<required) {
            if(!evict()) throw Error(503,"insufficient_ram","insufficient host memory, required bytes "+std::to_string(required));
        }
        using D=tensor::Device;
        auto d=e.backend=="auto"?D::Auto:e.backend=="cuda"?D::Cuda:e.backend=="scalar"?D::Scalar:D::Cpu;
        tensor::configure(d,config.threads,size_t(config.reserve_mib)<<20);
        auto model=std::static_pointer_cast<T>(find(e));
        if(!model) {
#ifndef _WIN32
            if(e.path.extension()!=".gguf" || !e.shard_hashes.empty())
                throw Error(400,"unsupported_format","Linux media encoders require a single GGUF");
#endif
            const auto verified=verify_file(e,check);
#ifdef _WIN32
            model=std::make_shared<T>(e.path);
#else
            model=std::make_shared<T>(std::filesystem::path("/proc/self/fd")/std::to_string(*verified.at(e.path)));
#endif
            remember(e,model,0);
        }
        return model;
    };
    if(in.file.empty()) throw Error(400,"missing_file","empty upload");
    auto& fields=in.fields;
    bool stt=in.kind==Input::Transcribe;
    if(stt) only_keys(fields,{"model","language","response_format"});
    else only_keys(fields,{"prompt","task","language"});
    const auto language=string_field(fields,"language","ko");
    const auto format=string_field(fields,"response_format","json");
    if(format!="json" && format!="verbose_json") throw Error(400,"invalid_format","use json or verbose_json");
    const auto prompt=string_field(fields,"prompt");
    auto task=string_field(fields,"task",prompt.empty()?"summary":"qa");
    bool voice=task=="voice_chat";
    if(!stt && ((task!="summary" && task!="qa" && !voice) || (task=="qa")!=!prompt.empty() ||
                prompt.size()>16384)) throw Error(400,"invalid_task","expected summary, qa with prompt or voice_chat");
    if(stt && string_field(fields,"model")!=config.get("speech").id)
        throw Error(404,"model_not_found","unregistered speech model");
    progress.stage="decode_audio";
    media::Options options;
    options.video=false;
    options.cancelled=[&]{return progress.cancel || Clock::now()>=progress.deadline;};
    auto audio=media::decode(in.file,options);
    if((stt || voice) && !audio.has_audio) throw Error(422,"no_audio","no audio track");
    if(voice && audio.has_video) throw Error(400,"expected_voice","voice_chat accepts audio only");
    Json metrics={{"audio_decode_ms",elapsed(started)}};
    Segments segments;
    if(audio.has_audio) {
        progress.stage="transcribe";
        auto t=Clock::now();
        auto& entry=config.get("speech");
        auto recognizer=prepare.operator()<whisper::Recognizer>(entry,512ull<<20);
        metrics["speech_load_ms"]=elapsed(t);
        t=Clock::now();
        segments=recognizer->transcribe(audio.pcm,language,check);
        int64_t last=0;
        for(auto& s:segments) {
            s.start_ms+=audio.audio_start_ms;
            s.end_ms+=audio.audio_start_ms;
            if(s.start_ms<last || s.end_ms<=s.start_ms || s.end_ms>audio.audio_start_ms+int64_t(audio.pcm.size()/16)+1)
                throw Error(422,"invalid_segment","invalid speech timing");
            last=s.end_ms;
        }
        metrics["speech"]=counters();
        progress.completed=int(segments.size());
        metrics["speech_ms"]=elapsed(t);
        metrics["rtf"]=elapsed(t)*16./std::max<size_t>(audio.pcm.size(),1);
        std::vector<float>().swap(audio.pcm);
    }
    if(stt) {
        auto r=transcript(segments,format,language,audio.duration_ms/1000.);
        if(format=="verbose_json") r["dr_metrics"]=metrics;
        return r;
    }
    Json result={{"answer",nullptr},{"speech",Json::array()},{"frames",Json::array()},
                 {"evidence_ids",Json::array()},{"warnings",Json::array()},
                 {"audio_index",audio.audio_index},{"video_index",audio.video_index},
                 {"duration_ms",audio.duration_ms},{"metrics",metrics}};
    auto& stats=result["metrics"];
    const bool sync=needs_sync(prompt);
    const int64_t target=audio.has_video && !audio.is_image && !sync?timestamp(prompt):-1;
    auto quoted=phrase(prompt);
    std::vector<int> matches;
    auto sID=[](size_t i){return "s"+std::to_string(i+1);};
    auto fID=[](size_t i){return "f"+std::to_string(i+1);};
    std::vector<Source> ordered;
    for(size_t i=0;i<segments.size();++i) {
        auto& s=segments[i];
        result["speech"].push_back({{"id",sID(i)},{"start_ms",s.start_ms},{"end_ms",s.end_ms},{"text",s.text}});
        ordered.push_back({sID(i),s.start_ms,s.text});
        if(!quoted.empty() && flat(s.text).find(quoted)!=std::string::npos) matches.push_back(int(i));
    }
    if(!audio.has_audio && !audio.is_image) result["warnings"].push_back({{"code","no_audio_track"}});
    if(audio.has_audio && segments.empty()) result["warnings"].push_back({{"code","no_speech"}});
    if(!audio.has_video && segments.empty()) return insufficient(result,"인식된 발화가 없습니다.");
    progress.stage="answer";
    if(voice) {
        auto question=transcript(segments,"json",language,0)["text"].get<std::string>();
        auto [input,system]=voice_prompt(question);
        auto completion=load("text",check).complete(input,system,0,128,42,check);
        result["answer"]=completion["text"];
        if(evidence::looping(completion["text"].get_ref<const std::string&>()) || completion["text"]=="") {
            result["answer"]="답변을 확정하기 어렵습니다. 필요한 조건을 조금 더 구체적으로 말씀해 주세요.";
            result["warnings"].push_back({{"code","invalid_voice_reply"}});
        }
        result["evidence_scope"]="question";
        result["warnings"].push_back({{"code","unverified_answer"},
            {"reason","인용 구간은 녹음된 질문을 가리킵니다. 답변의 사실관계는 검증되지 않았습니다."}});
        result["finish_reason"]=completion["finish_reason"];
        stats["answer"]=completion["metrics"];
        for(auto& s:ordered) result["evidence_ids"].push_back(s.id);
        return result;
    }
    if(sync && quoted.empty() && segments.size()==1) matches.push_back(0);
    std::vector<Observation> observations;
    bool reliable=audio.reliable_timing;
    if(audio.has_video) {
        progress.stage="decode_frames";
        options.video=true;
        options.audio=false;
        if(target>=0) {
            options.focus_ms.push_back(target);
            result["requested_ms"]=target;
        }
        for(int i:matches) {
            auto& s=segments[i];
            options.focus_ms.push_back((s.start_ms+s.end_ms)/2);
            options.focus_ms.push_back(s.end_ms-1);
        }
        auto t=Clock::now();
        auto video=media::decode(in.file,options);
        stats["video_decode_ms"]=elapsed(t);
        reliable=reliable && video.reliable_timing;
        result["duration_ms"]=std::max(audio.duration_ms,video.duration_ms);
        auto& entry=config.get("vision");
        t=Clock::now();
        auto encoder=prepare.operator()<vision::Encoder>(entry,1024ull<<20);
        stats["vision_load_ms"]=elapsed(t);
        auto& lm=load("text",check);
        if(lm.model.arch!="qwen35" || lm.model.width!=1024)
            throw Error(422,"model_mismatch","incorrect vision and language pair");
        t=Clock::now();
        progress.stage="observe";
        size_t index=0;
        std::string visual_prompt=audio.is_image && !prompt.empty()?
            "Answer the following question in Korean using only visible details. Be specific.\n"+prompt:
            "이 화면에 실제로 보이는 내용을 한국어로 한 문장으로 설명해 주세요. 주요 물체의 색과 모양을 구체적으로 적어 주세요.";
        bool endpoints=prompt.find("처음")!=std::string::npos && prompt.find("마지막")!=std::string::npos;
        if(!audio.is_image && !sync && target<0 && !endpoints && !prompt.empty())
            visual_prompt="Describe only what is visible in this single frame, in one Korean sentence. Focus on details useful to answer: "+prompt;
        std::vector<uint8_t> last_frame;
        int last_width=0;
        for(auto& frame:video.frames) {
            check();
            Json colors=Json::array();
            auto swatches=media::palette(frame);
            for(const auto& color:swatches) {
                colors.push_back({{"rgb",color.rgb},{"name",color.name},{"percent",color.percent},{"border",color.border}});
            }
            std::string measured;
            if(audio.is_image && !sync && swatches.size()==2 && swatches[0].percent+swatches[1].percent>=95 &&
               swatches[0].border!=swatches[1].border && shape_and_color(prompt)) {
                // On flat artwork, measure the non-border swatch directly.
                // Infer the object's shape from the actual image features.
                const auto& fg=swatches[swatches[0].border?1:0];
                measured=fg.name;
            }
            std::string observation;
            if(last_width==frame.width && frame.rgb==last_frame) observation=observations.back().text;
            else {
                auto features=encoder->encode(frame.rgb,frame.width,frame.height,entry.max_pixels,check);
                if(features.width!=lm.model.width) throw Error(422,"model_mismatch","unexpected projection width");
                auto answer=lm.complete(visual_prompt,{},0,audio.is_image?128:64,42,check,
                                        {0,features.rows,features.cols,features.values});
                observation=answer["text"];
                stats["frame_inference"].push_back(answer["metrics"]);
                if(!measured.empty() && !observation.empty()) {
                    auto label=shape_name(observation);
                    if(label.empty()) {
                        auto follow=lm.complete("What geometric shape is the foreground object? Reply with only the shape name in Korean.",
                                                {},0,32,42,check,{0,features.rows,features.cols,features.values});
                        stats["frame_inference"].push_back(follow["metrics"]);
                        if(follow["finish_reason"]=="stop") label=shape_name(follow["text"]);
                    }
                    if(!label.empty()) {
                        stats["foreground_color_source"]="rgb";
                        observation=measured+" "+label+"입니다.";
                    }
                }
                if(answer["finish_reason"]=="length")
                    result["warnings"].push_back({{"code","observation_truncated"},{"id",fID(index)}});
                last_width=frame.width;
                last_frame=std::move(frame.rgb);
            }
            if(observation.empty()) throw Error(422,"invalid_observation","empty visual description");
            observations.push_back({frame.pts_ms,observation});
            result["frames"].push_back({{"id",fID(index)},{"pts_ms",frame.pts_ms},{"observation",observation},
                                         {"palette",colors}});
            ordered.push_back({fID(index),frame.pts_ms,observation});
            progress.completed=int(segments.size()+(++index));
        }
        stats["vision"]=counters();
        stats["vision_ms"]=elapsed(t);
        if(target>=0) {
            if(reliable && target<video.video_end_ms)
                for(size_t i=observations.size();i>0;--i)
                    if(observations[i-1].ms<=target) {
                        result["answer"]=observations[i-1].text;
                        result["evidence_ids"].push_back(fID(i-1));
                        return result;
                    }
            return insufficient(result,"요청한 시각에 표시된 화면을 확인할 수 없습니다.");
        }
        if(audio.is_image && !sync) {
            result["answer"]=observations.front().text;
            result["evidence_ids"].push_back(fID(0));
            return result;
        }
        if(!sync && endpoints && observations.size()>=2 && reliable) {
            result["answer"]="[처음] "+observations.front().text+"\n[마지막] "+observations.back().text;
            result["evidence_ids"]=Json::array({fID(0),fID(observations.size()-1)});
            return result;
        }
    }
    progress.stage="answer";
    if(sync) {
        if(!reliable || matches.size()!=1 || !audio.has_video)
            return insufficient(result,"발화와 화면의 공통 시각을 확정할 수 없습니다.");
        int i=matches[0];
        auto& s=segments[i];
        if(!quoted.empty() && flat(s.text)!=quoted && s.end_ms-s.start_ms>2000)
            return insufficient(result,"발화 안의 단어 시각을 확정할 수 없습니다.");
        std::set<std::string> seen;
        std::string text;
        for(size_t j=0;j<observations.size();++j) {
            auto& o=observations[j];
            if(o.ms<s.start_ms || o.ms>=s.end_ms || !seen.insert(o.text).second) continue;
            if(text.empty()) result["evidence_ids"].push_back(sID(i));
            else text+=" ";
            text+=o.text;
            result["evidence_ids"].push_back(fID(j));
        }
        if(text.empty()) return insufficient(result,"해당 발화 구간에 확인 가능한 화면이 없습니다.");
        result["answer"]=text;
    } else {
        std::stable_sort(ordered.begin(),ordered.end(),[](auto& a,auto& b){return a.at<b.at;});
        if(task=="summary" && audio.has_video && reliable && evidence::brief_timeline(ordered,result))
            return result;
        synthesize(load("text",check),task=="summary"?"핵심 내용을 시간 순서로 요약해 주세요.":prompt,ordered,check,result);
    }
    stats["total_ms"]=elapsed(started);
    return result;
}
}
