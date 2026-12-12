#include "decoder.h"
#include "tensor/ops.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>

namespace dr::gen {
namespace tts {
namespace {
constexpr int hidden=2048;
constexpr auto speech_embedding="talker.model.codec_embedding.weight";

size_t projection_bytes(const Weights& weights) {
    size_t total=0;
    for(auto& e:weights.tensors())
        if(e.view.shape.size()==2 && e.name.find("embedding")==std::string::npos)
            total+=e.view.bytes();
    return total;
}

void append(Vec& x,const Vec& y) { x.insert(x.end(),y.begin(),y.end()); }

Vec embedding(const Weights& w,const std::string& name,int count,int id) {
    if(id<0 || id>=count) throw std::runtime_error("Qwen3-TTS token out of range");
    auto& table=checked(w,name,{size_t(count),hidden});
    const auto* src=table.data()+size_t(id)*hidden*2;
    Vec y(hidden);
    for(int i=0;i<hidden;++i) {
        uint16_t bits;
        std::memcpy(&bits,src+2*i,2);
        y[i]=std::bit_cast<float>(uint32_t(bits)<<16);
    }
    return y;
}

Vec project_text(const Weights& w,const std::vector<int>& ids) {
    Vec x;
    x.reserve(ids.size()*hidden);
    for(int id:ids) append(x,embedding(w,"talker.model.text_embedding.weight",151936,id));
    x=dense(w,"talker.text_projection.linear_fc1",x,hidden,hidden,true);
    silu(x);
    return dense(w,"talker.text_projection.linear_fc2",x,hidden,hidden,true);
}

struct Prompt {
    Vec x,pad;
};
Prompt condition(const Weights& w,const Tokenizer& tokenizer,const Json& model,
                 const std::string& instruction,const std::string& text) {
    const auto& c=model.at("talker_config");
    std::vector<int> ids;
    if(!instruction.empty())
        ids=tokenizer.encode("<|im_start|>user\n"+instruction+"<|im_end|>\n",false,true);
    const auto tokens=tokenizer.encode("<|im_start|>assistant\n"+text+
                                       "<|im_end|>\n<|im_start|>assistant\n",false,true);
    if(tokens.size()<9) throw service::Error(400,"invalid_input","empty token sequence");
    ids.insert(ids.end(),tokens.begin(),tokens.begin()+3);
    const size_t role=ids.size();
    std::vector<int> tags{c.at("codec_think_id"),c.at("codec_think_bos_id"),
                          c.at("codec_language_id").at("korean"),c.at("codec_think_eos_id"),
                          c.at("spk_id").at("sohee")};
    // Non-streaming CustomVoice appends all text before the first codec BOS.
    ids.insert(ids.end(),tags.size(),model.at("tts_pad_token_id").get<int>());
    tags.push_back(c.at("codec_pad_id"));
    ids.push_back(model.at("tts_bos_token_id"));
    ids.insert(ids.end(),tokens.begin()+3,tokens.end()-5);
    ids.push_back(model.at("tts_eos_token_id"));
    ids.push_back(model.at("tts_pad_token_id"));
    if(ids.size()>4096) throw service::Error(413,"oversized_input","speech token budget exceeded");
    auto x=project_text(w,ids);
    Vec pad(x.end()-hidden,x.end());
    auto codec_pad=embedding(w,speech_embedding,3072,c.at("codec_pad_id"));
    for(size_t i=role;i<ids.size();++i) {
        const auto tag=i-role<tags.size()?embedding(w,speech_embedding,3072,tags[i-role]):
            i+1==ids.size()?embedding(w,speech_embedding,3072,c.at("codec_bos_id")):codec_pad;
        for(int d=0;d<hidden;++d) x[i*hidden+d]+=tag[d];
    }
    return {std::move(x),std::move(pad)};
}

struct Sampler {
    int k;
    float temperature;
    int pick(Vec logits,std::mt19937& rng,int eos=-1) const {
        // The Talker reserves IDs 2048..3071. EOS becomes eligible after two frames.
        if(eos>=0 && size_t(eos)>=logits.size()) throw std::runtime_error("Qwen3-TTS invalid EOS");
        if(eos>=0) logits[2048]=logits[eos];
        logits.resize(eos>=0?2049:2048);
        for(float& v:logits) {
            v/=temperature;
            if(!std::isfinite(v)) throw std::runtime_error("Qwen3-TTS invalid logits");
        }
        auto sorted=logits;
        std::nth_element(sorted.begin(),sorted.begin()+k-1,sorted.end(),std::greater<float>());
        for(float& v:logits) if(v<sorted[k-1]) v=-INFINITY;
        tensor::softmax(logits.data(),int(logits.size()));
        double p=(double(rng())+0.5)/4294967296.;
        int id=0;
        for(int i=0;i<int(logits.size());++i) {
            if(logits[i]>0) id=i;
            if((p-=logits[i])<=0) break;
        }
        return id==2048?eos:id;
    }
};

struct Talker {
    const Weights& w;
    const Json& config;
    Progress& progress;
    std::mt19937 rng;
    Sampler main,sub;
    float penalty;
    int limit;

    Talker(const Weights& model,const Json& c,const Json& g,Progress& p,uint32_t seed):
        w(model),config(c),progress(p),rng(seed),
        main{g.at("top_k"),g.at("temperature")},sub{g.at("subtalker_top_k"),g.at("subtalker_temperature")},
        penalty(g.at("repetition_penalty")),limit(g.at("max_new_tokens")) {
        if(c.at("num_code_groups")!=16 || c.at("codec_eos_token_id")!=2150 ||
           c.at("codec_language_id").at("korean")!=2064 || c.at("spk_id").at("sohee")!=2864 ||
           !(main.k>=1 && main.k<=2048 && sub.k>=1 && sub.k<=2048 &&
             main.temperature>0 && sub.temperature>0 && penalty>=1 && limit>=3 && limit<=8192) ||
           g.at("do_sample")!=true || g.at("subtalker_dosample")!=true ||
           g.at("top_p")!=1 || g.at("subtalker_top_p")!=1)
            throw std::runtime_error("Qwen3-TTS incompatible generation configuration");
    }

    Vec predict(const Vec& hidden_row,Frame& frame,Vec* trace=nullptr) {
        Decoder predictor(w,"talker.code_predictor.model.",config.at("code_predictor_config"));
        auto summed=embedding(w,speech_embedding,3072,frame[0]);
        Vec input=hidden_row;
        append(input,summed);
        for(int i=0;i<15;++i) {
            progress.check();
            auto x=dense(w,"talker.code_predictor.small_to_mtp_projection",input,hidden,1024,true);
            x=predictor.forward(std::move(x),progress);
            if(x.size()>1024) x.erase(x.begin(),x.end()-1024);
            auto scores=dense(w,"talker.code_predictor.lm_head."+std::to_string(i),x,1024,2048);
            if(trace) append(*trace,scores);
            else frame[i+1]=sub.pick(std::move(scores),rng);
            input=embedding(w,"talker.code_predictor.model.codec_embedding."+std::to_string(i)+".weight",
                            2048,frame[i+1]);
            add(summed,input);
        }
        return summed;
    }

    std::vector<Frame> generate(Prompt prompt) {
        Decoder decoder(w,"talker.model.",config);
        const int eos=config.at("codec_eos_token_id");
        std::array<bool,2048> seen{};
        std::vector<Frame> result;
        Vec x=std::move(prompt.x);
        progress.stage="speech_codes";
        progress.completed=0;
        progress.total=limit;
        for(int step=0;step<limit;++step) {
            x=decoder.forward(std::move(x),progress);
            if(x.size()>hidden) x.erase(x.begin(),x.end()-hidden);
            auto scores=dense(w,"talker.codec_head",x,hidden,3072);
            for(int i=0;i<2048;++i)
                if(seen[i]) scores[i]*=scores[i]<0?penalty:1.f/penalty;
            Frame codes{};
            codes[0]=main.pick(std::move(scores),rng,step<2?-1:eos);
            if(codes[0]==eos) return result;
            seen[codes[0]]=true;
            x=predict(x,codes);
            add(x,prompt.pad);
            result.push_back(codes);
            progress.completed=step+1;
        }
        throw service::Error(422,"speech_limit","Qwen3-TTS did not emit EOS before its frame limit");
    }
};
}

Vec prefix_scores(const std::filesystem::path& root,const Json& fields,
                  std::span<const Frame> prefix,Progress& p) {
    auto model=Json::parse(std::ifstream(root/"config.json",std::ios::binary));
    auto gen=Json::parse(std::ifstream(root/"generation_config.json",std::ios::binary));
    auto& c=model.at("talker_config");
    Weights w(root/"model.safetensors");
    tensor::Bf16Cache cache(projection_bytes(w));
    Talker talker(w,c,gen,p,0);
    Decoder decoder(w,"talker.model.",c);
    auto prompt=condition(w,tokenizer(root),model,speech_instruction(fields),fields.at("input"));
    Vec scores,x=std::move(prompt.x);
    for(auto codes:prefix) {
        x=decoder.forward(std::move(x),p);
        if(x.size()>hidden) x.erase(x.begin(),x.end()-hidden);
        append(scores,dense(w,"talker.codec_head",x,hidden,3072));
        x=talker.predict(x,codes,&scores);
        add(x,prompt.pad);
    }
    return scores;
}
}

std::vector<float> speak(const std::filesystem::path& root,const service::Json& fields,
                         service::Progress& progress,service::Json& metadata) {
    using namespace tts;
    const auto parts=phrases(service::string_field(fields,"input"));
    const auto instruction=speech_instruction(fields);
    auto seed=service::number(fields,"seed",42,0,INT_MAX);
    const auto read=[&](const char* path) {return Json::parse(std::ifstream(root/path,std::ios::binary));};
    const auto model=read("config.json"),codec=read("speech_tokenizer/config.json"),gen=read("generation_config.json");
    if(model.at("tts_model_type")!="custom_voice" || model.at("tts_model_size")!="1b7" ||
       model.at("tokenizer_type")!="qwen3_tts_tokenizer_12hz" || codec.at("output_sample_rate")!=24000)
        throw std::runtime_error("Qwen3-TTS expected 1.7B CustomVoice with 12Hz tokenizer");
    progress.stage="loading";
    progress.check();
    auto bpe=tokenizer(root);
    Weights weights(root/"model.safetensors");
    tensor::Bf16Cache cache(projection_bytes(weights));
    Weights decoder(root/"speech_tokenizer"/"model.safetensors");
    Talker talker(weights,model.at("talker_config"),gen,progress,uint32_t(seed));
    Vec signal;
    size_t clipped=0;
    metadata["sample_rate"]=24000;
    metadata["speaker"]="Sohee";
    metadata["segments"]=Json::array();
    for(auto& line:parts) {
        progress.stage="conditioning";
        progress.check();
        auto codes=talker.generate(condition(weights,bpe,model,instruction,line));
        progress.stage="decoding";
        progress.total=int(codes.size());
        if(signal.size()+codes.size()*1920>((128ull<<20)-44)/2)
            throw service::Error(413,"output_limit","waveform too large");
        auto samples=decode(decoder,codec,codes,progress);
        size_t count=0;
        for(float x:samples) {
            if(!std::isfinite(x)) throw std::runtime_error("Qwen3-TTS non-finite audio");
            if(x>1.f || x< -1.f) ++count;
        }
        if(samples.empty()) throw std::runtime_error("Qwen3-TTS empty audio");
        metadata["segments"].push_back({{"start_sample",signal.size()},{"end_sample",signal.size()+samples.size()},
            {"code_frames",codes.size()},{"clipped_fraction",double(count)/double(samples.size())}});
        clipped+=count;
        append(signal,samples);
    }
    metadata["clipped_fraction"]=double(clipped)/double(signal.size());
    return signal;
}
}
