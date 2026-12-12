#include "decoder.h"
#include <windows.h>
#include <algorithm>
#include <fstream>

namespace dr::gen {
namespace {
using service::Error;
using service::Json;
using service::string_field;

bool space(uint32_t cp) {
    return (cp>=9 && cp<=13) || (cp>=28 && cp<=32) || cp==0x85 || cp==0xa0 ||
           cp==0x1680 || (cp>=0x2000 && cp<=0x200a) || cp==0x2028 || cp==0x2029 ||
           cp==0x202f || cp==0x205f || cp==0x3000;
}

// The Worker slices by Python code points, including non-BMP characters.
struct Text {
    const std::string& bytes;
    std::vector<size_t> offsets;
    std::vector<uint32_t> cp;
    explicit Text(const std::string& s):bytes(s) {
        if(!s.empty() && (s.size()>INT_MAX || s.find('\0')!=s.npos ||
            !MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),int(s.size()),nullptr,0)))
            throw Error(400,"invalid_input","invalid speech text");
        for(size_t i=0;i<s.size();) {
            offsets.push_back(i);
            auto v=static_cast<uint8_t>(s[i++]);
            uint32_t c=v<128?v:v<224?v&31:v<240?v&15:v&7;
            while(i<s.size() && (s[i]&0xc0)==0x80) c=(c<<6)|(s[i++]&63);
            cp.push_back(c);
        }
        offsets.push_back(s.size());
    }
    std::string slice(size_t a,size_t b) const {return bytes.substr(offsets[a],offsets[b]-offsets[a]);}
    std::string trim() const {
        size_t a=0,b=cp.size();
        while(a<b && space(cp[a])) ++a;
        while(b>a && space(cp[b-1])) --b;
        return slice(a,b);
    }
};
}

std::vector<std::string> phrases(const std::string& text) {
    Text t(text);
    auto& cp=t.cp;
    if(std::all_of(cp.begin(),cp.end(),space)) throw Error(400,"invalid_input","speech text is empty");
    std::vector<std::string> result;
    size_t begin=0;
    while(cp.size()-begin>420) {
        size_t last_space=begin,boundary=begin;
        const auto limit=begin+420;
        for(size_t i=begin;i<limit;++i) {
            if(cp[i]==' ') last_space=i;
            if((cp[i]=='.' || cp[i]=='!' || cp[i]=='?' || cp[i]==U'。' || cp[i]==U'！' ||
                cp[i]==U'？' || cp[i]==U'…') && (i+1==limit || space(cp[i+1])))
                boundary=std::min(limit,i+2);
        }
        size_t cut=boundary>begin?boundary:last_space>begin?last_space:limit;
        size_t end=cut;
        while(end>begin && space(cp[end-1])) --end;
        if(end>begin) result.push_back(t.slice(begin,end));
        begin=cut;
        while(begin<cp.size() && space(cp[begin])) ++begin;
    }
    if(begin<cp.size()) result.push_back(t.slice(begin,cp.size()));
    return result;
}

std::string speech_instruction(const Json& f) {
    constexpr auto repo="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice";
    constexpr auto revision="0c0e3051f131929182e2c023b9537f8b1c68adfe";
    std::string speaker,manner;
    if(f.contains("voice") && f["voice"].is_object()) {
        const auto& v=f["voice"];
        service::only_keys(v,{"manner","speaker","model","modelRevision"});
        if(string_field(v,"model",repo)!=repo || string_field(v,"modelRevision",revision)!=revision)
            throw Error(422,"incompatible_voice","voice model or revision mismatch");
        speaker=string_field(v,"speaker");
        manner=string_field(v,"manner");
    } else speaker=string_field(f,"voice");
    if(speaker!="Sohee" && speaker!="sohee") throw Error(422,"unsupported_voice","expected Sohee");
    if(string_field(f,"language","ko")!="ko") throw Error(422,"unsupported_language","expected ko");
    if(f.contains("instructions") && f.contains("instruction"))
        throw Error(400,"invalid_input","duplicate instruction");
    std::string s=manner+" "+string_field(f,"instructions",string_field(f,"instruction"));
    if(f.contains("emotion") || f.contains("intensity")) {
        const auto emotion=string_field(f,"emotion");
        const int intensity=service::number(f,"intensity",-1,0,5);
        if(emotion.empty() || intensity<0) throw Error(400,"invalid_input","expected emotion and intensity");
        s+=" 감정 "+emotion+", 강도 "+std::to_string(intensity)+"/5.";
    }
    if(s.size()>4096) throw Error(413,"oversized_instruction","instruction exceeds 4096 bytes");
    return Text(s).trim();
}

Tokenizer tts::tokenizer(const std::filesystem::path& root) {
    auto config=Json::parse(std::ifstream(root/"tokenizer_config.json",std::ios::binary));
    if(config.at("tokenizer_class")!="Qwen2Tokenizer") throw std::runtime_error("Qwen3-TTS tokenizer type");
    std::vector<std::string> tokens(151936),merges;
    std::vector<int> special;
    auto vocab=Json::parse(std::ifstream(root/"vocab.json",std::ios::binary));
    for(auto& [key,id]:vocab.items()) {
        auto& slot=tokens.at(id.get<size_t>());
        if(!slot.empty() || key.empty()) throw std::runtime_error("Qwen3-TTS invalid vocabulary");
        slot=key;
    }
    for(auto& [key,entry]:config.at("added_tokens_decoder").items()) {
        int id=std::stoi(key);
        special.push_back(id);
        tokens.at(id)=entry.at("content").get<std::string>();
    }
    std::ifstream stream(root/"merges.txt");
    for(std::string line;std::getline(stream,line);)
        if(!line.empty() && !line.starts_with("#version:")) merges.push_back(std::move(line));
    Tokenizer bpe(std::move(tokens),std::move(merges),std::move(special));
    if(bpe.encode("<|im_start|>assistant\n<|im_end|>",false,true)!=std::vector<int>{151644,77091,198,151645})
        throw std::runtime_error("Qwen3-TTS role token mismatch");
    return bpe;
}
}
