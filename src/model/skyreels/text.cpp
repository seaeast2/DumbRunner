#include "pipeline.h"
#include <charconv>
#include <unordered_map>
#include <numeric>
#include <windows.h>
#pragma comment(lib,"Normaliz.lib")

namespace dr::gen::sky {
namespace {
constexpr int hidden=4096, intermediate=10240, heads=64, dim=64;
constexpr int max_tokens=512, unknown=3;
struct Piece {int id;float score;};
struct Edge {double score=-INFINITY; size_t start=0; int token=-1;};
// The reference unescapes HTML twice before folding whitespace. Handle
// numeric references plus the entities common in subtitles and directions.
string unescape(std::string_view text) {
    static const std::unordered_map<std::string_view,uint32_t> named={
        {"amp",38},{"AMP",38},{"quot",34},{"QUOT",34},{"apos",39},{"lt",60},{"LT",60},
        {"gt",62},{"GT",62},{"nbsp",160},{"ndash",8211},{"mdash",8212},{"hellip",8230},
        {"lsquo",8216},{"rsquo",8217},{"ldquo",8220},{"rdquo",8221},{"copy",169},{"reg",174}
    };
    string result;
    while(!text.empty()) {
        auto pos=text.find('&');
        result+=text.substr(0,pos);
        if(pos==text.npos) break;
        text.remove_prefix(pos+1);
        auto end=text.substr(0,33).find(';');
        if(end==text.npos) {result+='&';continue;}
        auto entity=text.substr(0,end);
        uint32_t point=0;
        if(entity.starts_with('#')) {
            entity.remove_prefix(1);
            bool hex=entity.starts_with('x') || entity.starts_with('X');
            if(hex) entity.remove_prefix(1);
            auto last=entity.data()+entity.size();
            auto parsed=std::from_chars(entity.data(),last,point,hex?16:10);
            if(parsed.ec!=std::errc{} || parsed.ptr!=last) {result+='&';continue;}
        } else if(auto found=named.find(entity);found!=named.end()) point=found->second;
        else {result+='&';continue;}
        text.remove_prefix(end+1);
        if(!point || point>0x10ffff || (point>=0xd800 && point<=0xdfff)) point=0xfffd;
        if(point<128) result+=char(point);
        else {
            if(point<2048) result+=char(0xc0|(point>>6));
            else {
                if(point<65536) result+=char(0xe0|(point>>12));
                else {result+=char(0xf0|(point>>18));result+=char(0x80|((point>>12)&63));}
                result+=char(0x80|((point>>6)&63));
            }
            result+=char(0x80|(point&63));
        }
    }
    return result;
}

// Clean valid Unicode prompts without guessing a legacy byte encoding.
string clean(const string& input) {
    const string utf8=unescape(unescape(input));
    if(utf8.empty()) return {};
    std::wstring wide(utf8.size(),L'\0');
    int size=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,utf8.data(),int(utf8.size()),wide.data(),int(wide.size()));
    require(size>0,"invalid UTF-8 prompt");
    wide.resize(size);
    size_t written=0;
    for(auto ch:wide) {
        if(ch==0xfeff || (ch<32 && (ch<9 || ch>13))) continue;
        if(ch>=0xff01 && ch<=0xff5e) ch=wchar_t(ch-0xfee0);
        if(ch>=0x2018 && ch<=0x201b) ch=L'\'';
        if(ch>=0x201c && ch<=0x201f) ch=L'"';
        wide[written++]=ch;
    }
    if(!written) return {};
    const int capacity=NormalizeString(NormalizationC,wide.data(),int(written),nullptr,0);
    require(capacity>0,"invalid prompt normalization");
    std::wstring nfc(capacity,L'\0');
    size=NormalizeString(NormalizationC,wide.data(),int(written),nfc.data(),capacity);
    require(size>0,"invalid normalized prompt");
    string result(size_t(size)*3,'\0');
    size=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,nfc.data(),size,result.data(),int(result.size()),nullptr,nullptr);
    require(size>0,"invalid prompt conversion");
    result.resize(size);
    return result;
}

int utf8_width(unsigned char c) {
    return c<0x80?1:c<0xe0?2:c<0xf0?3:4;
}
bool whitespace(std::string_view s) {
    if(s.size()==1) return s[0]==' ' || (s[0]>='\t' && s[0]<='\r');
    return s=="\xc2\xa0" || s=="\xc2\x85" || s=="　" || s=="\xe1\x9a\x80" ||
           (s>="\xe2\x80\x80" && s<="\xe2\x80\x8a") || s=="\xe2\x80\xa8" ||
           s=="\xe2\x80\xa9" || s=="\xe2\x80\xaf" || s=="\xe2\x81\x9f";
}
}

// T5TokenizerFast from the pinned repository uses Metaspace + Unigram,
// no byte fallback and a single appended EOS, including for empty text.
std::vector<int> tokenize(const Json& tokenizer,const string& input) {
    auto prompt=clean(input);
    const auto& model=tokenizer.contains("model")?tokenizer.at("model"):tokenizer;
    require(model.at("type")=="Unigram" && model.at("unk_id")==unknown &&
            model.at("byte_fallback")==false,"unexpected tokenizer");
    std::unordered_map<std::string_view,Piece> pieces;
    const auto& table=model.at("vocab");
    pieces.reserve(table.size());
    float floor=0;
    size_t longest=0;
    for(size_t id=0;id<table.size();++id) {
        const auto& name=table[id][0].get_ref<const string&>();
        const float score=table[id][1].get<float>();
        floor=std::min(floor,score);
        longest=std::max(longest,name.size());
        pieces.emplace(name,Piece{int(id),score});
    }
    std::vector<int> ids;
    string word;
    auto flush=[&] {
        if(word.empty()) return;
        std::vector<Edge> edges(word.size()+1);
        edges[0].score=0;
        for(size_t i=0;i<word.size();) {
            size_t next=i+utf8_width(uint8_t(word[i]));
            bool single=false;
            for(size_t end=next;end<=word.size() && end-i<=longest;) {
                auto it=pieces.find(std::string_view(word).substr(i,end-i));
                if(it!=pieces.end()) {
                    single|=end==next;
                    double score=edges[i].score+it->second.score;
                    if(score>edges[end].score) edges[end]={score,i,it->second.id};
                }
                if(end==word.size()) break;
                end+=utf8_width(uint8_t(word[end]));
            }
            double fallback=edges[i].score+floor-10;
            if(!single && fallback>edges[next].score) edges[next]={fallback,i,unknown};
            i=next;
        }
        std::vector<int> back;
        for(size_t i=word.size();i;i=edges[i].start) {
            require(edges[i].token>=0,"invalid segmentation");
            if(edges[i].token!=unknown || back.empty() || back.back()!=unknown) back.push_back(edges[i].token);
        }
        ids.insert(ids.end(),back.rbegin(),back.rend());
        word.clear();
    };
    std::unordered_map<std::string_view,int> added;
    if(tokenizer.contains("added_tokens"))
        for(const auto& token:tokenizer.at("added_tokens"))
            added.emplace(token.at("content").get_ref<const string&>(),token.at("id").get<int>());
    bool gap=false;
    for(size_t i=0;i<prompt.size();) {
        size_t n=utf8_width(uint8_t(prompt[i]));
        require(n<=prompt.size()-i,"truncated UTF-8");
        auto cp=std::string_view(prompt).substr(i,n);
        if(whitespace(cp)) {
            flush();
            gap=!ids.empty();
            i+=n;
            continue;
        }
        if(cp=="<" && !added.empty()) {
            auto tail=std::string_view(prompt).substr(i,32);
            auto end=tail.find('>');
            auto found=end==tail.npos?added.end():added.find(tail.substr(0,end+1));
            if(found!=added.end()) {
                // Added tokens in this snapshot do not consume adjacent spaces.
                if(gap) word="▁";
                flush();
                ids.push_back(found->second);
                gap=false;
                i+=end+1;
                continue;
            }
        }
        gap=false;
        if(cp=="▁") {flush();word="▁";}
        else {if(word.empty()) word="▁";word+=cp;}
        i+=n;
    }
    flush();
    ids.push_back(1);
    return ids;
}

int bucket(int distance) {
    int d=std::abs(distance);
    int b=d<8?d:std::min(15,8+int(8*std::log(double(d)/8)/std::log(16.0)));
    return (distance>0?16:0)+b;
}

namespace {
Vec t5_attention(const Weights& w,const string& key,Data input) {
    int n=int(input.size()/hidden);
    Vec q=w.linear(input,key+"q",hidden,hidden,false);
    Vec k=w.linear(input,key+"k",hidden,hidden,false);
    Vec v=w.linear(input,key+"v",hidden,hidden,false);
    auto bias=w.get(key+"relative_attention_bias.weight",{32,heads});
    Vec out(input.size()),scores(n);
    std::vector<int> offsets(2*n);
    for(int i=1-n;i<n;++i) offsets[n+i]=bucket(i)*heads;
    for(int i=0;i<n;++i) {
        if(i%16==0) w.progress.check();
        for(int h=0;h<heads;++h) {
            const float* qh=q.data()+i*hidden+h*dim;
            float* dst=out.data()+i*hidden+h*dim;
            for(int j=0;j<n;++j) {
                auto kh=k.data()+j*hidden+h*dim;
                // UMT5 omits the usual 1/sqrt(head_dim) factor.
                scores[j]=std::inner_product(qh,qh+dim,kh,0.f)+bias[offsets[n+j-i]+h];
            }
            tensor::softmax(scores.data(),n);
            for(int j=0;j<n;++j) {
                auto vh=v.data()+j*hidden+h*dim;
                for(int d=0;d<dim;++d) dst[d]+=scores[j]*vh[d];
            }
        }
    }
    return w.linear(out,key+"o",hidden,hidden,false);
}
}

void encode_text(const Path& root,const string& prompt,Conditions& c,Progress& p,Json& meta) {
    auto cfg=read(root/"text_encoder/config.json");
    require(cfg.at("model_type")=="umt5" && cfg.at("d_model")==hidden &&
            cfg.at("num_heads")==heads && cfg.at("num_layers")==24 &&
            cfg.at("d_ff")==intermediate,"Unsupported UMT5 config");
    auto ids=tokenize(read(root/"tokenizer/tokenizer.json"),prompt);
    meta["prompt_tokens"]=ids.size();
    meta["truncated_tokens"]=ids.size()>max_tokens?ids.size()-max_tokens:0;
    if(ids.size()>max_tokens) {ids.resize(max_tokens);ids.back()=1;}
    Weights w(root/"text_encoder/model.safetensors.index.json",p);
    auto table=w.get("shared.weight",{256384,hidden});
    auto embed=[&](Vec& v,int id) {
        require(id>=0 && id<256384,"token out of range");
        auto row=table.subspan(size_t(id)*hidden,hidden);
        v.insert(v.end(),row.begin(),row.end());
    };
    for(auto id:ids) embed(c.text,id);
    embed(c.blank,1);
    // Interleave the two prompts by layer. Both use only valid keys, then
    // pad hidden states with zeros for the fixed 512-token cross-attention.
    p.total=24;
    p.completed=0;
    for(int i=0;i<24;++i) {
        const auto block="encoder.block."+to_string(i)+".layer.";
        for(auto state:{&c.text,&c.blank}) {
            auto& x=*state;
            auto norm=x;
            rms(norm,w.get(block+"0.layer_norm.weight",{hidden}));
            add(x,t5_attention(w,block+"0.SelfAttention.",norm));
            norm=x;
            rms(norm,w.get(block+"1.layer_norm.weight",{hidden}));
            auto ff=block+"1.DenseReluDense.";
            auto gate=w.linear(norm,ff+"wi_0",hidden,intermediate,false);
            gelu(gate,true);
            auto values=w.linear(norm,ff+"wi_1",hidden,intermediate,false);
            for(size_t j=0;j<gate.size();++j) gate[j]*=values[j];
            add(x,w.linear(gate,ff+"wo",intermediate,hidden,false));
        }
        p.completed=i+1;
    }
    for(auto state:{&c.text,&c.blank}) {
        rms(*state,w.get("encoder.final_layer_norm.weight",{hidden}));
        state->resize(hidden*max_tokens);
    }
}
} // namespace dr::gen::sky
