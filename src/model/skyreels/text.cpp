#include "umt5.h"
#ifdef DR_CUDA
#include <cuda_runtime_api.h>
#endif
#include <charconv>
#include <cstring>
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

Vec umt5_detail::attention(Data q,Data k,Data v,Data bias,int count,int width,int prompt_rows,Progress& p) {
    require(count>0 && width>0 && width<=INT_MAX/count && bias.size()==32ull*count,"T5 heads");
    const int stride=count*width;
    require(q.size()==k.size() && k.size()==v.size() && q.size()%stride==0 &&
            q.size()/stride<=max_tokens+1 && prompt_rows>0 && prompt_rows<=max_tokens &&
            (q.size()/stride==size_t(prompt_rows) || q.size()/stride==size_t(prompt_rows+1)),
            "T5 condition rows");
    Vec out(q.size()),scores(prompt_rows);
    std::vector<int> offsets(2*prompt_rows);
    for(int i=1-prompt_rows;i<prompt_rows;++i) offsets[prompt_rows+i]=bucket(i)*count;
    // Never let EOS of the blank condition participate in the prompt's
    // relative-position buckets, key set, or softmax normalization.
    for(int i=0;i<prompt_rows;++i) {
        if(i%16==0) p.check();
        for(int h=0;h<count;++h) {
            const auto channel=h*width;
            const float* query=q.data()+size_t(i)*stride+channel;
            float* dst=out.data()+size_t(i)*stride+channel;
            for(int j=0;j<prompt_rows;++j) {
                auto key=k.data()+size_t(j)*stride+channel;
                // UMT5 omits the usual 1/sqrt(head_dim) factor.
                scores[j]=std::inner_product(query,query+width,key,0.f)+bias[offsets[prompt_rows+j-i]+h];
            }
            tensor::softmax(scores.data(),prompt_rows);
            for(int j=0;j<prompt_rows;++j) {
                auto value=v.data()+size_t(j)*stride+channel;
                for(int d=0;d<width;++d) dst[d]+=scores[j]*value[d];
            }
        }
    }
    // With a single key the blank condition's softmax is exactly one.
    if(q.size()/stride>size_t(prompt_rows))
        std::copy_n(v.end()-stride,stride,out.end()-stride);
    return out;
}

namespace {
// A cold, file-backed weight matrix can fault on four distant rows at once
// when the AVX workers start. Request contiguous pages before dispatching.
// This is a hint, never a substitute for the checkpoint verification.
struct ReadAhead {
    using Fn=BOOL(WINAPI*)(HANDLE,ULONG_PTR,PWIN32_MEMORY_RANGE_ENTRY,ULONG);
    Fn prefetch=nullptr;
    double ms=0;
    uint64_t requested=0,failed=0;
    ReadAhead() {
        char value[8]{};
        size_t n=0;
        if(getenv_s(&n,value,sizeof value,"DR_SKY_PREFETCH") || (n && (n!=2 || value[0]!='1'))) return;
        auto address=GetProcAddress(GetModuleHandleW(L"kernel32.dll"),"PrefetchVirtualMemory");
        static_assert(sizeof(address)==sizeof(prefetch));
        std::memcpy(&prefetch,&address,sizeof(prefetch));
    }
    void layer(const Weights& w,const string& base) {
        if(!prefetch) return;
        auto start=service::Clock::now();
        tensor::ProfileScope scope("umt5_prefetch");
        std::vector<Data> spans;
        for(auto name:{"q","k","v","o"})
            spans.push_back(w.get(base+"0.SelfAttention."+name+".weight",{hidden,hidden}));
        for(auto name:{"wi_0","wi_1"})
            spans.push_back(w.get(base+"1.DenseReluDense."+name+".weight",{intermediate,hidden}));
        spans.push_back(w.get(base+"1.DenseReluDense.wo.weight",{hidden,intermediate}));
        std::sort(spans.begin(),spans.end(),[](auto a,auto b) {
            return std::less<const float*>{}(a.data(),b.data());
        });
        constexpr size_t chunk=(16ull<<20)/sizeof(float);
        for(auto span:spans) while(!span.empty()) {
            w.progress.check();
            auto page=span.first(std::min(span.size(),chunk));
            WIN32_MEMORY_RANGE_ENTRY range{const_cast<float*>(page.data()),page.size_bytes()};
            requested+=page.size_bytes();
            if(!prefetch(GetCurrentProcess(),1,&range,0)) failed+=page.size_bytes();
            span=span.subspan(page.size());
        }
        ms+=service::elapsed(start);
    }
};

void layer(const Weights& w,const string& block,Vec& x,int prompt_rows) {
    const int rows=int(x.size()/hidden);
    auto project=[&](Data input,const string& key,int in,int out) {
        if(rows==prompt_rows) return w.linear(input,key,in,out,false);
        w.progress.check();
        auto weights=w.get(key+".weight",{uint64_t(out),uint64_t(in)});
        require(rows==prompt_rows+1 && input.size()==size_t(rows)*in,"joined UMT5 shape");
        Vec y(size_t(rows)*out);
        tensor::linear_with_single(input.data(),weights.data(),y.data(),rows,in,out);
        return y;
    };
    Vec norm=x;
    rms(norm,w.get(block+"0.layer_norm.weight",{hidden}));
    {
        const auto key=block+"0.SelfAttention.";
        auto q=project(norm,key+"q",hidden,hidden);
        auto k=project(norm,key+"k",hidden,hidden);
        auto v=project(norm,key+"v",hidden,hidden);
        auto bias=w.get(key+"relative_attention_bias.weight",{32,heads});
        auto out=umt5_detail::attention(q,k,v,bias,heads,dim,prompt_rows,w.progress);
        add(x,project(out,key+"o",hidden,hidden));
    }
    norm=x;
    rms(norm,w.get(block+"1.layer_norm.weight",{hidden}));
    auto ff=block+"1.DenseReluDense.";
    auto gate=project(norm,ff+"wi_0",hidden,intermediate);
    gelu(gate,true);
    auto values=project(norm,ff+"wi_1",hidden,intermediate);
    for(size_t j=0;j<gate.size();++j) gate[j]*=values[j];
    add(x,project(gate,ff+"wo",intermediate,hidden));
}

string blank_device(const TextOptions& opts,int rows) {
    if(!opts.cache_blank || opts.verified_identity.empty()) return {};
    auto mode=tensor::configured_device();
    if(mode==tensor::Device::Scalar) return opts.device+"/scalar/cpu";
    if(mode==tensor::Device::Cpu) return opts.device+"/cpu";
    if(mode==tensor::Device::Auto && (rows<32 || !tensor::device_attention()))
        return opts.device+"/auto/cpu";
#ifdef DR_CUDA
    int device=0;
    if(cudaGetDevice(&device)==cudaSuccess)
        return opts.device+(mode==tensor::Device::Cuda?"/cuda:":"/auto/cuda:")+to_string(device);
    cudaGetLastError();
#endif
    return {};
}
}

void encode_text(const Path& root,const string& prompt,Conditions& c,Progress& p,Json& meta) {
    p.begin_stage("umt5",24);
    p.check();
    auto cfg=read(root/"text_encoder/config.json");
    require(cfg.at("model_type")=="umt5" && cfg.at("d_model")==hidden &&
            cfg.at("num_heads")==heads && cfg.at("num_layers")==24 &&
            cfg.at("d_ff")==intermediate,"Unsupported UMT5 config");
    auto ids=tokenize(read(root/"tokenizer/tokenizer.json"),prompt);
    meta["prompt_tokens"]=ids.size();
    meta["truncated_tokens"]=ids.size()>max_tokens?ids.size()-max_tokens:0;
    if(ids.size()>max_tokens) {ids.resize(max_tokens);ids.back()=1;}
    const auto& opts=umt5_detail::options;
    const int rows=int(ids.size()),blank_rows=opts.joined?rows+1:1;
    auto device=blank_device(opts,opts.joined?rows:1);
    umt5_detail::BlankKey key{root,opts.verified_identity,device,opts.joined,blank_rows>=4};
    uint64_t ticket=0;
    Vec blank;
    if(!device.empty()) blank=umt5_detail::blank.lookup(key,ticket);
    bool reused=!blank.empty();
    auto before=tensor::counters();
    Weights w(root/"text_encoder/model.safetensors.index.json",p);
    auto table=w.get("shared.weight",{256384,hidden});
    auto embed=[&](Vec& v,int id) {
        require(id>=0 && id<256384,"token out of range");
        auto row=table.subspan(size_t(id)*hidden,hidden);
        v.insert(v.end(),row.begin(),row.end());
    };
    Vec text;
    text.reserve((ids.size()+1)*hidden);
    for(auto id:ids) embed(text,id);
    if(!reused) embed(opts.joined?text:blank,1);
    bool consistent=true;
    ReadAhead hints;
    for(int i=0;i<24;++i) {
        const auto block="encoder.block."+to_string(i)+".layer.";
        hints.layer(w,block);
        tensor::Counters start;
        if(!device.empty() && !reused && opts.joined) start=tensor::counters();
        {
            tensor::ProfileScope profile("umt5_layer",-1,i,opts.joined && !reused?"joined":"prompt");
            layer(w,block,text,rows);
        }
        if(!reused && !opts.joined) {
            if(!device.empty()) start=tensor::counters();
            tensor::ProfileScope profile("umt5_layer",-1,i,"blank");
            layer(w,block,blank,1);
        }
        if(!reused && !device.empty()) {
            auto end=tensor::counters();
            consistent&=device.ends_with("cpu")?end.gpu_linear==start.gpu_linear:end.cpu_linear==start.cpu_linear;
        }
        p.completed=i+1;
    }
    auto scale=w.get("encoder.final_layer_norm.weight",{hidden});
    rms(text,scale);
    if(!reused) {
        if(opts.joined) {
            blank.assign(text.end()-hidden,text.end());
            text.resize(text.size()-hidden);
        } else rms(blank,scale);
    }
    p.check();
    require(text.size()==ids.size()*hidden && blank.size()==hidden,"unexpected T5 output shape");
    bool stored=!reused && !device.empty() && consistent &&
                umt5_detail::blank.commit(std::move(key),ticket,blank);
    text.resize(hidden*max_tokens);
    blank.resize(hidden*max_tokens);
    c.text=std::move(text);
    c.blank=std::move(blank);
    auto after=tensor::counters();
    meta["umt5"]={{"joined",opts.joined},{"blank_cache_hit",reused},{"blank_cache_stored",stored},
                  {"prefetch_bytes",hints.requested},{"prefetch_failed_bytes",hints.failed},{"prefetch_ms",hints.ms},
                  {"projection_rows",opts.joined && !reused?rows+1:rows},
                  {"cpu_linear",after.cpu_linear-before.cpu_linear},{"gpu_linear",after.gpu_linear-before.gpu_linear},
                  {"h2d_bytes",after.h2d-before.h2d},{"d2h_bytes",after.d2h-before.d2h}};
}
} // namespace dr::gen::sky
