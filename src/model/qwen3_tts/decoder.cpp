#include "decoder.h"
#include "tensor/ops.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace dr::gen::tts {
const tensor::View& checked(const Weights& weights,const std::string& name,const Shape& shape) {
    auto& w=weights.tensor(name).view;
    auto dtype=name.starts_with("talker.")?tensor::DType::BF16:tensor::DType::F32;
    if(w.shape!=shape || w.dtype!=dtype || !w.contiguous())
        throw std::runtime_error("Qwen3-TTS incompatible tensor: "+name);
    return w;
}

Vec dense(const Weights& weights,const std::string& name,const Vec& x,int in,int out,bool bias) {
    if(x.empty() || x.size()%in) throw std::runtime_error("Qwen3-TTS projection shape");
    auto& w=checked(weights,name+".weight",{size_t(out),size_t(in)});
    Vec b=bias?checked(weights,name+".bias",{size_t(out)}).to_f32():Vec{};
    int rows=int(x.size()/in);
    Vec y(size_t(rows)*out);
    if(w.dtype==tensor::DType::BF16)
        tensor::linear_bf16(x.data(),w.data(),bias?b.data():nullptr,y.data(),rows,in,out);
    else tensor::linear(x.data(),w.floats().data(),bias?b.data():nullptr,y.data(),rows,in,out);
    return y;
}

void silu(Vec& x) {
    for(auto& v:x) v/=1.f+std::exp(-v);
}

void add(Vec& x,const Vec& y) {
    if(x.size()!=y.size()) throw std::runtime_error("Qwen3-TTS residual shape");
    for(size_t i=0;i<x.size();++i) x[i]+=y[i];
}

namespace {
void rms(Vec& x,const Vec& scale,float eps) {
    const size_t n=scale.size();
    for(size_t off=0;off<x.size();off+=n) {
        float* row=x.data()+off;
        float sum=std::inner_product(row,row+n,row,0.f);
        float inv=1.f/std::sqrt(sum/float(n)+eps);
        for(size_t i=0;i<n;++i) row[i]*=inv*scale[i];
    }
}
}

Decoder::Decoder(const Weights& w,std::string p,const Json& c):
    weights(w),prefix(std::move(p)),width(c.at("hidden_size")),ffn(c.at("intermediate_size")),
    heads(c.at("num_attention_heads")),kv_heads(c.at("num_key_value_heads")),dim(c.at("head_dim")),
    window(prefix=="decoder.pre_transformer."?c.at("sliding_window").get<int>():0),
    epsilon(c.at("rms_norm_eps")) {
    const int layers=c.at("num_hidden_layers");
    const float base=c.at("rope_theta");
    bool ok=heads==16 && c.at("hidden_act")=="silu" && c.at("attention_bias")==false;
    if(prefix=="decoder.pre_transformer.")
        ok&=layers==8 && width==512 && ffn==1024 && kv_heads==16 && dim==64 && base==10000 && window==72;
    else {
        ok&=kv_heads==8 && dim==128 && base==1000000;
        if(prefix=="talker.model.") ok&=layers==28 && width==2048 && ffn==6144;
        else ok&=layers==5 && width==1024 && ffn==3072;
    }
    if(!ok || !(epsilon>0)) throw std::runtime_error("Qwen3-TTS unsupported decoder configuration");
    caches.resize(layers);
    for(int i=0;i<dim;i+=2) frequencies.push_back(1.f/std::pow(base,float(i)/float(dim)));
}

void Decoder::attention(Vec& q,Vec& k,const Vec& v,Cache& cache,int rows) const {
    // For text and audio all three M-RoPE positions are identical.
    for(int r=0;r<rows;++r) {
        for(int d=0;d<dim/2;++d) {
            float t=frequencies[d]*float(offset+r);
            float cs=std::cos(t),sn=std::sin(t);
            auto rotate=[&](Vec& a,int count) {
                float* base=a.data()+size_t(r)*count*dim+d;
                for(int h=0;h<count;++h) {
                    auto& x=base[h*dim];
                    auto& y=base[h*dim+dim/2];
                    float u=cs*x-sn*y;
                    y=sn*x+cs*y;
                    x=u;
                }
            };
            rotate(q,heads);
            rotate(k,kv_heads);
        }
    }
    cache.keys.insert(cache.keys.end(),k.begin(),k.end());
    cache.values.insert(cache.values.end(),v.begin(),v.end());
    const float scale=1.f/std::sqrt(float(dim));
    Vec scores(window?window:offset+rows);
    for(int r=0;r<rows;++r) {
        const int end=offset+r+1,start=window?std::max(0,end-window):0;
        for(int h=0;h<heads;++h) {
            const int kv=h/(heads/kv_heads);
            float* query=q.data()+(size_t(r)*heads+h)*dim;
            for(int j=start;j<end;++j) {
                auto key=cache.keys.data()+(size_t(j)*kv_heads+kv)*dim;
                scores[j-start]=scale*std::inner_product(query,query+dim,key,0.f);
            }
            tensor::softmax(scores.data(),end-start);
            std::fill_n(query,dim,0.f);
            for(int j=start;j<end;++j) {
                const float* value=cache.values.data()+(size_t(j)*kv_heads+kv)*dim;
                for(int d=0;d<dim;++d) query[d]+=scores[j-start]*value[d];
            }
        }
    }
}

Vec Decoder::forward(Vec x,Progress& progress) {
    if(x.empty() || x.size()%width) throw std::runtime_error("Qwen3-TTS decoder input shape");
    const int rows=int(x.size()/width);
    const auto norm=[&](Vec& y,const std::string& name,int n) {
        rms(y,checked(weights,name+".weight",{size_t(n)}).to_f32(),epsilon);
    };
    for(size_t i=0;i<caches.size();++i) {
        progress.check();
        const std::string layer=prefix+"layers."+std::to_string(i)+".";
        const auto attn=layer+"self_attn.";
        const auto residual=[&](Vec y,const char* module) {
            if(window) {
                auto s=checked(weights,layer+module+"_layer_scale.scale",{size_t(width)}).floats();
                for(size_t j=0;j<y.size();++j) y[j]*=s[j%width];
            }
            add(x,y);
        };
        Vec z=x;
        norm(z,layer+"input_layernorm",width);
        Vec q=dense(weights,attn+"q_proj",z,width,heads*dim);
        Vec k=dense(weights,attn+"k_proj",z,width,kv_heads*dim);
        Vec v=dense(weights,attn+"v_proj",z,width,kv_heads*dim);
        if(!window) {
            norm(q,attn+"q_norm",dim);
            norm(k,attn+"k_norm",dim);
        }
        attention(q,k,v,caches[i],rows);
        residual(dense(weights,attn+"o_proj",q,heads*dim,width),"self_attn");
        z=x;
        norm(z,layer+"post_attention_layernorm",width);
        auto gate=dense(weights,layer+"mlp.gate_proj",z,width,ffn);
        silu(gate);
        auto up=dense(weights,layer+"mlp.up_proj",z,width,ffn);
        for(size_t j=0;j<up.size();++j) gate[j]*=up[j];
        residual(dense(weights,layer+"mlp.down_proj",gate,ffn,width),"mlp");
    }
    offset+=rows;
    norm(x,prefix+"norm",width);
    return x;
}
}
