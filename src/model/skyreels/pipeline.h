#pragma once
#include "video.h"
#include "safetensors/safetensors.h"
#include "tensor/ops.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>

namespace dr::gen::sky {
using service::Json;
using service::Progress;
using Path=std::filesystem::path;
using Vec=std::vector<float>;
using Data=std::span<const float>;
using Pixels=std::vector<uint8_t>;
using std::string;
using std::to_string;

inline void require(bool condition,const string& message) {
    if(!condition) throw std::runtime_error("SkyReels: "+message);
}
inline Json read(const Path& file) {
    std::ifstream in(file,std::ios::binary);
    require(bool(in),"missing configuration");
    return Json::parse(in);
}
inline void add(Vec& x,Data delta) {
    require(x.size()==delta.size(),"residual shape");
    for(size_t i=0;i<x.size();++i) x[i]+=delta[i];
}
inline void gelu(Vec& x,bool approximate) {
    for(auto& z:x) z*=0.5f*(1+(approximate?std::tanh(0.79788456f*z*(1+0.044715f*z*z)):std::erf(0.70710678f*z)));
}
inline void silu(Vec& x) {
    for(auto& z:x) z/=1+std::exp(-z);
}
inline void rms(Vec& x,Data scale,float eps=1e-6f) {
    const size_t d=scale.size();
    require(d && x.size()%d==0,"RMS width");
    for(size_t i=0;i<x.size();i+=d) {
        double ss=0;
        for(size_t j=0;j<d;++j) ss+=double(x[i+j])*x[i+j];
        const float a=eps==0?std::sqrt(float(d))/std::max(std::sqrt(float(ss)),1e-12f)
                            :1.f/std::sqrt(float(ss/double(d))+eps);
        for(size_t j=0;j<d;++j) x[i+j]*=scale[j]*a;
    }
}

// Split queries only. Every row still normalizes over all key positions.
inline Vec attend(Progress& progress,Data q,Data k,Data v,int heads,int dim) {
    const int d=heads*dim;
    require(d>0 && !q.empty() && !k.empty() && k.size()==v.size() &&
            k.size()%d==0 && q.size()%d==0,"attention shape");
    Vec out(q.size());
    const int nq=int(q.size()/d),nk=int(k.size()/d);
    const int batch=tensor::device_attention()?std::min(nq,4096):128;
    for(int i=0;i<nq;i+=batch) {
        progress.check();
        tensor::attention(q.data()+size_t(i)*d,k.data(),v.data(),out.data()+size_t(i)*d,
                         std::min(nq-i,batch),nk,heads,dim,1.f/std::sqrt(float(dim)));
    }
    return out;
}

// The pinned checkpoint consists of little-endian F32 tensors. Access the mapped
// payloads directly. In particular, shared.weight alone is over 4 GB.
struct Weights {
    safetensors::ModelIndex weights;
    Progress& progress;
    Weights(const Path& file,Progress& p):weights(file),progress(p) {}
    Data get(const string& key,const tensor::Shape& dims) const {
        const auto& t=weights.tensor(key).view;
        require(t.dtype==tensor::DType::F32 && t.shape==dims,"wrong type or shape for "+key);
        return t.floats();
    }
    Vec linear(Data x,const string& name,int in,int out,bool bias=true) const {
        require(!x.empty() && x.size()%in==0,"linear input");
        auto w=get(name+".weight",{uint64_t(out),uint64_t(in)});
        auto b=bias?get(name+".bias",{uint64_t(out)}):Data{};
        const int rows=int(x.size()/in);
        Vec y(size_t(rows)*out);
        for(int r=0;r<rows;r+=2048) {
            progress.check();
            tensor::linear(x.data()+size_t(r)*in,w.data(),b.data(),y.data()+size_t(r)*out,
                           std::min(2048,rows-r),in,out);
        }
        return y;
    }
    Vec norm(Data x,const string& name,int width,float eps=1e-5f) const {
        require(!x.empty() && x.size()%width==0,"normalization input");
        Vec y(x.size());
        auto w=get(name+".weight",{uint64_t(width)}), b=get(name+".bias",{uint64_t(width)});
        tensor::layer_norm(x.data(),w.data(),b.data(),y.data(),int(x.size()/width),width,eps);
        return y;
    }
    Vec attention(Data q,Data k,Data v,int heads,int dim) const {
        return attend(progress,q,k,v,heads,dim);
    }
};

struct Shape {
    int width,height,frames;
    int area() const {return width*height;}
    int tokens() const {return area()*frames/4;}
};
struct Conditions {
    Vec text,blank,vision,first;
};
struct UniPC {
    static constexpr int steps=30;
    int step=0;
    Vec previous,older,last;
    static double sigma(int i);
    void advance(Vec& x,Data flow);
};

Pixels pad(std::span<const uint8_t> src,int w,int h,int width,int height);
std::vector<int> tokenize(const Json& model,const string& prompt);
int bucket(int distance);
void encode_text(const Path& root,const string& prompt,Conditions& c,Progress& p,Json& meta);
Vec encode_image(const Path& root,const Pixels& image,int width,int height,Progress& p);
Vec encode_vae(const Path& root,Shape s,const Pixels& image,Progress& p);
void decode_vae(const Path& root,Shape s,Data x,const EmitFrame& emit,Progress& p);
Vec patch(Shape s,Data latent,Data first);
Vec unpatch(Shape s,Data out);
void rotate(Shape s,Vec& x);
Vec diffuse(const Path& root,Shape s,Conditions& c,uint32_t seed,Progress& p,Json& meta);
} // namespace dr::gen::sky
