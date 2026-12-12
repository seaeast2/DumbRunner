#include "pipeline.h"

namespace dr::gen::sky {
namespace {
struct Tap {int offset;double weight;};
using Filter=std::vector<std::vector<Tap>>;

// Pillow bicubic interpolation with anti-aliasing when the image shrinks.
// Normalize the clipped taps at the boundary, then round each pass to RGB8.
Filter coefficients(int src,int dst) {
    double scale=double(src)/dst;
    double width=std::max(1.,scale);
    Filter filter(dst);
    for(int i=0;i<dst;++i) {
        double center=(i+.5)*scale;
        auto& taps=filter[i];
        double sum=0;
        for(int p=std::max(0,int(center-2*width+.5));p<std::min(src,int(center+2*width+.5));++p) {
            double a=std::abs((p+.5-center)/width);
            double v=a<1?1+a*a*(1.5*a-2.5):-.5*(a-1)*(a-2)*(a-2);
            sum+=v;
            taps.push_back({p,v});
        }
        for(auto& item:taps) item.weight=std::round(item.weight/sum*4194304)/4194304;
    }
    return filter;
}
Pixels resize(std::span<const uint8_t> src,int w,int h,int width,int height) {
    auto xs=coefficients(w,width),ys=coefficients(h,height);
    Pixels tmp(size_t(width)*h*3),out(size_t(width)*height*3);
    auto byte=[](double v) {return uint8_t(std::clamp(int(v+.5),0,255));};
    for(int y=0;y<h;++y)
        for(int x=0;x<width;++x) for(int c=0;c<3;++c) {
            double v=0;
            for(auto& t:xs[x]) v+=t.weight*src[(size_t(y)*w+t.offset)*3+c];
            tmp[(size_t(y)*width+x)*3+c]=byte(v);
        }
    for(int y=0;y<height;++y)
        for(int i=0;i<width*3;++i) {
            double v=0;
            for(auto& t:ys[y]) v+=t.weight*tmp[size_t(t.offset)*width*3+i];
            out[size_t(y)*width*3+i]=byte(v);
        }
    return out;
}
}

Pixels pad(std::span<const uint8_t> src,int w,int h,int width,int height) {
    require(w>0 && h>0 && src.size()==size_t(w)*h*3 && width>0 && height>0,"invalid source");
    if(w==width && h==height) return {src.begin(),src.end()};
    auto scale=std::min(double(width)/w,double(height)/h);
    auto rw=std::max(1,int(std::nearbyint(w*scale)));
    auto rh=std::max(1,int(std::nearbyint(h*scale)));
    auto left=int(std::nearbyint((width-rw)*.5)),top=int(std::nearbyint((height-rh)*.5));
    auto image=resize(src,w,h,rw,rh);
    Pixels result(size_t(width)*height*3);
    for(int y=0;y<rh;++y)
        std::copy_n(image.data()+size_t(y)*rw*3,rw*3,result.data()+(size_t(y+top)*width+left)*3);
    return result;
}

Vec encode_image(const Path& root,const Pixels& image,int width,int height,Progress& p) {
    const auto cfg=read(root/"image_encoder/config.json");
    const auto prep=read(root/"image_processor/preprocessor_config.json");
    constexpr int d=1280,channels=3*14*14;
    require(cfg.at("hidden_size")==d && cfg.at("hidden_act")=="gelu" && cfg.at("patch_size")==14 &&
            cfg.at("num_hidden_layers")==32 && cfg.at("image_size")==224 &&
            prep.at("size").at("shortest_edge")==224 && prep.at("resample")==3,"unsupported CLIP config");
    auto mean=prep.at("image_mean").get<std::array<float,3>>();
    auto stddev=prep.at("image_std").get<std::array<float,3>>();
    auto rw=width*224/std::min(width,height),rh=height*224/std::min(width,height);
    auto centered=resize(image,width,height,rw,rh);
    Vec patches(256*channels);
    for(int y=0;y<224;++y) for(int x=0;x<224;++x) {
        auto pixel=((y+(rh-224)/2)*rw+x+(rw-224)/2)*3;
        auto patch=(y/14*16+x/14)*channels;
        for(int c=0;c<3;++c)
            patches[patch+(c*14+y%14)*14+x%14]=(centered[pixel+c]/255.f-mean[c])/stddev[c];
    }
    Weights w(root/"image_encoder/model.safetensors",p);
    Vec x(257*d);
    auto cls=w.get("vision_model.embeddings.class_embedding",{d});
    std::copy(cls.begin(),cls.end(),x.begin());
    auto projection=w.get("vision_model.embeddings.patch_embedding.weight",{d,3,14,14});
    tensor::linear(patches.data(),projection.data(),nullptr,x.data()+d,256,channels,d);
    add(x,w.get("vision_model.embeddings.position_embedding.weight",{257,d}));
    x=w.norm(x,"vision_model.pre_layrnorm",d);
    // The I2V pipeline takes hidden_states[-2], before the 32nd layer.
    p.total=31;
    p.completed=0;
    for(int i=0;i<31;++i) {
        const auto key="vision_model.encoder.layers."+to_string(i)+".";
        auto norm=w.norm(x,key+"layer_norm1",d);
        auto q=w.linear(norm,key+"self_attn.q_proj",d,d);
        auto k=w.linear(norm,key+"self_attn.k_proj",d,d);
        auto v=w.linear(norm,key+"self_attn.v_proj",d,d);
        add(x,w.linear(w.attention(q,k,v,16,80),key+"self_attn.out_proj",d,d));
        auto ff=w.linear(w.norm(x,key+"layer_norm2",d),key+"mlp.fc1",d,4*d);
        gelu(ff,false);
        add(x,w.linear(ff,key+"mlp.fc2",4*d,d));
        p.completed=i+1;
    }
    return x;
}
} // namespace dr::gen::sky
