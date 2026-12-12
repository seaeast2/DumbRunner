#include "pipeline.h"
#include "tensor/spatial.h"

namespace dr::gen::sky {
namespace {
struct Plane {
    int w,h,c;
    Vec values;
    Plane(int w_,int h_,int c_):w(w_),h(h_),c(c_),values(size_t(w)*h*c) {}
    int area() const {return w*h;}
};
struct History {
    Vec a,b;
    void push(Vec x) {a=std::move(b);b=std::move(x);}
};
enum class Op { Causal, Temporal, Point, Down, Up, SpatialPoint };

// Stream a single frame through the Wan VAE. Every causal layer retains its
// own two inputs, independent of other frame rates and other requests.
struct Wan {
    Weights model;
    std::map<string,History> history;
    std::map<string,Vec> kernels;
    std::array<float,16> mean,scale;

    Wan(const Path& root,Progress& p):model(root/"vae/diffusion_pytorch_model.safetensors",p) {
        const auto cfg=read(root/"vae/config.json");
        require(cfg.at("_class_name")=="AutoencoderKLWan" && cfg.at("base_dim")==96 &&
                cfg.at("z_dim")==16 && cfg.at("temperal_downsample")==Json::array({false,true,true}),
                "unsupported Wan VAE");
        mean=cfg.at("latents_mean").get<std::array<float,16>>();
        scale=cfg.at("latents_std").get<std::array<float,16>>();
        for(auto v:scale) require(v>0,"invalid latent scale");
    }

    Plane conv(const string& name,Plane x,int out,Op op=Op::Causal) {
        model.progress.check();
        const int kt=op==Op::Causal || op==Op::Temporal?3:1;
        const int k=op==Op::Causal || op==Op::Down || op==Op::Up?3:1;
        const int in=x.c*kt*k*k;
        auto bias=model.get(name+".bias",{uint64_t(out)});
        tensor::Shape dims{uint64_t(out),uint64_t(x.c)};
        if(kt==3 || op==Op::Point) dims.push_back(kt);
        dims.push_back(k);
        dims.push_back(k);
        auto src=model.get(name+".weight",dims);
        if(k==1 && kt==1) {
            Plane y(x.w,x.h,out);
            tensor::linear(x.values.data(),src.data(),bias.data(),y.values.data(),x.area(),x.c,out);
            return y;
        }
        // Pack only the active component, from OITHW to OTHWI.
        auto& weights=kernels[name];
        if(weights.empty()) {
            weights.resize(src.size());
            for(int o=0;o<out;++o) for(int v=0;v<kt*k*k;++v) for(int c=0;c<x.c;++c)
                weights[o*in+v*x.c+c]=src[o*in+c*kt*k*k+v];
        }
        auto& past=history[name];
        const Vec* frames[]={&past.a,&past.b,&x.values};
        const bool down=op==Op::Down,up=op==Op::Up;
        Plane y(down?x.w/2:up?x.w*2:x.w,down?x.h/2:up?x.h*2:x.h,out);
        tensor::Spatial shape{x.w,x.h,x.c,out,kt,k,down?2:1,down?0:k/2,up,true};
        require(y.w==shape.out_width() && y.h==shape.out_height(),"spatial stride");
        if(tensor::try_spatial(shape,x.values.data(),past.a.empty()?nullptr:past.a.data(),
                               past.b.empty()?nullptr:past.b.data(),weights.data(),bias.data(),y.values.data())) {
            if(kt==3) past.push(std::move(x.values));
            return y;
        }
        const int tile=std::min(y.area(),(8<<20)/in);
        Vec rows(size_t(tile)*in);
        for(int start=0;start<y.area();start+=tile) {
            model.progress.check();
            int count=std::min(tile,y.area()-start);
            auto dst=rows.data();
            for(int row=start;row<start+count;++row) {
                int top=(row/y.w)*(down?2:1)-(down?0:k/2);
                int left=(row%y.w)*(down?2:1)-(down?0:k/2);
                for(int t=3-kt;t<3;++t) for(int j=0;j<k;++j) for(int i=0;i<k;++i) {
                    int col=left+i,r=top+j;
                    if(up && col>=0 && r>=0) {col/=2;r/=2;}
                    if(col<0 || col>=x.w || r<0 || r>=x.h || frames[t]->empty()) std::fill_n(dst,x.c,0.f);
                    else std::copy_n(frames[t]->data()+(r*x.w+col)*x.c,x.c,dst);
                    dst+=x.c;
                }
            }
            tensor::linear(rows.data(),weights.data(),bias.data(),y.values.data()+size_t(start)*out,count,in,out);
        }
        if(kt==3) past.push(std::move(x.values));
        return y;
    }

    Plane activated(Plane x,const string& name) {
        rms(x.values,model.get(name+".gamma",{uint64_t(x.c),1,1,1}),0);
        silu(x.values);
        return x;
    }
    Plane residual(const string& key,Plane x,int out) {
        auto y=conv(key+"conv1",activated(x,key+"norm1"),out);
        y=conv(key+"conv2",activated(std::move(y),key+"norm2"),out);
        if(x.c!=out) x=conv(key+"conv_shortcut",std::move(x),out,Op::Point);
        add(y.values,x.values);
        return y;
    }
    Plane middle(const string& key,Plane x) {
        x=residual(key+"resnets.0.",std::move(x),384);
        const auto attn=key+"attentions.0.";
        Plane y=x;
        rms(y.values,model.get(attn+"norm.gamma",{384,1,1}),0);
        auto qkv=conv(attn+"to_qkv",std::move(y),3*384,Op::SpatialPoint);
        Vec q(x.values.size()),k(q.size()),v(q.size());
        for(int i=0;i<x.area();++i) {
            auto row=qkv.values.data()+i*3*384;
            std::copy_n(row,384,q.data()+i*384);
            std::copy_n(row+384,384,k.data()+i*384);
            std::copy_n(row+768,384,v.data()+i*384);
        }
        y.values=model.attention(q,k,v,1,384);
        add(x.values,conv(attn+"proj",std::move(y),384,Op::SpatialPoint).values);
        return residual(key+"resnets.1.",std::move(x),384);
    }

    void encode(Plane x,int frame,Vec& output) {
        x=conv("encoder.conv_in",std::move(x),96);
        const int channels[]={96,192,384,384};
        int block=0;
        auto next=[&] {return "encoder.down_blocks."+to_string(block++)+".";};
        for(int stage=0;stage<4;++stage) {
            int c=channels[stage];
            for(int i=0;i<2;++i) x=residual(next(),std::move(x),c);
            if(stage==3) break;
            auto key=next();
            x=conv(key+"resample.1",std::move(x),c,Op::Down);
            if(stage>0) {
                // First frame passes through directly. Thereafter convolve
                // [previous, odd, even] with temporal stride two.
                auto name=key+"time_conv";
                if(!frame) history[name].push(x.values);
                else if(frame%2) {history[name].push(std::move(x.values));return;}
                else x=conv(name,std::move(x),c,Op::Temporal);
                frame/=2;
            }
        }
        x=middle("encoder.mid_block.",std::move(x));
        x=conv("encoder.conv_out",activated(std::move(x),"encoder.norm_out"),32);
        x=conv("quant_conv",std::move(x),32,Op::Point);
        // Use the posterior mode, discarding the log-variance channels.
        for(int i=0;i<x.area();++i) for(int c=0;c<16;++c)
            output.push_back((x.values[i*32+c]-mean[c])/scale[c]);
    }

    void decode(Plane x,int stage,bool first,const EmitFrame& emit) {
        const int channels[]={384,384,192,96};
        const auto block="decoder.up_blocks."+to_string(stage)+".";
        for(int i=0;i<3;++i)
            x=residual(block+"resnets."+to_string(i)+".",std::move(x),channels[stage]);
        if(stage<3) {
            auto key=block+"upsamplers.0.";
            auto up=[&](Plane y) {
                decode(conv(key+"resample.1",std::move(y),channels[stage]/2,Op::Up),stage+1,first,emit);
            };
            if(stage==2 || first) {
                // The initial latent is a singleton, excluded from the
                // temporal upsampler's cache by the reference implementation.
                up(std::move(x));
            } else {
                auto pair=conv(key+"time_conv",std::move(x),2*channels[stage],Op::Temporal);
                for(int i=0;i<2;++i) {
                    Plane half(pair.w,pair.h,pair.c/2);
                    for(int j=0;j<pair.area();++j)
                        std::copy_n(pair.values.data()+j*pair.c+i*half.c,half.c,half.values.data()+j*half.c);
                    up(std::move(half));
                }
            }
            return;
        }
        x=conv("decoder.conv_out",activated(std::move(x),"decoder.norm_out"),3);
        Pixels rgb(x.values.size());
        for(size_t i=0;i<rgb.size();++i) {
            float value=x.values[i];
            require(std::isfinite(value),"invalid decoded pixel");
            rgb[i]=uint8_t(std::nearbyint(255.f*std::clamp(value*.5f+.5f,0.f,1.f)));
        }
        model.progress.check();
        emit(rgb);
        ++model.progress.completed;
    }
};
}

Vec encode_vae(const Path& root,Shape s,const Pixels& image,Progress& p) {
    Wan vae(root,p);
    Vec first;
    first.reserve(size_t(s.tokens())*64);
    p.completed=0;
    p.total=1+(s.frames-1)*4;
    for(int i=0;i<p.total;++i) {
        Plane x(s.width*8,s.height*8,3);
        require(x.values.size()==image.size(),"first image shape");
        if(i==0) for(size_t j=0;j<image.size();++j) x.values[j]=image[j]/127.5f-1.f;
        vae.encode(std::move(x),i,first);
        p.completed=i+1;
    }
    require(first.size()==size_t(s.tokens())*64,"condition shape");
    return first;
}

void decode_vae(const Path& root,Shape s,Data latent,const EmitFrame& emit,Progress& p) {
    Wan vae(root,p);
    p.completed=0;
    p.total=1+(s.frames-1)*4;
    for(int i=0;i<s.frames;++i) {
        p.check();
        Plane x(s.width,s.height,16);
        for(size_t j=0;j<x.values.size();++j)
            x.values[j]=latent[i*x.values.size()+j]*vae.scale[j%16]+vae.mean[j%16];
        x=vae.conv("post_quant_conv",std::move(x),16,Op::Point);
        x=vae.conv("decoder.conv_in",std::move(x),384);
        vae.decode(vae.middle("decoder.mid_block.",std::move(x)),0,i==0,emit);
    }
}
} // namespace dr::gen::sky
