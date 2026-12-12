#include "pipeline.h"
#include <random>
#include <numbers>

namespace dr::gen::sky {
namespace {
constexpr int d=1536, ffn=8960, heads=12, dim=128;
int pixel(Shape s,int token,int local) {
    return (token/(s.width/2)*2+local/2)*s.width+(token%(s.width/2))*2+local%2;
}
}

// Activations between components use [time, height, width, channels].
// Conv3D's weight is [out, in, 1, 2, 2], the output projection instead
// enumerates [patch_row, patch_col, channel].
Vec patch(Shape s,Data latent,Data first) {
    const int n=s.tokens();
    require(latent.size()==size_t(n)*64 && first.size()==latent.size(),"latent shape");
    Vec rows(size_t(n)*144);
    for(int i=0;i<n;++i) for(int j=0;j<4;++j) {
        int pos=pixel(s,i,j);
        auto dst=rows.data()+i*144+j;
        for(int c=0;c<16;++c) {
            dst[4*c]=latent[16*pos+c];
            dst[4*(20+c)]=first[16*pos+c];
        }
        for(int c=16;c<20;++c) dst[4*c]=float(pos<s.area());
    }
    return rows;
}

Vec unpatch(Shape s,Data out) {
    const int n=s.tokens();
    require(out.size()==size_t(n)*64,"projection shape");
    Vec x(out.size());
    for(int i=0;i<n;++i) for(int j=0;j<4;++j)
        std::copy_n(out.data()+64*i+j*16,16,x.data()+pixel(s,i,j)*16);
    return x;
}

void rotate(Shape s,Vec& x) {
    require(x.size()==size_t(s.tokens())*d,"rotary shape");
    int stride=(s.width/2)*(s.height/2);
    int offset=0;
    // Adjacent pairs of each head rotate in independent T, H, W subspaces.
    for(auto [size,count,divisor]:std::array<std::array<int,3>,3>{{
            {44,s.frames,stride},{42,s.height/2,s.width/2},{42,s.width/2,1}}}) {
        Vec trig(count*size);
        for(int i=0;i<count;++i) for(int j=0;j<size;j+=2) {
            double angle=i*std::pow(10000.,-double(j)/size);
            trig[i*size+j]=float(std::cos(angle));
            trig[i*size+j+1]=float(std::sin(angle));
        }
        for(int i=0;i<s.tokens();++i) {
            auto pair=trig.data()+((i/divisor)%count)*size;
            for(int h=0;h<heads;++h) {
                float* z=x.data()+i*d+h*dim+offset;
                for(int j=0;j<size;j+=2) {
                    auto a=z[j],b=z[j+1];
                    z[j]=a*pair[j]-b*pair[j+1];
                    z[j+1]=a*pair[j+1]+b*pair[j];
                }
            }
        }
        offset+=size;
    }
}

namespace {
void project(const Weights& w,Conditions& c) {
    const string prefix="condition_embedder.";
    for(auto t:{&c.text,&c.blank}) {
        *t=w.linear(*t,prefix+"text_embedder.linear_1",4096,d);
        gelu(*t,true);
        *t=w.linear(*t,prefix+"text_embedder.linear_2",d,d);
    }
    auto im=prefix+"image_embedder.";
    auto& v=c.vision;
    v=w.norm(v,im+"norm1",1280);
    v=w.linear(v,im+"ff.net.0.proj",1280,1280);
    gelu(v,false);
    v=w.linear(v,im+"ff.net.2",1280,d);
    v=w.norm(v,im+"norm2",d);
}
Vec timestep(const Weights& w,int t) {
    Vec x(256);
    for(int i=0;i<128;++i) {
        double angle=t*std::pow(10000.,-double(i)/128);
        x[i]=float(std::cos(angle));
        x[i+128]=float(std::sin(angle));
    }
    auto y=w.linear(x,"condition_embedder.time_embedder.linear_1",256,d);
    silu(y);
    return w.linear(y,"condition_embedder.time_embedder.linear_2",d,d);
}

Vec modulate(Data x,Data params) {
    Vec y(x.size()),scale(d);
    for(int i=0;i<d;++i) scale[i]=1+params[d+i];
    tensor::layer_norm(x.data(),scale.data(),params.data(),y.data(),int(x.size()/d),d,1e-6f);
    return y;
}

void residual(std::span<float> x,Data delta,Data gate) {
    for(size_t i=0;i<x.size();i+=d)
        for(int j=0;j<d;++j) x[i+j]+=delta[i+j]*gate[j];
}

Vec self(const Weights& w,Shape s,Data x,const string& key) {
    auto q=w.linear(x,key+"to_q",d,d), k=w.linear(x,key+"to_k",d,d);
    rms(q,w.get(key+"norm_q.weight",{d}));
    rms(k,w.get(key+"norm_k.weight",{d}));
    rotate(s,q);
    rotate(s,k);
    return w.attention(q,k,w.linear(x,key+"to_v",d,d),heads,dim);
}

Vec cross(const Weights& w,Data x,const string& key,Data text,Data image) {
    auto q=w.linear(x,key+"to_q",d,d);
    rms(q,w.get(key+"norm_q.weight",{d}));
    auto context=[&](Data encoder,const char* kname,const char* vname,const char* norm) {
        auto k=w.linear(encoder,key+kname,d,d);
        rms(k,w.get(key+norm,{d}));
        return w.attention(q,k,w.linear(encoder,key+vname,d,d),heads,dim);
    };
    // Text and image have separate softmax partitions.
    auto y=context(text,"to_k","to_v","norm_k.weight");
    add(y,context(image,"add_k_proj","add_v_proj","norm_added_k.weight"));
    return y;
}

Vec predict(const Weights& w,Shape s,Data tokens,Data temb,Data projected,Data text,Data vision) {
    Vec x(tokens.begin(),tokens.end());
    for(int i=0;i<30;++i) {
        const auto block="blocks."+to_string(i)+".";
        Vec m(projected.begin(),projected.end());
        add(m,w.get(block+"scale_shift_table",{1,6,d}));
        auto msa=self(w,s,modulate(x,m),block+"attn1.");
        residual(x,w.linear(msa,block+"attn1.to_out.0",d,d),Data(m).subspan(2*d,d));
        msa={};
        auto ctx=cross(w,w.norm(x,block+"norm2",d,1e-6f),block+"attn2.",text,vision);
        add(x,w.linear(ctx,block+"attn2.to_out.0",d,d));
        ctx={};
        // The FFN expands width 1536 to 8960. Bound working storage even
        // at 51,000 tokens by finishing one tile before the next.
        for(int r=0;r<s.tokens();r+=1024) {
            auto tile=std::span<float>(x).subspan(r*d,std::min(1024,s.tokens()-r)*d);
            auto input=modulate(tile,Data(m).subspan(3*d));
            auto a=block+"ffn.net.0.proj",b=block+"ffn.net.2";
            Vec delta(tile.size());
            if(!tensor::try_gelu_ffn(input.data(),w.get(a+".weight",{ffn,d}).data(),w.get(a+".bias",{ffn}).data(),
                                    w.get(b+".weight",{d,ffn}).data(),w.get(b+".bias",{d}).data(),
                                    delta.data(),int(tile.size()/d),d,ffn)) {
                auto ff=w.linear(input,a,d,ffn);
                gelu(ff,true);
                delta=w.linear(ff,b,ffn,d);
            }
            residual(tile,delta,Data(m).subspan(5*d,d));
        }
    }
    Vec params(2*d);
    for(int i=0;i<2*d;++i) params[i]=temb[i%d];
    add(params,w.get("scale_shift_table",{1,2,d}));
    return unpatch(s,w.linear(modulate(x,params),"proj_out",d,64));
}
}

Vec diffuse(const Path& root,Shape s,Conditions& c,uint32_t seed,Progress& p,Json& meta) {
    auto cfg=read(root/"transformer/config.json");
    require(cfg.at("_class_name")=="SkyReelsV2Transformer3DModel" && cfg.at("num_layers")==30 &&
            cfg.at("num_attention_heads")==heads && cfg.at("attention_head_dim")==dim &&
            cfg.at("ffn_dim")==ffn && cfg.at("patch_size")==Json::array({1,2,2}) &&
            cfg.at("num_frame_per_block")==1 && cfg.at("inject_sample_info")==false,
            "unsupported transformer config");
    Weights w(root/"transformer/diffusion_pytorch_model.safetensors.index.json",p);
    tensor::WeightCache cache(w.weights);
    p.completed=0;
    p.total=UniPC::steps;
    project(w,c);
    Vec x(size_t(s.tokens())*64);
    // Fixed Box-Muller transform of MT19937 words, shared with reference_video.py.
    std::mt19937 generator(seed);
    for(size_t i=0;i<x.size();i+=2) {
        auto radius=std::sqrt(-2*std::log((generator()+.5)/4294967296.));
        auto angle=2*std::numbers::pi*((generator()+.5)/4294967296.);
        x[i]=float(radius*std::cos(angle));
        x[i+1]=float(radius*std::sin(angle));
    }
    auto samples=[&](const string& key) {
        meta["latent_samples"][key]=Vec(x.begin(),x.begin()+8);
    };
    samples("initial");
    auto kernel=w.get("patch_embedding.weight",{d,36,1,2,2});
    auto bias=w.get("patch_embedding.bias",{d});
    UniPC scheduler;
    for(int i=0;i<UniPC::steps;++i) {
        p.check();
        auto rows=patch(s,x,c.first);
        Vec tokens(size_t(s.tokens())*d);
        tensor::linear(rows.data(),kernel.data(),bias.data(),tokens.data(),s.tokens(),144,d);
        auto t=timestep(w,int(1000*UniPC::sigma(i))),activated=t;
        silu(activated);
        Vec proj=w.linear(activated,"condition_embedder.time_proj",d,6*d);
        auto predicted=predict(w,s,tokens,t,proj,c.text,c.vision);
        auto blank=predict(w,s,tokens,t,proj,c.blank,c.vision);
        for(size_t j=0;j<x.size();++j) predicted[j]=blank[j]+5*(predicted[j]-blank[j]);
        scheduler.advance(x,predicted);
        require(std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);}),"nonfinite latent");
        if(i==0 || i==14 || i==29) samples(to_string(i+1));
        p.completed=i+1;
    }
    return x;
}
} // namespace dr::gen::sky
