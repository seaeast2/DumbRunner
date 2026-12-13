#include "pipeline.h"
#include "tensor/sky_cuda.h"
#include <charconv>
#include <cstdlib>
#include <optional>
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
        return w.attention(q,k,w.linear(encoder,key+vname,d,d),heads,dim,tensor::Payload::ConditionKV);
    };
    // Text and image have separate softmax partitions.
    auto y=context(text,"to_k","to_v","norm_k.weight");
    add(y,context(image,"add_k_proj","add_v_proj","norm_added_k.weight"));
    return y;
}

tensor::SkyBlock views(const Weights& w,int i) {
    const auto prefix="blocks."+to_string(i)+".";
    auto linear=[&](const string& name,int in=d,int out=d) {
        return tensor::SkyBlock::Linear{
            w.get(prefix+name+".weight",{uint64_t(out),uint64_t(in)}),
            w.get(prefix+name+".bias",{uint64_t(out)})};
    };
    auto weight=[&](const string& name) {return w.get(prefix+name+".weight",{d});};
    return {linear("attn1.to_q"),linear("attn1.to_k"),linear("attn1.to_v"),linear("attn1.to_out.0"),
            weight("attn1.norm_q"),weight("attn1.norm_k"),
            weight("norm2"),w.get(prefix+"norm2.bias",{d}),
            linear("attn2.to_q"),linear("attn2.to_k"),linear("attn2.to_v"),
            linear("attn2.add_k_proj"),linear("attn2.add_v_proj"),linear("attn2.to_out.0"),
            weight("attn2.norm_q"),weight("attn2.norm_k"),weight("attn2.norm_added_k"),
            linear("ffn.net.0.proj",d,ffn),linear("ffn.net.2",ffn,d)};
}

struct Input {
    Vec tokens,temb,projected;
};
Input prepare(const Weights& w,Shape s,Data latent,Data first,int step) {
    tensor::ProfileScope phase("patch");
    auto rows=patch(s,latent,first);
    auto kernel=w.get("patch_embedding.weight",{d,36,1,2,2});
    auto bias=w.get("patch_embedding.bias",{d});
    Vec tokens(size_t(s.tokens())*d);
    tensor::linear(rows.data(),kernel.data(),bias.data(),tokens.data(),s.tokens(),144,d);
    auto t=timestep(w,int(1000*UniPC::sigma(step))),activated=t;
    silu(activated);
    return {std::move(tokens),std::move(t),w.linear(activated,"condition_embedder.time_proj",d,6*d)};
}

struct Network {
    const Weights& w;
    Shape shape;
    tensor::SkyRunner& runner;
    int layers;
    std::vector<tensor::SkyBlock> blocks;
};

Vec predict(const Network& net,const Input& prepared,Data text,Data vision,bool blank) {
    auto& w=net.w;
    auto s=net.shape;
    tensor::ProfileScope branch("predict",-1,-1,blank?"blank":"prompt");
    const auto& [tokens,temb,projected]=prepared;
    const bool project_on_device=net.layers==30 && net.runner.resident();
    Vec x(tokens.begin(),tokens.end());
    for(int i=0;i<net.layers;++i) {
        w.progress.check();
        tensor::ProfileScope layer("block",-1,i);
        const auto block="blocks."+to_string(i)+".";
        Vec m(projected.begin(),projected.end());
        add(m,w.get(block+"scale_shift_table",{1,6,d}));
        int done=net.runner.enabled()?net.runner.run(i,blank,net.blocks[i],x,m,text,vision,
                    i==0,!project_on_device && i+1==net.layers):0;
        if(done==3) continue;
        if(done<1) {
            tensor::ProfileScope phase("self");
            auto msa=self(w,s,modulate(x,m),block+"attn1.");
            residual(x,w.linear(msa,block+"attn1.to_out.0",d,d),Data(m).subspan(2*d,d));
        }
        if(done<2) {
            tensor::ProfileScope phase("cross");
            auto ctx=cross(w,w.norm(x,block+"norm2",d,1e-6f),block+"attn2.",text,vision);
            add(x,w.linear(ctx,block+"attn2.to_out.0",d,d));
        }
        // The FFN expands width 1536 to 8960. Bound working storage even
        // at 51,000 tokens by finishing one tile before the next.
        tensor::ProfileScope phase("ffn");
        for(int r=0;r<s.tokens();r+=1024) {
            w.progress.check();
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
    if(net.layers==1) return x;
    Vec params(2*d);
    for(int i=0;i<2*d;++i) params[i]=temb[i%d];
    add(params,w.get("scale_shift_table",{1,2,d}));
    if(project_on_device) {
        Vec flow(size_t(s.tokens())*64);
        net.runner.finish(params,{w.get("proj_out.weight",{64,d}),w.get("proj_out.bias",{64})},flow);
        return unpatch(s,flow);
    }
    return unpatch(s,w.linear(modulate(x,params),"proj_out",d,64));
}
}

Vec noise(size_t count,uint32_t seed) {
    require(count%2==0,"expected an even number of random values");
    // Fixed Box-Muller transform of MT19937 words, shared with reference_video.py.
    Vec x(count);
    std::mt19937 generator(seed);
    for(size_t i=0;i<count;i+=2) {
        auto radius=std::sqrt(-2*std::log((generator()+.5)/4294967296.));
        auto angle=2*std::numbers::pi*((generator()+.5)/4294967296.);
        x[i]=float(radius*std::cos(angle));
        x[i+1]=float(radius*std::sin(angle));
    }
    return x;
}

namespace {
string environment(const char* key,const char* fallback) {
    char* raw=nullptr;
    size_t count=0;
    require(_dupenv_s(&raw,&count,key)==0,"cannot read environment");
    std::unique_ptr<char,decltype(&std::free)> owned(raw,&std::free);
    return raw && *raw?raw:fallback;
}
int kv_count() {
    auto value=environment("DR_SKY_KV_BLOCKS","30");
    int n=0;
    auto end=value.data()+value.size();
    auto [stop,error]=std::from_chars(value.data(),end,n);
    require(error==std::errc{} && stop==end && n>=0 && n<=30,"DR_SKY_KV_BLOCKS must be 0..30");
    return n;
}
}

Vec diffuse(const Path& root,Shape s,Conditions& c,uint32_t seed,Progress& p,Json& meta,Replay* replay) {
    tensor::ProfileScope diffusion("diffusion");
    const bool block=replay && replay->block;
    const int steps=replay?replay->steps:UniPC::steps;
    const int runs=replay?1+replay->warmup+replay->repeats:1;
    require(steps==1 || steps==UniPC::steps,"unsupported replay schedule");
    p.begin_stage("diffusion",steps);
    const string path=replay && !replay->path.empty()?replay->path:environment("DR_SKY_PATH","resident");
    const bool cross_on_device=path=="cross" || path=="block" || path=="resident";
    const int kv=!cross_on_device?0:replay && replay->kv_blocks>=0?replay->kv_blocks:kv_count();
    const auto start=service::Clock::now();
    auto cfg=read(root/"transformer/config.json");
    require(cfg.at("_class_name")=="SkyReelsV2Transformer3DModel" && cfg.at("num_layers")==30 &&
            cfg.at("num_attention_heads")==heads && cfg.at("attention_head_dim")==dim &&
            cfg.at("ffn_dim")==ffn && cfg.at("patch_size")==Json::array({1,2,2}) &&
            cfg.at("num_frame_per_block")==1 && cfg.at("inject_sample_info")==false,
            "unsupported transformer config");
    Weights w(root/"transformer/diffusion_pytorch_model.safetensors.index.json",p);
    meta["transformer_map_ms"]=service::elapsed(start);
    const int ffn_bits=replay?replay->ffn_bits:32;
    tensor::SkyRunner runner(s.width,s.height,s.frames,path,kv,[&]{p.check();},ffn_bits);
    require(ffn_bits==32 || (runner.enabled() && (path=="block" || path=="resident")),
            "experimental FFN storage requires CUDA block or resident execution");
    std::optional<tensor::WeightCache> cache;
    Network net{w,s,runner,block?1:30,{}};
    if(!runner.enabled()) cache.emplace(w.weights);
    else {
        if(auto bytes=runner.host_cache_limit()) cache.emplace(w.weights,bytes);
        for(int i=0;i<net.layers;++i) net.blocks.push_back(views(w,i));
    }
    meta["requested_path"]=path;
    meta["effective_path"]=runner.enabled()?path:"legacy";
    meta["kv_blocks"]=kv;
    {
        tensor::ProfileScope scope("condition_projection");
        project(w,c);
    }
    const Vec initial=noise(size_t(s.tokens())*64,seed);
    auto samples=[&](const string& key,const Vec& x) {
        meta["latent_samples"][key]=Vec(x.begin(),x.begin()+8);
        if(replay) replay->tensors[key]=x;
    };
    samples("initial",initial);
    Input fixed;
    if(block) {
        fixed=prepare(w,s,initial,c.first,0);
        replay->tensors["tokens"]=fixed.tokens;
        replay->tensors["modulation"]=fixed.projected;
        replay->tensors["context"]=c.text;
        replay->tensors["image_context"]=c.vision;
    }
    meta["transformer_setup_ms"]=service::elapsed(start);
    Vec x;
    for(int run=0;run<runs;++run) {
        p.completed=0;
        auto before=tensor::counters();
        auto tick=service::Clock::now();
        if(block) {
            tensor::ProfileScope step("step",1);
            x=predict(net,fixed,c.text,c.vision,false);
            p.completed=1;
        } else {
            // Never carry scheduler history between repetitions.
            UniPC scheduler;
            x=initial;
            for(int i=0;i<steps;++i) {
                p.check();
                tensor::ProfileScope step("step",i+1);
                auto input=prepare(w,s,x,c.first,i);
                auto predicted=predict(net,input,c.text,c.vision,false);
                auto blank=predict(net,input,c.blank,c.vision,true);
                for(size_t j=0;j<x.size();++j) predicted[j]=blank[j]+5*(predicted[j]-blank[j]);
                scheduler.advance(x,predicted);
                require(std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);}),"nonfinite latent");
                if(run+1==runs && (i==0 || i==14 || i==29 || (replay && replay->all_steps)))
                    samples(to_string(i+1),x);
                p.completed=i+1;
            }
        }
        const auto ms=service::elapsed(tick);
        if(replay && replay->measured) replay->measured(run,ms,tensor::stats_json(before,tensor::counters()));
    }
    if(block) replay->tensors["block"]=x;
    meta["sky_cuda"]=runner.stats();
    if(replay && ffn_bits!=32 && replay->storage_digest) {
        auto audit=service::Clock::now();
        meta["ffn_storage_manifest"]=runner.packed_ffn_manifest(replay->storage_digest);
        meta["ffn_storage_audit_ms"]=service::elapsed(audit);
    }
    return x;
}
} // namespace dr::gen::sky
