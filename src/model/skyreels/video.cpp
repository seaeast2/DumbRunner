#include "pipeline.h"

namespace dr::gen::sky {
double UniPC::sigma(int i) {
    // Diffusers 0.36.0 builds reversed (1 - linspace(1, 1/1000, 31))
    // before applying the Worker's flow_shift=5. Later releases differ.
    const auto s=.999*(steps-i)/steps;
    return 5*s/(1+4*s);
}

void UniPC::advance(Vec& x,Data flow) {
    require(step<steps && x.size()==flow.size() && (!step || x.size()==previous.size()),"UniPC state");
    auto s=[](int i) {return float(sigma(i));};
    auto lambda=[&](int i) {return std::log((1.-s(i))/s(i));};
    Vec denoised(x.size());
    for(size_t j=0;j<x.size();++j) denoised[j]=x[j]-s(step)*flow[j];

    // UniC for the preceding prediction. The two coefficients solve
    // [1,1; r,1] * rho = b where B(h)=expm1(-h) (bh2).
    if(step) {
        double h=lambda(step)-lambda(step-1), B=std::expm1(-h);
        double past=0,current=.5;
        if(step>1) {
            double r=(lambda(step-2)-lambda(step-1))/h;
            double phi2=B/(-h)-1, b1=phi2/B, b2=2*(phi2/(-h)-.5)/B;
            double first=(b1-b2)/(1-r);
            past=first/r;
            current=b1-first;
        }
        float ratio=s(step)/s(step-1), gain=float(-(1.-s(step))*B);
        for(size_t j=0;j<x.size();++j) {
            float diff=float(current)*(denoised[j]-previous[j]);
            if(step>1) diff+=float(past)*(older[j]-previous[j]);
            x[j]=ratio*last[j]+gain*(previous[j]+diff);
        }
    }
    older=std::move(previous);
    previous=std::move(denoised);
    last=x;
    // UniP starts and ends at first order. The final sigma is exactly zero.
    if(step==steps-1) x=previous;
    else {
        double h=lambda(step+1)-lambda(step);
        float ratio=s(step+1)/s(step), gain=float(-(1.-s(step+1))*std::expm1(-h));
        float coeff=step?float(.5*h/(lambda(step-1)-lambda(step))):0.f;
        for(size_t j=0;j<x.size();++j) {
            float diff=step?coeff*(older[j]-previous[j]):0.f;
            x[j]=ratio*x[j]+gain*(previous[j]+diff);
        }
    }
    ++step;
}

Conditions condition(const Path& root,Shape shape,const Pixels& image,const string& prompt,Progress& p,Json& meta) {
    Conditions c;
    auto run=[&](const char* name,auto fn) {
        auto start=service::Clock::now();
        tensor::ProfileScope scope(name);
        fn();
        meta[string(name)+"_ms"]=service::elapsed(start);
    };
    run("umt5",[&]{encode_text(root,prompt,c,p,meta);});
    run("clip",[&]{c.vision=encode_image(root,image,shape.width*8,shape.height*8,p);});
    run("vae_encode",[&]{c.first=encode_vae(root,shape,image,p);});
    return c;
}
}

namespace dr::gen {
void video(const std::filesystem::path& root,const service::Json& fields,int width,int height,
           int frames,std::span<const uint8_t> rgb,int src_w,int src_h,const EmitFrame& emit,
           service::Progress& p,service::Json& meta) {
    using namespace sky;
    p.check();
    require(((width==544 && (height==960 || height==544)) || (width==960 && height==544)) &&
            frames>=9 && frames<=97 && frames%4==1,"invalid inference dimensions");
    auto index=read(root/"model_index.json");
    auto scheduler=read(root/"scheduler/scheduler_config.json");
    require(index.at("_class_name")=="SkyReelsV2ImageToVideoPipeline" &&
            scheduler.at("_class_name")=="UniPCMultistepScheduler" &&
            scheduler.at("solver_order")==2 && scheduler.at("solver_type")=="bh2" &&
            scheduler.at("prediction_type")=="flow_prediction" && scheduler.at("use_flow_sigmas")==true,
            "unsupported model or scheduler");
    const Shape shape{width/8,height/8,1+(frames-1)/4};
    const auto image=pad(rgb,src_w,src_h,width,height);
    meta["scheduler"]="UniPC-bh2";
    meta["flow_shift"]=5;
    meta["guidance"]=5;
    meta["steps"]=UniPC::steps;
    meta["latent_shape_thwc"]={shape.frames,shape.height,shape.width,16};
    auto c=condition(root,shape,image,fields.at("prompt").get<string>(),p,meta);
    auto t=service::Clock::now();
    auto latent=diffuse(root,shape,c,fields.at("seed").get<uint32_t>(),p,meta);
    c={};
    meta["diffusion_ms"]=service::elapsed(t);
    t=service::Clock::now();
    tensor::ProfileScope scope("vae_decode");
    decode_vae(root,shape,latent,emit,p);
    meta["vae_decode_ms"]=service::elapsed(t);
}
}
