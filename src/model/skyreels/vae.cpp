#include "vae_tiles.h"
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
    tensor::SpatialHistory device;
    void push(Vec x) {a=std::move(b);b=std::move(x);}
};
enum class Op { Causal, Temporal, Point, Down, Up, SpatialPoint };

// Stream a single frame through the Wan VAE. Every causal layer retains its
// own two inputs, independent of other frame rates and other requests.
struct Wan {
    Weights model;
    size_t history_budget=0;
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
        // Temporal downsampling sometimes advances past.a/b without a
        // convolution. Only causal layers consume every input in order.
        if(history_budget && op==Op::Causal && x.c>=32 && out>=32 && past.b.empty())
            history_budget-=past.device.reserve(x.values.size(),history_budget);
        if(tensor::try_spatial(shape,x.values.data(),past.a.empty()?nullptr:past.a.data(),
                               past.b.empty()?nullptr:past.b.data(),weights.data(),bias.data(),y.values.data(),
                               &past.device)) {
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
    }

    void decode_region(Shape s,Data latent,int index,const vae_tiles::Tile& tile,const EmitFrame& emit) {
        model.progress.check();
        Plane x(tile.width,tile.height,16);
        for(int y=0;y<tile.height;++y) {
            size_t start=(size_t(index)*s.area()+(tile.y+y)*s.width+tile.x)*16;
            auto row=x.values.data()+size_t(y)*tile.width*16;
            for(int j=0;j<tile.width*16;++j)
                row[j]=latent[start+j]*scale[j%16]+mean[j%16];
        }
        x=conv("post_quant_conv",std::move(x),16,Op::Point);
        x=conv("decoder.conv_in",std::move(x),384);
        decode(middle("decoder.mid_block.",std::move(x)),0,index==0,emit);
    }
};

void check_shape(Shape s) {
    require(s.width>0 && s.width<=120 && s.height>0 && s.height<=120 &&
            s.frames>0 && s.frames<=25,"invalid VAE shape");
}
}

Vec encode_vae(const Path& root,Shape s,const Pixels& image,Progress& p) {
    p.begin_stage("vae_encode",1+(s.frames-1)*4);
    Wan vae(root,p);
    Vec first;
    first.reserve(size_t(s.tokens())*64);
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

static void decode_frames(Wan& vae,Shape s,Data latent,const EmitFrame& emit,Progress& p) {
    check_shape(s);
    require(latent.size()==size_t(s.frames)*s.area()*16,"VAE latent size");
    for(int i=0;i<s.frames;++i)
        vae.decode_region(s,latent,i,{0,0,s.width,s.height},[&](auto rgb) {
            emit(rgb);
            ++p.completed;
        });
}

void decode_vae(const Path& root,Shape s,Data latent,const EmitFrame& emit,Progress& p) {
    p.begin_stage("vae_decode",1+(s.frames-1)*4);
    Wan vae(root,p);
    decode_frames(vae,s,latent,emit,p);
}

namespace vae_tiles {
std::vector<Tile> split(Shape s,int edge,int overlap) {
    check_shape(s);
    require(edge>0 && edge<=120 && overlap>=0 && overlap<=edge/2,"invalid VAE tile overlap");
    std::vector<Tile> tiles;
    // A clipped last tile preserves the requested overlap. Shifting it back
    // would silently increase the overlap and duplicate temporal state.
    int covered=0;
    for(int y=0;;y+=edge-overlap) {
        for(int x=0;;x+=edge-overlap) {
            Tile tile{x,y,std::min(edge,s.width-x),std::min(edge,s.height-y)};
            covered+=tile.width*tile.height;
            // Bound aggregate histories independently of the duration. This
            // experiment may retain up to twice a 960x544 full-frame history.
            require(tiles.size()<64 && covered<=2*120*68,"VAE tile history budget exceeded");
            tiles.push_back(tile);
            if(x+edge>=s.width) break;
        }
        if(y+edge>=s.height) break;
    }
    return tiles;
}

Frame::Frame(Shape s,int overlap) {
    check_shape(s);
    require(overlap>=0 && overlap<=60,"invalid VAE feather width");
    width=s.width*8;
    height=s.height*8;
    fade=overlap*8;
    values.resize(width*height*3);
    weights.resize(width*height);
}

void Frame::accumulate(Tile tile,std::span<const uint8_t> rgb) {
    require(tile.x>=0 && tile.x<width/8 && tile.y>=0 && tile.y<height/8 &&
            tile.width>0 && tile.width<=width/8-tile.x && tile.height>0 && tile.height<=height/8-tile.y,
            "invalid VAE tile placement");
    const int left=tile.x*8,top=tile.y*8,w=tile.width*8,h=tile.height*8;
    require(rgb.size()==size_t(w)*h*3,"VAE tile channel count");
    // Pixel centers in a shared strip get complementary ramp weights.
    auto taper=[&](int x,int start,int size,int total) {
        if(start>0 && x<fade) return (x+.5f)/fade;
        if(start+size<total && size-x<=fade) return (size-x-.5f)/fade;
        return 1.f;
    };
    for(int y=0;y<h;++y) {
        const float wy=taper(y,top,h,height);
        for(int x=0;x<w;++x) {
            const int dst=(top+y)*width+left+x,src=y*w+x;
            const float weight=wy*taper(x,left,w,width);
            weights[dst]+=weight;
            for(int c=0;c<3;++c) values[dst*3+c]+=weight*rgb[src*3+c];
        }
    }
}

Pixels Frame::finish() const {
    Pixels rgb(values.size());
    for(size_t i=0;i<weights.size();++i) {
        require(std::abs(weights[i]-1.f)<1e-5f,"missing or duplicate VAE tile");
        for(int c=0;c<3;++c)
            rgb[i*3+c]=uint8_t(std::nearbyint(std::clamp(values[i*3+c]/weights[i],0.f,255.f)));
    }
    return rgb;
}

Json decode(const Path& root,Shape s,Data latent,int edge,int overlap,const EmitFrame& emit,Progress& p,
            size_t history_budget) {
    auto tiles=split(s,edge,overlap);
    require(latent.size()==size_t(s.frames)*s.area()*16,"VAE latent size");
    p.begin_stage("vae_decode",1+(s.frames-1)*4);
    p.check();
    Wan vae(root,p);
    vae.history_budget=history_budget;
    if(history_budget && tiles.size()==1) {
        // Isolate the temporal cache from tile copies and feather blending.
        decode_frames(vae,s,latent,emit,p);
        return {{"tile_count",1},{"device_history_budget_bytes",history_budget},
                {"device_history_allocated_bytes",history_budget-vae.history_budget}};
    }
    // Temporal state belongs to one spatial position in one tile. Packed
    // convolution kernels and immutable mappings are shared by all tiles.
    std::vector<decltype(vae.history)> histories(tiles.size());
    size_t peak_history=0,peak_blend=0;
    for(int i=0;i<s.frames;++i) {
        // Keep only the current temporal upsampler group in flight.
        const int count=i?4:1;
        std::vector<Frame> group;
        for(int j=0;j<count;++j) group.emplace_back(s,overlap);
        peak_blend=std::max(peak_blend,group.front().bytes()*group.size());
        size_t retained=0;
        for(size_t t=0;t<tiles.size();++t) {
            int n=0;
            vae.history.swap(histories[t]);
            vae.decode_region(s,latent,i,tiles[t],[&](auto rgb) {
                require(n<count,"too many VAE tile frames");
                group[n++].accumulate(tiles[t],rgb);
            });
            require(n==count,"missing VAE tile frames");
            vae.history.swap(histories[t]);
            for(const auto& pair:histories[t])
                retained+=(pair.second.a.capacity()+pair.second.b.capacity())*sizeof(float);
        }
        peak_history=std::max(peak_history,retained);
        for(auto& frame:group) {
            p.check();
            auto rgb=frame.finish();
            emit(rgb);
            ++p.completed;
        }
    }
    return {{"tile_count",tiles.size()},{"peak_retained_history_bytes",peak_history},
            {"device_history_budget_bytes",history_budget},{"device_history_allocated_bytes",history_budget-vae.history_budget},
            {"peak_blend_bytes",peak_blend}};
}
}
} // namespace dr::gen::sky
