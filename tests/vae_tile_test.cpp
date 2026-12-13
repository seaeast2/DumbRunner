#include "model/skyreels/vae_tiles.h"
#include <charconv>
#include <iostream>

using namespace dr;
using namespace dr::gen::sky;
namespace {
using vae_tiles::Frame;
using vae_tiles::Tile;

void unit_tests() {
    // Odd edges, a clipped last tile, a single tile, zero and maximal overlap.
    const Shape s{11,7,3};
    Pixels pattern(s.area()*64*3);
    for(size_t i=0;i<pattern.size();++i) pattern[i]=uint8_t((i*23+17)%256);
    for(auto [edge,overlap]:std::array<std::pair<int,int>,5>{{{5,2},{6,1},{6,3},{6,0},{12,4}}}) {
        Frame result(s,overlap);
        auto tiles=vae_tiles::split(s,edge,overlap);
        for(auto tile:tiles) {
            Pixels part;
            for(int y=0;y<tile.height*8;++y) {
                auto it=pattern.begin()+((tile.y*8+y)*s.width*8+tile.x*8)*3;
                part.insert(part.end(),it,it+tile.width*8*3);
            }
            result.accumulate(tile,part);
        }
        require(result.finish()==pattern,"tile coordinate alignment");
    }
    const Shape strip{3,1,1};
    Frame blend(strip,1);
    blend.accumulate({0,0,2,1},Pixels(16*8*3,0));
    blend.accumulate({1,0,2,1},Pixels(16*8*3,160));
    auto pixels=blend.finish();
    for(int x=0;x<24;++x)
        require(pixels[x*3]==(x<8?0:x>=16?160:10+20*(x-8)),"overlap ramp");
    auto rejects=[](auto fn) {
        try {fn();} catch(const std::runtime_error&) {return true;}
        return false;
    };
    require(rejects([&]{vae_tiles::split(s,4,3);}) &&
            rejects([&]{vae_tiles::split(s,0,0);}) &&
            rejects([&]{vae_tiles::split({120,68,25},2,1);}) &&
            rejects([&]{Frame(s,1).finish();}) &&
            rejects([&]{blend.accumulate({1,0,3,1},{});}),"unsafe VAE tile shape");
}

struct Args {
    Path root,latent;
    Shape s{68,68,3};
    int edge=40,overlap=8,history_mib=0;
    string device="auto";
    Args(int argc,char** argv) {
        for(int i=1;i<argc;i+=2) {
            require(i+1<argc,"missing value");
            string arg=argv[i],value=argv[i+1];
            auto integer=[&] {
                int n=0;
                auto end=value.data()+value.size();
                auto [stop,ec]=std::from_chars(value.data(),end,n);
                require(ec==std::errc{} && stop==end,"invalid integer");
                return n;
            };
            if(arg=="--root") root=Path(std::u8string(value.begin(),value.end()));
            else if(arg=="--latent") latent=Path(std::u8string(value.begin(),value.end()));
            else if(arg=="--device") device=value;
            else if(arg=="--width") s.width=integer();
            else if(arg=="--height") s.height=integer();
            else if(arg=="--frames") s.frames=integer();
            else if(arg=="--tile") edge=integer();
            else if(arg=="--overlap") overlap=integer();
            else if(arg=="--history-mib") history_mib=integer();
            else require(false,"unknown VAE tile option");
        }
        require(!root.empty(),"--root is required");
        require(history_mib>=0 && history_mib<=8192,"invalid temporal cache budget");
        require(device=="cpu" || device=="auto" || device=="cuda","invalid device");
    }
};

Vec latents(const Args& args) {
    const size_t n=size_t(args.s.area())*args.s.frames*16;
    if(args.latent.empty()) return noise(n,42);
    std::ifstream input(args.latent,std::ios::binary);
    require(input && std::filesystem::file_size(args.latent)==n*sizeof(float),"latent THWC F32 size");
    Vec values(n);
    input.read(reinterpret_cast<char*>(values.data()),std::streamsize(n*sizeof(float)));
    require(input && std::all_of(values.begin(),values.end(),[](float v){return std::isfinite(v);}),
            "invalid latent tensor");
    return values;
}

struct Deviations {
    uint64_t count=0,absolute=0,flicker_count=0,flicker=0;
    int peak=0,peak_flicker=0;
    void measure(int delta,int previous,bool first) {
        ++count;
        absolute+=std::abs(delta);
        peak=std::max(peak,std::abs(delta));
        if(!first) {
            int d=std::abs(delta-previous);
            ++flicker_count;
            flicker+=d;
            peak_flicker=std::max(peak_flicker,d);
        }
    }
    Json result() const {
        return {{"samples",count},{"max_abs",peak},{"max_flicker",peak_flicker},
                {"mae",count?Json(double(absolute)/count):Json(nullptr)},
                {"flicker_mae",flicker_count?Json(double(flicker)/flicker_count):Json(nullptr)}};
    }
};

void compare(const Args& args) {
    auto s=args.s;
    auto tiles=vae_tiles::split(s,args.edge,args.overlap);
    auto input=latents(args);
    service::VerifiedFiles locks;
    auto manifest=read("configs/manifests/skyreels-i2v.json");
    for(auto& entry:manifest.at("files")) {
        auto path=entry.at("path").get<string>();
        if(path.starts_with("vae/"))
            require(service::file_digest(args.root/path,locks,{})==entry.at("sha256").get<string>(),"VAE checksum");
    }
    Json report={{"latent_shape_thwc",{s.frames,s.height,s.width,16}},{"tile",args.edge},
                 {"overlap",args.overlap},{"device",args.device},{"synthetic",args.latent.empty()}};
    std::vector<uint8_t> coverage(size_t(s.area())*64);
    for(auto tile:tiles)
        for(int y=0;y<tile.height*8;++y)
            for(int x=0;x<tile.width*8;++x)
                ++coverage[(tile.y*8+y)*s.width*8+tile.x*8+x];
    const int frames=(s.frames-1)*4+1;
    std::vector<Pixels> reference;
    reference.reserve(frames);
    std::vector<int16_t> previous(coverage.size()*3);
    Deviations all,shared;
    auto run=[&](bool tiled) {
        tensor::configure(args.device=="cpu"?tensor::Device::Cpu:
                          args.device=="cuda"?tensor::Device::Cuda:tensor::Device::Auto,4);
        auto& section=report[tiled?"tiled":"full"];
        Progress p;
        int index=0;
        auto emit=[&](std::span<const uint8_t> rgb) {
            require(index<frames && index==p.completed && rgb.size()==previous.size(),"frame order");
            if(!tiled) reference.emplace_back(rgb.begin(),rgb.end());
            else {
                // Compare temporal changes to the changes in the untiled
                // sequence so legitimate motion is not counted as flicker.
                for(size_t i=0;i<rgb.size();++i) {
                    int delta=int(rgb[i])-reference[index][i];
                    all.measure(delta,previous[i],!index);
                    if(coverage[i/3]>1) shared.measure(delta,previous[i],!index);
                    previous[i]=int16_t(delta);
                }
            }
            ++index;
        };
        auto start=service::Clock::now();
        {
            tensor::Workspace ws([&]{p.check();});
            tensor::ProfileScope profile(tiled?"vae_tiled":"vae_full");
            if(tiled) section=vae_tiles::decode(args.root,s,input,args.edge,args.overlap,emit,p,
                                                size_t(args.history_mib)<<20);
            else decode_vae(args.root,s,input,emit,p);
        }
        section["wall_ms"]=service::elapsed(start);
        section["frames"]=index;
        section["metrics"]=tensor::stats_json();
        require(index==frames && p.total==index && p.completed==index,"missing temporal outputs");
        require(tensor::counters().live==0,"leaked VAE workspace");
    };
    run(false);
    run(true);
    report["all_rgb8"]=all.result();
    report["overlap_rgb8"]=shared.result();
    std::cout<<report.dump()<<'\n';
    // Splitting the global mid-block attention changes its key set. Report
    // the resulting drift, but insist on exact output for the single tile.
    require(tiles.size()>1 || all.peak==0,"single tile differs from full frame");
}
}

int main(int argc,char** argv) {
    try {
        unit_tests();
        if(argc>1) compare(Args(argc,argv));
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
