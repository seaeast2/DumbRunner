#include "service/synthesis.h"
#include "media/encode.h"
#include "media/media.h"
#include <cmath>
#include <fstream>
#include <iostream>

using namespace dr;
using namespace dr::service;
namespace fs=std::filesystem;
namespace {
void require(bool yes) { if(!yes) throw std::runtime_error("synthesis check failed"); }
template<class F> void rejects(F call) {
    try { call(); } catch(const std::exception&) { return; }
    throw std::runtime_error("unexpected success");
}
std::vector<uint8_t> read(const fs::path& path) {
    std::ifstream file(path,std::ios::binary);
    return {std::istreambuf_iterator<char>(file),{}};
}
}
int main() try {
    auto dir=fs::current_path();
    for(int ms=250;ms<=4000;++ms) {
        auto c=frame_count(ms);
        require(c.output==int(std::nearbyint(ms*24./1000.)));
        require(c.inference>=9 && (c.inference-1)%4==0 && c.inference>=c.output);
        require(c.inference==std::max(9,4*int(std::ceil((std::ceil(ms*24./1000.)-1)/4))+1));
    }
    rejects([]{frame_count(249);}); rejects([]{frame_count(4001);});
    rejects([&]{Output bad(dir,UINT64_MAX);});
    fs::path staging;
    {
        Output out(dir,100000);
        staging=out.path;
        std::vector<float> pcm(24000,0.1f);
        pcm[0]=2; pcm[1]=-2;
        require(media::write_wav(out.path,pcm,24000)==2./24000);
        auto wav=read(out.path);
        require(wav.size()==48044 && wav[44]==255 && wav[45]==127 && wav[46]==1 && wav[47]==128);
        auto sound=media::decode(wav);
        require(sound.has_audio && !sound.has_video && sound.pcm.size()==16000);
        pcm[10]=NAN;
        rejects([&]{media::write_wav(out.path,pcm,24000);});
        rejects([&]{media::write_wav(out.path,{},24000);});
    }
    require(!fs::exists(staging));
    constexpr int w=128,h=96;
    std::vector<uint8_t> rgb(w*h*3);
    for(size_t i=0;i<rgb.size();i+=3) rgb[i+(i/3%w)*3/w]=255;
    Output png(dir,100000);
    media::write_png(png.path,rgb,w,h);
    auto image=media::decode(read(png.path));
    require(image.is_image && image.frames.at(0).rgb==rgb);
    for(bool raw:{true,false}) {
        Output out(dir,1000000);
        {
            media::VideoWriter video(out.path,w,h,raw);
            for(int i=0;i<24;++i) video.push(rgb);
            video.finish(24);
        }
        auto bytes=read(out.path);
        if(raw) {
            require(bytes.size()==24*rgb.size() && std::equal(rgb.begin(),rgb.end(),bytes.begin()));
        } else {
            auto movie=media::decode(bytes);
            require(movie.has_video && !movie.is_image && !movie.has_audio && movie.duration_ms==1000);
            require(movie.frames.front().width==w && movie.frames.front().height==h);
        }
    }
    for(int i=0;i<20;++i) {
        fs::path temp;
        rejects([&]{
            Output cancel(dir,1000000);
            temp=cancel.path;
            media::VideoWriter video(temp,w,h,true);
            video.push(rgb);
            Progress p; p.cancel=true; p.check();
        });
        require(!fs::exists(temp));
    }
    Output dest(dir,1024);
    auto original=read(png.path);
    rejects([&]{dest.publish(png.path,false);});
    require(read(png.path)==original);
    dest.publish(png.path,true);
    require(read(png.path).empty());
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
