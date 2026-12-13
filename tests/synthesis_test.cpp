#include "service/synthesis.h"
#include "media/encode.h"
#include "media/media.h"
#include "tensor/ops.h"
#include <cmath>
#include <cstdlib>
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
void profiling() {
    using namespace dr::tensor;
    require(_putenv_s("DR_PROFILE","1")==0);
    configure(Device::Cpu,1,1234);
    require(reserve_bytes()==1234 && configured_device()==Device::Cpu);
    const float x[]={1,2},w[]={3,4};
    float y=0;
    const auto before=counters();
    {
        Workspace workspace([]{});
        ProfileScope outer("step",7);
        {
            ProfileScope inner("block",-1,2,"blank");
            linear(x,w,nullptr,&y,1,2,1);
            record_allocation(128,true);
            record_allocation(64);
            record_cache_use(80);
            record_cache(80,false,"cold");
            record_cache(80,true);
            record_copy(Payload::Weight,true,80);
            record_copy(Payload::ConditionKV,true,16);
            record_copy(Payload::Result,false,4);
            record_cache_use(80,false);
            record_free(128,true);
            record_free(64);
        }
        record_copy(Payload::Activation,true,8);
        record_copy(Payload::Activation,false,8);
    }
    auto report=stats_json();
    require(y==11 && report.at("profiling")==true && report.at("cpu_linear")==1);
    require(report.at("h2d_bytes")==104 && report.at("d2h_bytes")==12);
    require(report.at("h2d_calls")==3 && report.at("d2h_calls")==2);
    require(report.at("peak_gpu_allocated_bytes")==192 && report.at("gpu_live_bytes")==0);
    require(report.at("peak_cache_reserved_bytes")==128 && report.at("peak_cache_used_bytes")==80);
    require(report.at("cache_hit_bytes")==80 && report.at("cache_miss_bytes")==80);
    require(report.at("copies").at("weight").at("h2d_bytes")==80);
    require(report.at("copies").at("condition_kv").at("h2d_bytes")==16);
    const auto& inner=report.at("profile").at(0);
    require(inner.at("stage")=="block" && inner.at("step")==7 && inner.at("block")==2);
    require(inner.at("condition")=="blank" && inner.at("h2d_bytes")==96 && inner.at("d2h_bytes")==4);
    require(inner.at("peak_gpu_allocated_bytes")==192 && inner.at("cpu_ops").at("linear").at("calls")==1);
    require(report.at("profile").at(1).at("h2d_bytes")==104);
    auto mid=counters();
    record_copy(Payload::Bias,true,4);
    require(stats_json(mid,counters()).at("h2d_bytes")==4);
    require(stats_json(before,counters()).at("h2d_bytes")==108);
    require(_putenv_s("DR_PROFILE","0")==0);
    configure(Device::Cpu,1);
    { ProfileScope off("disabled"); linear(x,w,nullptr,&y,1,2,1); }
    report=stats_json();
    require(report.at("profile").empty() && report.at("cpu_ops").empty() && report.at("profiling")==false);
    require(report.at("h2d_bytes")==0 && report.at("cpu_linear")==1 && report.at("cache_hits")==0);
}
void digest(const fs::path& dir) {
    Output input(dir,2<<20);
    {
        std::ofstream out(input.path,std::ios::binary);
        out<<std::string(2<<20,'x');
        require(bool(out));
    }
    VerifiedFiles locks;
    DigestStats partial,complete;
    int checks=0;
    rejects([&]{file_digest(input.path,locks,[&]{
        if(++checks==2) throw Error(409,"cancelled","cancel digest");
    },&partial);});
    require(partial.bytes==(1<<20) && locks.empty());
    require(file_digest(input.path,locks,{},&complete)=="6932fd31e5daf4739b9fa78ff777b2831b0995cc1d0b0093cac80601902013bc");
    require(complete.bytes==(2<<20) && complete.hash_ms>=0 && complete.read_ms>=0 && locks.size()==1);
    require(!std::ofstream(input.path,std::ios::binary));
    locks.clear();
    require(bool(std::ofstream(input.path,std::ios::binary)));
}
void cancel_verification(const fs::path& dir) {
    Output manifest(dir,1024),first(dir,1),second(dir,1),result(dir,1);
    auto model=std::make_shared<Generator>();
    model->role="tts";
    model->root=dir;
    model->manifest_path=manifest.path;
    auto hash=[](const fs::path& path) {
        VerifiedFiles locks;
        return file_digest(path,locks,{});
    };
    for(auto* file:{&first,&second}) {
        std::ofstream(file->path,std::ios::binary).put('x');
        model->manifest["files"].push_back({{"path",file->path.filename().string()},
                                             {"bytes",1},{"sha256",hash(file->path)}});
    }
    std::ofstream(manifest.path,std::ios::binary)<<model->manifest.dump();
    model->manifest_sha256=hash(manifest.path);
    auto writable=[](const Output& file) {
        return bool(std::fstream(file.path,std::ios::in|std::ios::out|std::ios::binary));
    };
    auto released=[&] {
        auto state=model->describe();
        require(state.at("files_present")==true && state.at("sha256_verified")==false);
        require(state.at("ready")==false && state.at("execution_verified")==false);
        require(writable(manifest) && writable(first) && writable(second));
    };
    Progress p;
    Json metrics;
    try {
        model->verify([&] {
            // Cancel inside the second digest, with the first two handles still held.
            if(!writable(second)) {
                require(!writable(manifest) && !writable(first));
                p.cancel=true;
            }
            p.check();
        },metrics);
        require(false);
    } catch(const Error& e) { require(e.status==409 && e.code=="cancelled"); }
    released();
    // A late HTTP cancellation must also discard the lease before the next request.
    for(bool success:{false,true}) {
        result.pending_model=model;
        result.pending_verification=model->verify([]{},metrics);
        require(metrics.at("hit")==false && metrics.at("read_bytes")==fs::file_size(manifest.path)+2);
        require(model->describe().at("execution_verified")==false && !writable(second));
        result.finish(success);
        if(!success) released();
        else require(model->describe().at("execution_verified")==metrics.at("identity_pinned"));
    }
    model->release();
    released();
}
}
int main() try {
    auto dir=fs::current_path();
    profiling();
    digest(dir);
    cancel_verification(dir);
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
