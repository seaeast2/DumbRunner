#include "model/qwen3_tts/tts.h"
#include "model/diffusion/image.h"
#include "model/skyreels/video.h"
#include <thread>
#include <cmath>

// Exercise the real server, queue, manifest checks, encoders, transactions
// and CLI without installing weights. This TU belongs only to generation_fixture.
namespace dr::gen {
using service::Progress;
using service::Json;
using Root=const std::filesystem::path&;
std::vector<float> speak(Root,const Json&,Progress& progress,Json&) {
    progress.stage="waveform";
    std::vector<float> wave(24000);
    for(int i=0;i<24000;++i) wave[i]=.2f*std::sin(i*.05f);
    return wave;
}
std::vector<uint8_t> image(Root,const Json& fields,int w,int h,Progress& progress,Json&) {
    progress.stage="diffusion";
    progress.total=4;
    for(int i=0;i<4;++i) {
        progress.check();
        if(fields.at("prompt")=="slow") std::this_thread::sleep_for(std::chrono::milliseconds(400));
        progress.completed=i+1;
    }
    std::vector<uint8_t> rgb(size_t(w)*h*3);
    for(int i=0;i<w*h;++i) rgb[i*3+(i%w)*3/w]=255;
    return rgb;
}
void video(Root,const Json&,int w,int h,int frames,std::span<const uint8_t> rgb,int,int,
           const EmitFrame& emit,Progress& progress,Json&) {
    progress.stage="decoding";
    progress.total=frames;
    std::vector<uint8_t> next(size_t(w)*h*3);
    for(int i=0;i<frames;++i) {
        progress.check();
        std::fill(next.begin(),next.end(),uint8_t(rgb.front()-i));
        emit(next);
        progress.completed=i+1;
    }
}
}
