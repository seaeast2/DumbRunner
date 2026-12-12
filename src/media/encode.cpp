#include "encode.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswscale/swscale.h>
}

namespace dr::media {
namespace {
using Path = std::filesystem::path;
std::string filename(const Path& path) {
    auto s = std::filesystem::absolute(path).u8string();
    return {s.begin(), s.end()};
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void written(bool ok) {
    if (!ok) throw WriteError("failed to store generated media");
}
size_t rgb_size(int width, int height) {
    require(width > 0 && height > 0 && width <= 4096 && height <= 4096, "invalid image dimensions");
    return size_t(width) * height * 3;
}
struct Encoder {
    AVCodecContext* ctx = nullptr;
    AVFrame* frame = av_frame_alloc();
    AVPacket* packet = av_packet_alloc();
    ~Encoder() {
        av_packet_free(&packet);
        av_frame_free(&frame);
        avcodec_free_context(&ctx);
    }
    void init(int w, int h, bool png) {
        const auto* codec = avcodec_find_encoder_by_name(png ? "png" : "libopenh264");
        require(codec, "missing FFmpeg encoder");
        ctx = avcodec_alloc_context3(codec);
        if (!frame || !packet || !ctx) throw std::bad_alloc();
        ctx->width = frame->width = w;
        ctx->height = frame->height = h;
        ctx->time_base = {1,24};
        ctx->framerate = {24,1};
        ctx->pix_fmt = png ? AV_PIX_FMT_RGB24 : AV_PIX_FMT_YUV420P;
        frame->format = ctx->pix_fmt;
        if (!png) {
            ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
            ctx->bit_rate = int64_t(w)*h*10;
            ctx->gop_size = 24;
            ctx->max_b_frames = 0;
            ctx->colorspace = frame->colorspace = AVCOL_SPC_BT709;
            ctx->color_range = frame->color_range = AVCOL_RANGE_MPEG;
            ctx->color_primaries = frame->color_primaries = AVCOL_PRI_BT709;
            ctx->color_trc = frame->color_trc = AVCOL_TRC_BT709;
        }
        require(avcodec_open2(ctx, codec, nullptr) >= 0 && av_frame_get_buffer(frame,32) >= 0,
                "cannot initialize media encoder");
    }
};
void verify_movie(const Path& path, int w, int h, int count) {
    struct Reader {
        AVFormatContext* ctx = nullptr;
        AVPacket* packet = av_packet_alloc();
        ~Reader() { avformat_close_input(&ctx); av_packet_free(&packet); }
    } input;
    require(input.packet && avformat_open_input(&input.ctx,filename(path).c_str(),nullptr,nullptr)>=0 &&
            avformat_find_stream_info(input.ctx,nullptr)>=0 && input.ctx->nb_streams==1, "invalid MP4");
    auto* stream = input.ctx->streams[0];
    auto* p = stream->codecpar;
    require(p->codec_id==AV_CODEC_ID_H264 && p->format==AV_PIX_FMT_YUV420P &&
            p->width==w && p->height==h && p->color_range!=AVCOL_RANGE_JPEG &&
            av_cmp_q(stream->avg_frame_rate,{24,1})==0, "unexpected video format");
    int i=0, status;
    while ((status=av_read_frame(input.ctx,input.packet))>=0) {
        require(av_compare_ts(input.packet->pts,stream->time_base,i++,{1,24})==0, "invalid frame PTS");
        av_packet_unref(input.packet);
    }
    require(status==AVERROR_EOF && i==count, "incomplete MP4");
}
}

double write_wav(const Path& path, std::span<const float> samples, int rate) {
    require(rate>=8000 && rate<=192000 && !samples.empty() && samples.size()<=(UINT32_MAX-36)/2,
            "invalid waveform");
    std::ofstream out(path,std::ios::binary);
    auto le=[&](uint32_t n,int bytes=4) {
        for (int i=0;i<bytes;++i) out.put(char(n>>(8*i)));
    };
    const auto bytes=uint32_t(samples.size()*2);
    out.write("RIFF",4); le(bytes+36);
    out.write("WAVEfmt ",8); le(16); le(1,2); le(1,2);
    le(rate); le(rate*2); le(2,2); le(16,2);
    out.write("data",4); le(bytes);
    size_t clipped=0;
    for (float sample:samples) {
        require(std::isfinite(sample),"nonfinite waveform");
        if (std::abs(sample)>1) ++clipped;
        le(uint16_t(int16_t(std::clamp(sample,-1.f,1.f)*32767.f)),2);
    }
    out.close();
    written(bool(out) && std::filesystem::file_size(path)==44ull+bytes);
    return double(clipped)/samples.size();
}

void write_png(const Path& path, std::span<const uint8_t> rgb, int w, int h) {
    require(rgb.size()==rgb_size(w,h),"invalid RGB image");
    Encoder e;
    e.init(w,h,true);
    for (int y=0;y<h;++y)
        std::copy_n(rgb.data()+y*w*3,w*3,e.frame->data[0]+y*e.frame->linesize[0]);
    require(avcodec_send_frame(e.ctx,e.frame)>=0 && avcodec_receive_packet(e.ctx,e.packet)>=0,
            "PNG encode failed");
    std::ofstream out(path,std::ios::binary);
    out.write(reinterpret_cast<const char*>(e.packet->data),e.packet->size);
    out.close();
    written(bool(out));
}

struct VideoWriter::Impl {
    Path path;
    int w,h,count=0;
    bool raw,finished=false;
    Encoder encoder;
    std::ofstream file;
    SwsContext* convert=nullptr;
    AVFormatContext* mux=nullptr;
    AVStream* track=nullptr;
    ~Impl() {
        sws_freeContext(convert);
        if (mux) {
            if (mux->pb) avio_closep(&mux->pb);
            avformat_free_context(mux);
        }
    }
    void init() {
        rgb_size(w,h);
        if (raw) {
            file.open(path,std::ios::binary);
            written(bool(file));
            return;
        }
        require(w%2==0 && h%2==0,"YUV420p requires even dimensions");
        encoder.init(w,h,false);
        convert=sws_getContext(w,h,AV_PIX_FMT_RGB24,w,h,AV_PIX_FMT_YUV420P,SWS_BICUBIC,nullptr,nullptr,nullptr);
        auto* matrix=sws_getCoefficients(SWS_CS_ITU709);
        require(convert && sws_setColorspaceDetails(convert,matrix,1,matrix,0,0,65536,65536)>=0,
                "RGB conversion unavailable");
        require(avformat_alloc_output_context2(&mux,nullptr,"mp4",nullptr)>=0 && mux,"MP4 unavailable");
        track=avformat_new_stream(mux,nullptr);
        require(track && avcodec_parameters_from_context(track->codecpar,encoder.ctx)>=0,"MP4 stream failed");
        track->time_base=encoder.ctx->time_base;
        track->avg_frame_rate={24,1};
        written(avio_open(&mux->pb,filename(path).c_str(),AVIO_FLAG_WRITE)>=0 &&
                avformat_write_header(mux,nullptr)>=0);
    }
    void send(AVFrame* frame) {
        require(avcodec_send_frame(encoder.ctx,frame)>=0,"video encode failed");
        for (;;) {
            auto* packet=encoder.packet;
            int rc=avcodec_receive_packet(encoder.ctx,packet);
            if (rc==AVERROR_EOF || (frame && rc==AVERROR(EAGAIN))) return;
            require(rc>=0,"video packet unavailable");
            packet->duration=1;
            packet->stream_index=track->index;
            av_packet_rescale_ts(packet,encoder.ctx->time_base,track->time_base);
            written(av_interleaved_write_frame(mux,packet)>=0);
        }
    }
};
VideoWriter::VideoWriter(const Path& path,int width,int height,bool raw):state(std::make_unique<Impl>()) {
    state->path=path;
    state->w=width;
    state->h=height;
    state->raw=raw;
    state->init();
}
VideoWriter::~VideoWriter()=default;
void VideoWriter::push(std::span<const uint8_t> rgb) {
    auto& s=*state;
    require(!s.finished && rgb.size()==rgb_size(s.w,s.h),"unexpected RGB frame");
    if (s.raw) {
        written(bool(s.file.write(reinterpret_cast<const char*>(rgb.data()),rgb.size())));
    } else {
        auto* frame=s.encoder.frame;
        const uint8_t* src[]={rgb.data(),nullptr,nullptr,nullptr};
        const int stride[]={s.w*3,0,0,0};
        require(av_frame_make_writable(frame)>=0 &&
                sws_scale(s.convert,src,stride,0,s.h,frame->data,frame->linesize)==s.h,"invalid video conversion");
        frame->pts=s.count;
        s.send(frame);
    }
    ++s.count;
}
void VideoWriter::finish(int expected_frames) {
    auto& s=*state;
    require(!s.finished && expected_frames>0 && s.count==expected_frames,"frame count mismatch");
    s.finished=true;
    if (s.raw) {
        s.file.close();
        written(bool(s.file) && std::filesystem::file_size(s.path)==rgb_size(s.w,s.h)*s.count);
    } else {
        s.send(nullptr);
        written(av_write_trailer(s.mux)>=0 && !s.mux->pb->error && avio_closep(&s.mux->pb)>=0);
        verify_movie(s.path,s.w,s.h,s.count);
    }
}
}
