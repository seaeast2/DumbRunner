#include "media/media.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>

namespace dr::media {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int64_t max_us = 300LL * AV_TIME_BASE;
constexpr int64_t window_us = 10LL * AV_TIME_BASE;
constexpr int64_t max_samples = 300LL * sample_rate;
constexpr int max_pixels = 1920 * 1080;
constexpr int64_t rgb_budget = 160LL * 1024 * 1024;
constexpr AVRational micros{1, AV_TIME_BASE};
constexpr int strict = AV_EF_CRCCHECK | AV_EF_BUFFER | AV_EF_EXPLODE;

void check(int status, const char* operation) {
    if (status < 0) {
        char detail[AV_ERROR_MAX_STRING_SIZE]{};
        av_strerror(status, detail, sizeof detail);
        if (status == AVERROR(ENOMEM)) throw std::bad_alloc();
        throw Unsupported(std::string(operation) + ": " + detail);
    }
}

template<class T> T* allocated(T* p) {
    if (!p) throw std::bad_alloc();
    return p;
}

template<auto Free> struct Release {
    template<class T> void operator()(T* p) const { Free(&p); }
};
using Picture = std::unique_ptr<AVFrame, Release<av_frame_free>>;
using Codec = std::unique_ptr<AVCodecContext, Release<avcodec_free_context>>;

// Select the demuxer before opening the buffer. Never probe arbitrary input
// as a playlist, URL, image sequence, or a container with external resources.
const char* format_name(std::span<const uint8_t> bytes) {
    if (bytes.size() < 12) throw Unsupported("incomplete media header");
    const std::string_view s(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (s.starts_with("RIFF") && s.substr(8, 4) == "WAVE") {
        uint32_t size;
        std::memcpy(&size, bytes.data() + 4, sizeof size);
        if (size > bytes.size() - 8) throw Unsupported("truncated WAV");
        return "wav";
    }
    if (s.starts_with("\x89PNG\r\n\x1a\n")) return "png_pipe";
    if (s.starts_with("\xff\xd8\xff")) return "jpeg_pipe";
    if (s.substr(4, 4) == "ftyp") return "mov";
    throw Unsupported("expected PCM WAV, H.264/AAC MP4, PNG or JPEG");
}

// This object and its input span outlive AVFormatContext, including its
// callbacks. No callback unwinds through libavformat.
struct Input {
    std::span<const uint8_t> data;
    const Options& options;
    Clock::time_point deadline = Clock::now() + std::chrono::seconds(120);
    int64_t pos = 0;
    AVIOContext* io = nullptr;
    AVFormatContext* format = nullptr;

    ~Input() {
        avformat_close_input(&format);
        if (io) av_freep(&io->buffer); // libavformat may replace this buffer.
        avio_context_free(&io);
    }

    void poll() const {
        if (options.cancelled && options.cancelled()) throw std::runtime_error("cancelled");
        if (Clock::now() >= deadline) throw LimitExceeded("media decoding timed out");
    }

    static int read(void* ptr, uint8_t* dest, int count) {
        auto& in = *static_cast<Input*>(ptr);
        if (count <= 0) return AVERROR(EINVAL);
        const int n = std::min(count, static_cast<int>(in.data.size() - in.pos));
        if (!n) return AVERROR_EOF;
        std::memcpy(dest, in.data.data() + in.pos, n);
        in.pos += n;
        return n;
    }

    static int64_t seek(void* ptr, int64_t offset, int mode) {
        auto& in = *static_cast<Input*>(ptr);
        const int64_t end = static_cast<int64_t>(in.data.size());
        int64_t base = 0;
        switch (mode & ~AVSEEK_FORCE) {
        case AVSEEK_SIZE: return end;
        case SEEK_CUR: base = in.pos; break;
        case SEEK_END: base = end; break;
        case SEEK_SET: break;
        default: return AVERROR(EINVAL);
        }
        if (offset < -base || offset > end - base) return AVERROR(EINVAL);
        return in.pos = base + offset;
    }

    void open(const char* name) {
        const auto* demux = av_find_input_format(name);
        if (!demux) throw Unsupported("missing FFmpeg demuxer");
        constexpr int buffer_size = 32768;
        auto* buffer = static_cast<uint8_t*>(allocated(av_malloc(buffer_size)));
        io = avio_alloc_context(buffer, buffer_size, 0, this, read, nullptr, seek);
        if (!io) {
            av_free(buffer);
            throw std::bad_alloc();
        }
        format = allocated(avformat_alloc_context());
        format->pb = io;
        format->flags |= AVFMT_FLAG_CUSTOM_IO;
        format->protocol_whitelist = allocated(av_strdup("none"));
        format->io_open = [](AVFormatContext*, AVIOContext**, const char*, int, AVDictionary**) {
            return AVERROR(EACCES);
        };
        format->interrupt_callback = {[](void* p) -> int {
            try { static_cast<Input*>(p)->poll(); return 0; }
            catch (...) { return 1; }
        }, this};
        format->max_streams = 16;
        format->error_recognition = strict;
        // All allowed containers have self-describing headers. Avoid
        // opening unselected decoders in avformat_find_stream_info().
        const int status = avformat_open_input(&format, "", demux, nullptr);
        poll();
        check(status, "invalid media header");
    }
};

int64_t time_us(const AVStream& stream, int64_t pts) {
    if (stream.time_base.num <= 0 || stream.time_base.den <= 0)
        throw Unsupported("invalid time base");
    const auto us = av_rescale_q(pts, stream.time_base, micros);
    // Also rejects the INT64_MIN overflow sentinel before any subtraction.
    if (us < -(1LL << 60) || us > (1LL << 60)) throw Unsupported("bad media timestamp");
    return us;
}

void duration(Media& out, int64_t end_us) {
    if (end_us > max_us) throw LimitExceeded("media exceeds five minutes");
    out.duration_ms = std::max(out.duration_ms, (end_us + 500) / 1000);
}

AVStream* select_track(const AVFormatContext& format, AVMediaType type) {
    AVStream* best = nullptr;
    for (unsigned i = 0; i < format.nb_streams; ++i) {
        auto* s = format.streams[i];
        if (s->codecpar->codec_type != type || (s->disposition & AV_DISPOSITION_ATTACHED_PIC)) continue;
        if (!best) best = s;
        if (s->disposition & AV_DISPOSITION_DEFAULT) return s;
    }
    return best;
}

void dimensions(int w, int h) {
    if (w < 1 || h < 1 || w > 8192 || h > 8192 || int64_t(w) * h > max_pixels)
        throw LimitExceeded("frame exceeds image dimensions or 1920x1080 pixel limit");
}

Codec decoder(const AVStream& track, std::string_view format) {
    const auto& p = *track.codecpar;
    const auto id = p.codec_id;
    const bool pcm = id == AV_CODEC_ID_PCM_S16LE || id == AV_CODEC_ID_PCM_S24LE ||
                     id == AV_CODEC_ID_PCM_S32LE || id == AV_CODEC_ID_PCM_U8 ||
                     id == AV_CODEC_ID_PCM_F32LE || id == AV_CODEC_ID_PCM_F64LE;
    if (!((format == "wav" && pcm) ||
          (format == "mov" && (id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_AAC)) ||
          (format == "png_pipe" && id == AV_CODEC_ID_PNG) ||
          (format == "jpeg_pipe" && id == AV_CODEC_ID_MJPEG)))
        throw Unsupported("unsupported media codec");
    if (p.codec_type == AVMEDIA_TYPE_VIDEO && (p.width || p.height)) dimensions(p.width, p.height);
    if (p.codec_type == AVMEDIA_TYPE_AUDIO && (p.ch_layout.nb_channels > 8 || p.sample_rate > 192000))
        throw LimitExceeded("unsupported audio channel count or sample rate");
    const auto* codec = avcodec_find_decoder(id);
    if (!codec || codec->type != p.codec_type) throw Unsupported("missing or invalid media decoder");
    Codec ctx(allocated(avcodec_alloc_context3(codec)));
    check(avcodec_parameters_to_context(ctx.get(), &p), "invalid codec parameters");
    ctx->pkt_timebase = track.time_base;
    ctx->thread_count = 1;
    ctx->max_pixels = 1920 * 1088; // H.264 macroblock padding. Recheck visible pixels.
    ctx->max_samples = 262144;
    ctx->err_recognition = strict;
    check(avcodec_open2(ctx.get(), codec, nullptr), "cannot open decoder");
    return ctx;
}

struct Audio {
    Media& out;
    std::unique_ptr<SwrContext, Release<swr_free>> swr;
    int rate = 0, channels = 0, format = 0;
    int64_t first_us = 0;
    int64_t total = 0;

    int convert(const uint8_t* const* input, int count) {
        const auto capacity = swr_get_out_samples(swr.get(), count);
        check(capacity, "invalid sample count");
        if (capacity > 2 * sample_rate * 32) throw LimitExceeded("oversized audio packet");
        auto& pcm = out.pcm;
        const auto prev = pcm.size();
        pcm.resize(prev + capacity);
        auto* dst = reinterpret_cast<uint8_t*>(pcm.data() + prev);
        const int n = swr_convert(swr.get(), &dst, capacity, input, count);
        check(n, "audio resampling");
        pcm.resize(prev + n);
        if (pcm.size() > max_samples) throw LimitExceeded("too many decoded audio samples");
        return n;
    }

    void flush() {
        if (swr) while (convert(nullptr, 0) > 0) {}
    }

    void add(const AVFrame& f, int64_t us) {
        if (!swr) {
            rate = f.sample_rate;
            channels = f.ch_layout.nb_channels;
            format = f.format;
            if (channels < 1 || channels > 8 || rate < 4000 || rate > 192000)
                throw Unsupported("audio must have 1-8 channels and 4-192 kHz sample rate");
            const AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
            SwrContext* ctx = nullptr;
            check(swr_alloc_set_opts2(&ctx, &mono, AV_SAMPLE_FMT_FLT, sample_rate, &f.ch_layout,
                                      static_cast<AVSampleFormat>(format), rate, 0, nullptr), "audio layout");
            swr.reset(ctx);
            check(swr_init(ctx), "audio resampler init");
            first_us = us;
            out.audio_start_ms = (us + 500) / 1000;
        }
        if (rate != f.sample_rate || channels != f.ch_layout.nb_channels || format != f.format)
            throw Unsupported("audio format changed during decoding");
        total += f.nb_samples;
        if (total > 300LL * rate + 1024) throw LimitExceeded("too many input audio samples");
        // Compare the incoming PTS to emitted samples PLUS the samples
        // still in the filter. Ordinary resampling must not insert gaps.
        const auto target = av_rescale(us - first_us, sample_rate, AV_TIME_BASE);
        const auto next = static_cast<int64_t>(out.pcm.size()) + swr_get_delay(swr.get(), sample_rate);
        if (std::abs(target - next) > sample_rate / 1000) {
            if (target < next) throw Unsupported("overlapping audio timestamps");
            flush();
            out.pcm.resize(static_cast<size_t>(target), 0.0f);
            check(swr_init(swr.get()), "audio discontinuity");
        }
        convert(f.extended_data, f.nb_samples);
    }

    void finish() {
        flush();
        if (out.pcm.empty()) throw Unsupported("empty audio track");
        for (float x : out.pcm)
            if (!std::isfinite(x)) throw Unsupported("invalid audio samples");
        duration(out, first_us + av_rescale(out.pcm.size(), AV_TIME_BASE, sample_rate));
    }
};

int rotation(const AVStream& stream) {
    const auto& p = *stream.codecpar;
    const auto* sd = av_packet_side_data_get(p.coded_side_data, p.nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
    if (!sd) return 0;
    int32_t m[9];
    if (sd->size < sizeof m) throw Unsupported("truncated display matrix");
    std::memcpy(m, sd->data, sizeof m);
    const auto degrees = av_display_rotation_get(m);
    if (!std::isfinite(degrees) || std::abs(degrees - std::round(degrees / 90) * 90) > 0.1 ||
        double(m[0]) * m[4] - double(m[1]) * m[3] <= 0)
        throw Unsupported("expected non-mirrored right-angle display rotation");
    return (static_cast<int>(std::round(degrees)) + 360) % 360;
}

Frame render(const AVFrame& src, int64_t us, int angle, int64_t budget) {
    const double scale = std::min(1.0, std::sqrt(double(budget) / (3.0 * src.width * src.height)));
    const int w = std::max(1, int(src.width * scale));
    const int h = std::max(1, int(src.height * scale));
    Picture dst(allocated(av_frame_alloc()));
    dst->format = AV_PIX_FMT_RGB24;
    dst->width = w;
    dst->height = h;
    dst->color_range = AVCOL_RANGE_JPEG;
    dst->colorspace = AVCOL_SPC_RGB;
    std::unique_ptr<SwsContext, Release<sws_free_context>> sws(allocated(sws_alloc_context()));
    // Frame API consumes the source's range and colorspace metadata.
    check(sws_scale_frame(sws.get(), dst.get(), &src), "RGB conversion");
    Frame frame;
    frame.width = angle % 180 ? h : w;
    frame.height = angle % 180 ? w : h;
    frame.pts_ms = (us + 500) / 1000;
    frame.rgb.resize(size_t(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = dst->data[0] + y * dst->linesize[0];
        if (!angle) {
            std::memcpy(frame.rgb.data() + y * w * 3, row, w * 3);
            continue;
        }
        for (int x = 0; x < w; ++x) {
            // FFmpeg reports the counterclockwise display rotation.
            const int pixel = angle == 90 ? (w - 1 - x) * h + y :
                              angle == 180 ? (h - 1 - y) * w + w - 1 - x : x * h + h - 1 - y;
            std::memcpy(frame.rgb.data() + pixel * 3, row + x * 3, 3);
        }
    }
    return frame;
}

struct Candidate {
    int64_t target = 0;
    int64_t us = -1;
    Picture image;

    void save(const AVFrame& f, int64_t time) {
        us = time;
        image.reset(allocated(av_frame_clone(&f)));
    }
};

// Retain references only to this window's candidates. RGB conversion and
// display rotation are done once, when a selected frame leaves the window.
struct Sampler {
    Media& out;
    const Options& opt;
    int angle;
    int64_t end_us;
    int64_t window = -1, last = -1;
    int64_t bytes = 0;
    int count = 0;
    std::vector<Candidate> picks;
    Candidate cut;
    std::array<int, 16 * 16> thumbnail{};
    int best_change = 0;

    void begin(int64_t start) {
        window = start;
        const auto end = end_us > start ? std::min(end_us, start + window_us) : start + window_us;
        const auto n = opt.max_frames;
        picks.resize(n);
        for (size_t i = 0; i < n; ++i)
            picks[i].target = n == 1 ? start : start + (end - start) * int64_t(i) / int64_t(n - 1);
        for (auto t : opt.focus_ms) {
            if (t < start / 1000 || t >= (start + window_us) / 1000) continue;
            if (picks.size() >= n + 2) break;
            picks.emplace_back().target = t * 1000;
        }
        best_change = 24 * static_cast<int>(thumbnail.size());
    }

    void add(const AVFrame& f, int64_t us) {
        dimensions(f.width, f.height);
        if (++count > 18000) throw LimitExceeded("too many decoded video frames");
        if (out.is_image && count > 1) throw Unsupported("expected one still image");
        if (us < last) throw Unsupported("non-monotonic video timestamps");
        if (us == last) out.reliable_timing = false;
        const auto start = us / window_us * window_us;
        if (window != start) {
            finish();
            begin(start);
        }
        // The frame at or before the target is displayed until the next
        // frame's PTS, including in variable-rate material.
        for (auto& p : picks)
            if (!p.image || us <= p.target) p.save(f, us);
        // H.264's first plane is luma. Track the strongest scene cut on
        // a 16x16 grid without materializing every frame as an RGB image.
        if (!out.is_image && opt.max_frames > 2) {
            int change = 0;
            for (int y = 0; y < 16; ++y) {
                const auto* row = f.data[0] + (y * f.height / 16) * f.linesize[0];
                for (int x = 0; x < 16; ++x) {
                    auto& prev = thumbnail[y * 16 + x];
                    const int value = row[x * f.width / 16];
                    change += std::abs(prev - value);
                    prev = value;
                }
            }
            if (last >= window && change > best_change) {
                best_change = change;
                cut.save(f, us);
            }
        }
        last = us;
    }

    void finish() {
        if (picks.empty()) return;
        if (cut.image && std::none_of(picks.begin(), picks.end(), [&](auto& p) { return p.us == cut.us; })) {
            // Preserve first, last, and both focus slots.
            auto replace = std::min_element(picks.begin() + 1, picks.begin() + opt.max_frames - 1,
                [&](auto& a, auto& b) { return std::abs(a.us - cut.us) < std::abs(b.us - cut.us); });
            *replace = std::move(cut);
        }
        cut = {};
        std::sort(picks.begin(), picks.end(), [](auto& a, auto& b) { return a.us < b.us; });
        const auto windows = ((end_us > 0 ? end_us : max_us) + window_us - 1) / window_us;
        const auto budget = out.is_image ? rgb_budget : rgb_budget / windows / (opt.max_frames + 2);
        for (auto& p : picks) {
            if (!out.frames.empty() && out.frames.back().pts_ms == (p.us + 500) / 1000) continue;
            auto frame = render(*p.image, p.us, angle, budget);
            bytes += frame.rgb.size();
            if (bytes > rgb_budget) throw LimitExceeded("selected frames exceed RGB memory budget");
            out.frames.push_back(std::move(frame));
        }
        picks.clear();
    }
};

} // namespace

void validate_header(std::span<const uint8_t> bytes) {
    if (bytes.size() > max_bytes) throw LimitExceeded("media exceeds 100 MiB");
    format_name(bytes);
}

Media decode(std::span<const uint8_t> bytes, const Options& options) {
    if (bytes.size() > max_bytes) throw LimitExceeded("media exceeds 100 MiB");
    if (options.video && (options.max_frames < 1 || options.max_frames > 8))
        throw std::invalid_argument("expected 1-8 sampled frames per window");
    // FFmpeg diagnostics can include uploaded metadata. Surface checked
    // errors to the caller without writing untrusted bytes to stderr.
    static const bool quiet = [] { av_log_set_level(AV_LOG_QUIET); return true; }();
    (void)quiet;
    Input in{bytes, options};
    in.poll();
    const auto* name = format_name(bytes);
    in.open(name);
    const auto* a = select_track(*in.format, AVMEDIA_TYPE_AUDIO);
    const auto* v = select_track(*in.format, AVMEDIA_TYPE_VIDEO);
    if (!a && !v) throw Unsupported("no playable audio or video stream");
    Media out;
    out.has_audio = a != nullptr;
    out.has_video = v != nullptr;
    out.is_image = std::string_view(name).ends_with("_pipe");
    if (a) out.audio_index = a->index;
    if (v) out.video_index = v->index;

    int64_t origin = INT64_MAX, video_end = 0;
    for (auto* s : {a, v})
        if (s && s->start_time != AV_NOPTS_VALUE) origin = std::min(origin, time_us(*s, s->start_time));
    if (origin == INT64_MAX) origin = 0;
    for (auto* s : {a, v}) {
        if (!s || s->duration <= 0 || out.is_image) continue;
        const auto delay = s->start_time == AV_NOPTS_VALUE ? 0 : time_us(*s, s->start_time) - origin;
        const auto end = delay + time_us(*s, s->duration);
        duration(out, end);
        if (s == v) {
            video_end = end;
            out.video_end_ms = (end + 500) / 1000;
        }
    }
    auto audio_ctx = a && options.audio ? decoder(*a, name) : Codec{};
    auto video_ctx = v && options.video ? decoder(*v, name) : Codec{};
    if (!audio_ctx && !video_ctx) return out;
    Audio audio{out};
    Sampler sampler{out, options, video_ctx ? rotation(*v) : 0, video_end};
    Picture frame(allocated(av_frame_alloc()));
    std::unique_ptr<AVPacket, Release<av_packet_free>> packet(allocated(av_packet_alloc()));
    auto feed = [&](AVCodecContext* ctx, const AVStream& s, const AVPacket* pkt) {
        check(avcodec_send_packet(ctx, pkt), "invalid media packet");
        for (;;) {
            in.poll();
            const int status = avcodec_receive_frame(ctx, frame.get());
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) break;
            check(status, "media decoding");
            if ((frame->flags & AV_FRAME_FLAG_CORRUPT) || frame->decode_error_flags)
                throw Unsupported("corrupt media frame");
            const auto pts = frame->best_effort_timestamp;
            int64_t us = 0;
            if (!out.is_image && pts != AV_NOPTS_VALUE) {
                us = time_us(s, pts) - origin;
                if (us < 0 || us >= max_us) throw LimitExceeded("frame time outside playback limits");
            } else if (!out.is_image) {
                out.reliable_timing = false;
                us = &s == a ? audio.first_us + av_rescale(audio.total, AV_TIME_BASE, std::max(1, audio.rate))
                             : std::max<int64_t>(0, sampler.last + 1000);
            }
            if (&s == a) audio.add(*frame, us);
            else {
                if (!out.is_image) {
                    const auto end = us + (frame->duration > 0 ? time_us(s, frame->duration) : 0);
                    duration(out, end);
                    out.video_end_ms = std::max(out.video_end_ms, (end + 500) / 1000);
                }
                sampler.add(*frame, us);
            }
            av_frame_unref(frame.get());
        }
    };
    for (int packets = 0; ; ++packets) {
        in.poll();
        if (packets > 150000) throw LimitExceeded("too many media packets");
        const int status = av_read_frame(in.format, packet.get());
        if (status == AVERROR_EOF) break;
        check(status, "invalid media packet");
        if (packet->flags & AV_PKT_FLAG_CORRUPT) throw Unsupported("corrupt media packet");
        if (audio_ctx && packet->stream_index == a->index) feed(audio_ctx.get(), *a, packet.get());
        if (video_ctx && packet->stream_index == v->index) feed(video_ctx.get(), *v, packet.get());
        av_packet_unref(packet.get());
    }
    check(in.io->error, "media input");
    if (audio_ctx) {
        feed(audio_ctx.get(), *a, nullptr);
        audio.finish();
    }
    if (video_ctx) {
        feed(video_ctx.get(), *v, nullptr);
        sampler.finish();
        if (out.frames.empty()) throw Unsupported("empty video track");
    }
    in.poll();
    return out;
}

} // namespace dr::media
