#include "media/media.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string_view>

namespace {
using namespace dr::media;

void check(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

template<class Error = std::runtime_error, class Fn>
void reject(Fn fn, const char* message) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error(message);
}

std::vector<uint8_t> wav(unsigned frames, unsigned hz) {
    std::vector<uint8_t> bytes;
    auto put = [&](uint32_t value, int size = 4) {
        for (int i = 0; i < size; ++i) bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
    };
    auto text = [&](std::string_view s) { bytes.insert(bytes.end(), s.begin(), s.end()); };
    text("RIFF"); put(36 + frames * 4); text("WAVEfmt "); put(16);
    put(1, 2); put(2, 2); put(hz); put(hz * 4); put(4, 2); put(16, 2);
    text("data"); put(frames * 4);
    for (unsigned i = 0; i < frames; ++i) {
        put(i >= hz / 4 ? 8192 : 0, 2);
        put(i >= hz / 4 ? 4096 : 0, 2);
    }
    return bytes;
}

void test_audio() {
    for (auto hz : {8000u, 16000u, 44100u, 48000u}) {
        auto input = wav(hz, hz);
        auto sound = decode(input);
        check(sound.has_audio && !sound.has_video && sound.audio_index == 0, "WAV track");
        check(sound.reliable_timing && sound.audio_start_ms == 0 && sound.duration_ms == 1000, "WAV duration");
        check(sound.pcm.size() == 16000, "WAV resampler length");
        check(std::abs(sound.pcm[3980]) < 1e-5 && sound.pcm[4020] > 0.1, "WAV resampler delay");
        check(std::abs(sound.pcm.back() - sound.pcm[4020]) < 1e-4, "WAV resampler tail");
        input.pop_back();
        reject([&]{ decode(input); }, "truncated WAV accepted");
    }
    auto silence = decode(wav(4000, 16000));
    check(silence.has_audio && silence.pcm.size() == 4000 &&
          std::all_of(silence.pcm.begin(), silence.pcm.end(), [](auto x){ return x == 0; }), "silence");
    reject<LimitExceeded>([]{ decode(wav(301 * 4000, 4000)); }, "duration limit");
    reject<Unsupported>([]{ decode(std::vector<uint8_t>(64)); }, "invalid header");
    const std::string_view list = "#EXTM3U\n#EXTINF:5,\nfile:///dummy";
    reject<Unsupported>([&]{ decode({reinterpret_cast<const uint8_t*>(list.data()), list.size()}); }, "playlist");
    Options opt;
    int calls = 0;
    opt.cancelled = [&]{ return ++calls > 4; };
    reject([&]{ decode(wav(48000, 48000), opt); }, "decode not cancelled");
    check(calls > 4, "did not poll cancellation");
}

std::vector<uint8_t> load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    check(bool(f), "missing FFmpeg fixture");
    return {std::istreambuf_iterator<char>(f), {}};
}

void test_fixtures() {
    auto bytes = load("media_rotated.mp4");
    Options opt;
    opt.focus_ms = {1300, 1625, 1925};
    auto result = decode(bytes, opt);
    check(result.audio_index == 1 && result.video_index == 0 && result.has_audio &&
          result.has_video && !result.is_image && result.reliable_timing, "MP4 tracks");
    // ffprobe reports 778 ms. AAC priming delays the audible tone to 800 ms.
    check(std::abs(result.audio_start_ms - 778) <= 1 && result.duration_ms == 2800, "MP4 track offset");
    const auto onset = std::find_if(result.pcm.begin(), result.pcm.end(), [](float x){return std::abs(x) > 0.05;});
    check(std::abs(result.audio_start_ms + (onset - result.pcm.begin()) / 16 - 800) <= 2, "AAC onset");
    check(!result.frames.empty() && result.frames.size() <= 8 && result.frames.front().pts_ms == 0 &&
          result.frames.back().pts_ms == 2700, "MP4 sample limits");
    for (int expected : {1300, 1500, 1800}) {
        check(std::any_of(result.frames.begin(), result.frames.end(),
              [=](const Frame& f){ return f.pts_ms == expected; }), "missing focus or scene frame");
    }
    const auto& first = result.frames.front();
    check(first.width == 64 && first.height == 96 && first.rgb.size() == 64 * 96 * 3, "MP4 orientation");
    check(first.rgb[2] > 220 && first.rgb[0] < 40 && first.rgb[first.rgb.size() - 3] > 220, "rotation direction");
    const auto& last = result.frames.back().rgb;
    check(last[0] > 220 && last[1] > 220 && last[2] < 40, "last RGB");

    opt.video = false;
    auto stt = decode(bytes, opt);
    check(stt.has_video && stt.frames.empty() && stt.pcm == result.pcm &&
          stt.audio_start_ms == result.audio_start_ms, "transcription-only path");
    auto no_sound = load("media_silent.mp4");
    auto probe = decode(no_sound, opt);
    check(probe.has_video && !probe.has_audio && probe.frames.empty(), "silent video probe");
    opt.audio = false;
    opt.video = true;
    auto video = decode(no_sound, opt);
    check(!video.has_audio && video.pcm.empty() && video.frames.size() == result.frames.size(), "silent video");
    auto visual = decode(bytes, opt);
    check(visual.has_audio && visual.pcm.empty() && visual.frames.size() == result.frames.size(), "visual-only path");
    bytes.resize(bytes.size() / 2);
    reject([&]{ decode(bytes); }, "truncated MP4");
    for (auto path : {"media_still.png", "media_still.jpg"}) {
        auto file = load(path);
        auto image = decode(file);
        check(image.is_image && image.frames.size() == 1 && !image.has_audio &&
              image.frames.front().pts_ms == 0 && image.frames.front().rgb.size() == 96 * 64 * 3, "still image");
        file.resize(file.size() / 3);
        reject([&]{ decode(file); }, "truncated still image");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--fixtures") test_fixtures();
        else test_audio();
        std::cout << "Media checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
