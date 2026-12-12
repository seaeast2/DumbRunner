#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace dr::media {

inline constexpr size_t max_bytes = 100 * 1024 * 1024;
inline constexpr int sample_rate = 16000;

struct Options {
    bool audio = true;
    bool video = true;
    // Additional target times on the common timeline, in priority order.
    std::vector<int64_t> focus_ms;
    size_t max_frames = 6; // Per ten seconds, plus up to two focused frames.
    std::function<bool()> cancelled;
};

struct Frame {
    int width = 0;
    int height = 0;
    int64_t pts_ms = 0; // Actual presentation time, not requested time.
    std::vector<uint8_t> rgb; // Packed RGB24 in display orientation.
};

struct Media {
    // Track presence is reported even if decoding that track is disabled.
    int audio_index = -1;
    int video_index = -1;
    bool has_audio = false;
    bool has_video = false; // Includes standalone still images.
    bool is_image = false;
    bool reliable_timing = true;
    int64_t duration_ms = 0;
    int64_t video_end_ms = 0; // May precede the end of a longer audio track.
    int64_t audio_start_ms = 0; // Add to time in PCM for the common timeline.
    std::vector<float> pcm;    // Mono 16 kHz. No leading padding for track delay.
    std::vector<Frame> frames;
};

struct Unsupported : std::runtime_error { using runtime_error::runtime_error; };
struct LimitExceeded : std::runtime_error { using runtime_error::runtime_error; };

// Lightweight admission check only. Full validation occurs during decode.
void validate_header(std::span<const uint8_t> bytes);
Media decode(std::span<const uint8_t> bytes, const Options& options = {});

} // namespace dr::media
