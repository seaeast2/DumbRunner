#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>

namespace dr::media {
struct WriteError : std::runtime_error { using runtime_error::runtime_error; };

// Returns the fraction of samples outside [-1,1]. No resampling, padding or fades.
double write_wav(const std::filesystem::path& path, std::span<const float> samples, int rate);
void write_png(const std::filesystem::path& path, std::span<const uint8_t> rgb, int width, int height);

class VideoWriter {
    struct Impl;
    std::unique_ptr<Impl> state;
public:
    VideoWriter(const std::filesystem::path& path, int width, int height, bool raw);
    ~VideoWriter();
    void push(std::span<const uint8_t> rgb);
    // Flush and check the muxed stream including every timestamp.
    void finish(int expected_frames);
};
}
