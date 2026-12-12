#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace dr::whisper {

// Times are relative to the first supplied PCM sample. The end is exclusive.
struct Segment {
    int64_t start_ms, end_ms;
    std::string text;
};

class Recognizer {
public:
    explicit Recognizer(const std::filesystem::path& file);
    // 16 kHz mono PCM, normalized to about [-1,1]. Use a language code or "auto".
    // The callback can cancel by throwing. All mutable state is per transcription.
    std::vector<Segment> transcribe(std::span<const float> pcm16k,
                                    std::string_view language = "ko",
                                    const std::function<void()>& check = {}) const;
private:
    struct Impl;
    std::shared_ptr<const Impl> model;
};

// Helpers for numerical and timestamp conformance tests.
namespace detail {
std::size_t trimmed_length(std::span<const float> segment);
std::vector<float> log_mel(std::span<const float> pcm, std::span<const float> window,
                           std::span<const float> filters, const std::function<void()>& check = {});
void timestamp_rules(std::span<float> logits, std::span<const int> sampled,
                     int eot, int first_timestamp);
struct Checkpoints {
    std::vector<float> mel, encoder, logits;
};
Checkpoints probe(const std::filesystem::path& file, std::span<const float> pcm,
                  std::span<const int> prefix);
}
}
