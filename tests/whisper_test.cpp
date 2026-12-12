#include "model/whisper/whisper.h"
#include "tensor/ops.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace dr::whisper;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void frontend() {
    std::vector<float> window(400, 1), filters(80*201);
    // Route the first 80 bins directly. A unit impulse at sample 0 appears
    // once at frames 0 and 1. Silence is floored 8 log10 units below peak.
    for (int i = 0; i < 80; ++i) filters[i*201+i] = 1;
    auto y = detail::log_mel({}, window, filters);
    check(y.size() == 3000 * 80 && std::all_of(y.begin(), y.end(), [](float f){ return f == -1.5f; }),
          "silent mel");
    const float impulse[]{1};
    y = detail::log_mel(impulse, window, filters);
    for (int t = 0; t < 3000; ++t)
        for (int k = 0; k < 80; ++k)
            check(y[t*80+k] == (t < 2 ? 1.f : -1.f), "impulse timing");
    // An impulse at sample 37 is repeated by reflection at the left edge.
    std::vector<float> x(38);
    x.back() = 0.5f;
    y = detail::log_mel(x, window, filters);
    for (int k = 0; k < 80; ++k) {
        double a = std::cos(2 * std::numbers::pi * k * 37 / 400);
        double expected = 1 + 0.25 * std::log10(std::max(1e-8, a*a));
        check(std::abs(y[k]-expected) < 1e-5, "reflect padding");
    }
    bool cancelled = false;
    try { detail::log_mel(x, window, filters, []{ throw 42; }); }
    catch (int code) { cancelled = code == 42; }
    check(cancelled, "cancel callback");
}

void timestamps() {
    // 1 s at 16 kHz. Keep leading silence, short pauses, and even an isolated
    // PCM16 unit in the last 500 ms. Sub-LSB codec residue can be trimmed.
    std::vector<float> segment(16000, 0.f);
    segment[7999] = 0.25f;
    check(detail::trimmed_length(segment) == 9920, "retain 120 ms after speech");
    segment.back() = 5e-6f;
    check(detail::trimmed_length(segment) == 9920, "ignore codec residue");
    segment[8000] = -1.f / 32768;
    check(detail::trimmed_length(segment) == 16000, "short tail or quiet speech");
    segment.back() = 0.5f;
    check(detail::trimmed_length(segment) == 16000, "internal quiet gap");
    check(detail::trimmed_length({}) == 0, "empty interval");

    // Text IDs 0..2, EOT 3, controls 4..5, time IDs 6..70.
    auto run = [](std::initializer_list<int> past, float text) {
        std::vector<float> x(71, 0.f);
        x[1] = text;
        detail::timestamp_rules(x, std::span(past.begin(), past.size()), 3, 6);
        return x;
    };
    auto x = run({}, 10);
    check(std::isinf(x[1]) && x[6] == 0 && x[56] == 0 && std::isinf(x[57]), "initial timestamp");
    x = run({8}, 10);
    check(x[1] == 10 && std::isinf(x[6]) && std::isinf(x.back()), "start requires text");
    x = run({8,1}, 10);
    check(x[1] == 10 && std::isinf(x[8]) && x[9] == 0, "nonzero duration");
    x = run({8,1}, 1);
    check(std::isinf(x[1]) && x[9] == 0, "timestamp mass");
    x = run({8,1,70}, 10);
    check(std::isinf(x[1]) && x[3] == 0 && x[70] == 0 && std::isinf(x[69]), "timestamp pair or end");
    x = run({8,1,12,12}, 10);
    check(x[1] == 10 && std::isinf(x[4]) && std::isinf(x[15]), "new start");
}

std::vector<float> read_pcm(const char* raw) {
    std::ifstream input(raw, std::ios::binary | std::ios::ate);
    const auto size = std::streamoff(input.tellg());
    check(size > 0 && size % 4 == 0 && size <= 16000 * 300 * 4, "expected up to five minutes of float32 input");
    std::vector<float> pcm(size / 4);
    input.seekg(0);
    check(bool(input.read(reinterpret_cast<char*>(pcm.data()), size)), "bad PCM");
    return pcm;
}

// Optional real-model smoke test. Input is mono 16 kHz little-endian FP32 PCM.
void model_test(const char* model, const char* raw, const char* language) {
    Recognizer asr(model);
    std::vector<float> silence(16000*32);
    check(asr.transcribe(silence).empty(), "silent transcription");
    bool invalid = false;
    try { asr.transcribe({}, "unknown-language"); }
    catch (const std::invalid_argument&) { invalid = true; }
    check(invalid, "unknown language accepted");
    silence.front() = std::numeric_limits<float>::quiet_NaN();
    invalid = false;
    try { asr.transcribe(silence); }
    catch (const std::invalid_argument&) { invalid = true; }
    check(invalid, "nonfinite input accepted");
    const auto pcm = read_pcm(raw);
    int callbacks = 0;
    try {
        asr.transcribe(pcm, language, [&]{ if (++callbacks == 3) throw 1; });
        throw std::runtime_error("did not cancel");
    } catch (int) {}
    auto segments = asr.transcribe(pcm, language);
    check(!segments.empty(), "no speech");
    int64_t previous = 0;
    for (auto& seg : segments) {
        check(seg.start_ms >= previous && seg.start_ms < seg.end_ms &&
              seg.end_ms <= int64_t(pcm.size() / 16) && !seg.text.empty(), "bad interval");
        std::cout << seg.start_ms << '\t' << seg.end_ms << '\t' << seg.text << '\n';
        previous = seg.end_ms;
    }
}

void dump(const char* path, const char* raw, const char* output, std::string_view device) {
    using dr::tensor::Device;
    check(device == "cpu" || device == "cuda" || device == "scalar", "invalid device");
    dr::tensor::configure(device == "cuda" ? Device::Cuda : device == "cpu" ? Device::Cpu : Device::Scalar);
    // SOT, Korean, transcribe, 0.00 s. See tests/verify_whisper.py.
    constexpr int ids[]{50258, 50264, 50359, 50364};
    auto trace = detail::probe(path, read_pcm(raw), ids);
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(output, std::ios::binary);
    for (auto part : {&trace.mel, &trace.encoder, &trace.logits})
        stream.write(reinterpret_cast<const char*>(part->data()), std::streamsize(part->size() * 4));
    stream.close();
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            frontend();
            timestamps();
        } else if (argc == 6 && std::string_view(argv[1]) == "--dump")
            dump(argv[2], argv[3], argv[4], argv[5]);
        else if (argc == 4) model_test(argv[1], argv[2], argv[3]);
        else throw std::invalid_argument("usage: whisper_test [MODEL INPUT.f32 LANGUAGE]");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
