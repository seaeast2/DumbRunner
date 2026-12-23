#pragma once
#include "model/model.h"
#include "backends/cpu/cpu.h"
#include <functional>

namespace dr {
size_t available_host_memory();
struct Settings {
    int ctx=2048, threads=4, gpu_layers=0, chunk=32, tile=4;
    bool half=true, i8=false, strict=false;
    cpu::Mode mode=cpu::Mode::Avx2;
    size_t reserve=512ull<<20;
    uint64_t gpu_budget=UINT64_MAX; // Per-session cap, separate from device headroom.
};
struct Plan {
    int split=0;
    uint64_t cpu_weights=0, gpu_weights=0, cpu_cache=0, gpu_cache=0, workspace=0, available=0;
    bool fits=true, tiled_prefill=false;
    std::string describe(const Model& model) const;
};
struct Stats {
    uint64_t cpu_calls=0, gpu_calls=0, generated_calls=0, fallbacks=0;
    uint64_t h2d=0, d2h=0, resident=0, peak_gpu=0;
    double cpu_ms=0, gpu_ms=0, upload_ms=0, prefill_overlap_ms=0;
};
std::string device_info();
Plan plan(const Model&, Settings);
struct Session {
    // Private to the loaded language model. Host snapshot preserving both
    // attention K/V and recurrent convolution/GDN states.
    struct Snapshot {
        int position=0;
        std::vector<std::byte> data;
    };
    Snapshot snapshot(size_t byte_limit) const;
    bool restore(const Snapshot&);
    Session(const Model&, Settings);
    ~Session();
    void reset();
    int position() const;
    const Plan& placement() const;
    const Stats& stats() const;
    // Consumes IDs at consecutive absolute positions. Returns greedy choice at the last one.
    int forward(std::span<const int> ids, std::vector<float>* logits=nullptr);
    // Replace rows*cols placeholder IDs with projected Qwen3.5 image features.
    // A throwing check interrupts at a chunk boundary and resets the session.
    int prefill(std::span<const int> ids,int offset,int rows,int cols,
                std::span<const float> image,std::vector<float>* logits=nullptr,
                const std::function<void()>& interrupt={});
    std::string bench_ffn(int layer, int repeats);
private:
    struct Impl;
    std::unique_ptr<Impl> self;
};
}
