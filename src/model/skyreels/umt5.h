#pragma once
#include "pipeline.h"
#include <mutex>
#include <utility>

namespace dr::gen::sky {
struct TextOptions {
    bool joined=false;
    bool cache_blank=false;
    // Supplied only by the trusted model registration / integrity check.
    string verified_identity;
    string device;
};

namespace umt5_detail {
inline thread_local TextOptions options;
struct BlankKey {
    Path root;
    string identity,device;
    bool joined,packed;
    bool operator==(const BlankKey&) const=default;
};
// Only one EOS vector (4096 floats) may outlive a request. No tokenizer,
// model mapping, prompt bytes, token IDs or device pointers are retained.
struct BlankCache {
    std::mutex lock;
    uint64_t epoch=0;
    BlankKey key{};
    Vec row;

    Vec lookup(const BlankKey& wanted,uint64_t& ticket) {
        std::lock_guard guard(lock);
        ticket=epoch;
        return wanted==key?row:Vec{};
    }
    bool commit(BlankKey next,uint64_t ticket,Data result) {
        std::lock_guard guard(lock);
        if(ticket!=epoch) return false; // registration was invalidated during inference
        Vec saved(result.begin(),result.end());
        row.swap(saved);
        key=std::move(next);
        return true;
    }
};
inline BlankCache blank;
Vec attention(Data q,Data k,Data v,Data bias,int heads,int width,int prompt_rows,Progress&);
}

inline void clear_blank_cache() {
    auto& cache=umt5_detail::blank;
    std::lock_guard guard(cache.lock);
    ++cache.epoch;
    cache.key={};
    Vec{}.swap(cache.row);
}

struct TextOptionsScope {
    explicit TextOptionsScope(TextOptions options)
        :saved(std::exchange(umt5_detail::options,std::move(options))) {}
    TextOptionsScope(const TextOptionsScope&)=delete;
    TextOptionsScope& operator=(const TextOptionsScope&)=delete;
    ~TextOptionsScope() { umt5_detail::options=std::move(saved); }
private:
    TextOptions saved;
};
}
