#pragma once
#include "runtime/session.h"
#include <functional>
#include <string>

namespace dr::service {
struct VisualInput {
    int offset{},rows{},cols{};
    std::span<const float> vectors;
};
struct Generation {
    int max_new=128;
    int context=2048;
    float temperature=0;
    uint32_t seed=42;
    bool need_scores=false;
    std::function<bool(int)> stop;
    // Commit the candidate only if the requested grammar accepts it.
    std::function<bool(int)> accept;
    std::function<void()> check;
    std::function<void(int,bool,const std::vector<float>&)> emit;
    VisualInput visual;
};
struct Completion {
    std::vector<int> ids;
    std::string reason;
    double ttft_ms{},decode_ms{};
};
// The owner resets or replaces the session between requests.
Completion generate_tokens(Session& session,std::span<const int> ids,const Generation& options);
}
