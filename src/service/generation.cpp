#include "generation.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>

namespace dr::service {
Completion generate_tokens(Session& session,std::span<const int> ids,const Generation& options) {
    using Clock=std::chrono::steady_clock;
    if(options.max_new<1 || ids.empty() || options.context<=0 || ids.size()>size_t(options.context) ||
       !(options.temperature>=0 && options.temperature<=2))
        throw std::invalid_argument("invalid generation parameters");
    const auto start=Clock::now();
    Completion out;
    out.reason="limit";
    std::mt19937 rng(options.seed);
    std::vector<float> scores;
    auto logits=(options.need_scores || options.temperature>0 || options.accept) ? &scores : nullptr;
    if(options.check) options.check();
    auto& image=options.visual;
    int next;
    if(image.rows) next=session.prefill(ids,image.offset,image.rows,image.cols,image.vectors,logits,options.check);
    else {
        // Interrupt even a long radio prompt. The CLI keeps its original single prefill.
        while(options.check && ids.size()>128) {
            session.forward(ids.first(128));
            ids=ids.subspan(128);
            options.check();
        }
        next=session.forward(ids,logits);
    }
    auto first=start,last=start;
    for(;;) {
        if(options.check) options.check();
        if(options.temperature>0) {
            double peak=scores[next];
            std::vector<double> probs(scores.size());
            for(size_t j=0;j<scores.size();++j) probs[j]=std::exp((scores[j]-peak)/options.temperature);
            next=std::discrete_distribution<int>(probs.begin(),probs.end())(rng);
        }
        if(options.accept && !options.accept(next)) {
            // Only on a syntax violation, visit remaining candidates in
            // weighted random order (Gumbel-max) or logit order for greedy.
            std::vector<std::pair<double,int>> ranked;
            ranked.reserve(scores.size());
            std::extreme_value_distribution<double> noise;
            for(size_t i=0;i<scores.size();++i)
                if(int(i)!=next && std::isfinite(scores[i]))
                    ranked.emplace_back(scores[i]+(options.temperature>0 ? options.temperature*noise(rng):0.),int(i));
            std::make_heap(ranked.begin(),ranked.end());
            for(;;) {
                if(ranked.empty()) throw std::runtime_error("no token matches requested output grammar");
                if(options.check && ranked.size()%256==0) options.check();
                next=ranked.front().second;
                if(options.accept(next)) break;
                std::pop_heap(ranked.begin(),ranked.end());
                ranked.pop_back();
            }
        }
        last=Clock::now();
        if(out.ids.empty()) first=last;
        out.ids.push_back(next);
        bool stop=options.stop && options.stop(next);
        if(options.emit) options.emit(next,stop,scores);
        if(stop) { out.reason="eos"; break; }
        if(int(out.ids.size())>=options.max_new) break;
        if(session.position()>=options.context) { out.reason="context"; break; }
        next=session.forward(std::span<const int>(&next,1),logits);
    }
    out.ttft_ms=std::chrono::duration<double,std::milli>(first-start).count();
    out.decode_ms=std::chrono::duration<double,std::milli>(last-first).count();
    return out;
}
}
