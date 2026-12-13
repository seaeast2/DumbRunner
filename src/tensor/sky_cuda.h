#pragma once
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <json.hpp>

namespace dr::tensor {
// Views into the validated, immutable, mapped FP32 checkpoint. The mapping
// must outlive the runner. Geometry is the Wan latent geometry before patching.
struct SkyBlock {
    using Data = std::span<const float>;
    struct Linear { Data weight,bias; };
    Linear q,k,v,out;
    Data norm_q,norm_k;
    Data norm2_weight,norm2_bias;
    Linear cq,ck,cv,ik,iv,co;
    Data norm_cq,norm_ck,norm_ik;
    Linear ff1,ff2;
};

// One runner per diffusion request. Never reuse K/V with another image or prompt.
class SkyRunner {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    SkyRunner(int latent_width,int latent_height,int latent_frames,
              const std::string& path,int kv_blocks,std::function<void()> check,int ffn_bits=32);
    ~SkyRunner();
    bool enabled() const;
    bool resident() const;
    // Unreserved budget for projections still run through the host interface.
    size_t host_cache_limit() const;
    // 0 host path, 1 self + residual, 2 cross + residual, 3 entire block.
    // For the final block choose either 'last' for a host activation, or
    // finish() for just the 64-channel projected flow.
    int run(int layer,bool blank,const SkyBlock& block,std::span<float> x,
            SkyBlock::Data modulation,SkyBlock::Data text,SkyBlock::Data vision,
            bool first,bool last);
    void finish(SkyBlock::Data modulation,SkyBlock::Linear projection,std::span<float> flow);
    nlohmann::json stats() const;
    // The offline replay calls this after timing, while the packed weights
    // and their original FP32 mappings are both still available.
    nlohmann::json packed_ffn_manifest(
        const std::function<std::string(const void*,size_t)>& digest) const;
};
} // namespace dr::tensor
