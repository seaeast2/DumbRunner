#include "network.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <numbers>
#include <random>

namespace dr::gen::sd {
namespace {
void check_configs(const Path& root) {
    auto read = [&](const char* name) { return Json::parse(std::ifstream(root / name)); };
    const auto index = read("model_index.json");
    const auto clip = read("text_encoder/config.json");
    const auto unet = read("unet/config.json");
    const auto vae = read("vae/config.json");
    const auto scheduler = read("scheduler/scheduler_config.json");
    if (index.at("_class_name") != "StableDiffusionPipeline" ||
        index.at("text_encoder").at(1) != "CLIPTextModel" || index.at("tokenizer").at(1) != "CLIPTokenizer" ||
        index.at("unet").at(1) != "UNet2DConditionModel" || index.at("vae").at(1) != "AutoencoderKL" ||
        clip.at("hidden_size") != 768 || clip.at("intermediate_size") != 3072 ||
        clip.at("num_hidden_layers") != 12 || clip.at("num_attention_heads") != 12 ||
        clip.at("max_position_embeddings") != 77 || clip.at("hidden_act") != "quick_gelu" ||
        unet.at("block_out_channels") != Json::array({320,640,1280,1280}) ||
        unet.at("cross_attention_dim") != 768 || unet.at("attention_head_dim") != 8 ||
        unet.at("norm_num_groups") != 32 || unet.at("layers_per_block") != 2 ||
        vae.at("block_out_channels") != Json::array({128,256,512,512}) ||
        vae.at("latent_channels") != 4 || vae.at("out_channels") != 3 ||
        scheduler.at("beta_schedule") != "scaled_linear" || scheduler.at("num_train_timesteps") != 1000 ||
        scheduler.at("beta_start") != 0.00085 || scheduler.at("beta_end") != 0.012)
        throw std::runtime_error("expected Stable Diffusion v1.5 Diffusers configuration");
}

void fill_noise(Map& x, uint32_t seed) {
    // Torch's CPU FP32 draw order uses 16-element groups in CHW order.
    // The comparison harness also accepts a saved tensor to avoid libm differences.
    std::mt19937 rng(seed);
    auto uniform = [&]() { return float(rng() & 0xffffff) / 16777216.f; };
    for (int p = 0; p < x.data.size(); p += 16) {
        float radii[8];
        for (float& r : radii) r = std::sqrt(-2.f * std::log(1.f - uniform()));
        for (int i = 0; i < 8; ++i) {
            const float theta = 2.f * std::numbers::pi_v<float> * uniform();
            x.pixel((p + i) % x.rows())[p / x.rows()] = radii[i] * std::cos(theta);
            x.pixel((p + i + 8) % x.rows())[p / x.rows()] = radii[i] * std::sin(theta);
        }
    }
}
} // namespace

std::vector<uint8_t> generate(const Path& root, const Json& fields, int width, int height,
                              Progress& progress, Json& metadata, const Comparison& comparison) {
    if (width < 64 || width > 1024 || height < 64 || height > 1024 || width % 64 || height % 64)
        throw std::invalid_argument("SD1.5 requires multiples of 64");
    progress.check();
    check_configs(root);
    const int steps = comparison.steps;
    const auto schedule = normal_schedule(steps);
    constexpr float guidance = 6.f;
    auto trace = [&](const std::string& name, const Map& x) {
        if (comparison.trace) comparison.trace(name, x);
    };

    progress.stage = "conditioning";
    progress.completed = 0;
    progress.total = 2;
    auto start = service::Clock::now();
    Map negative(1, 77, 768), positive(1, 77, 768);
    {
        const Tokenizer tokenizer(root / "tokenizer");
        const auto neg = tokenizer.encode(fields.value("negative_prompt", ""));
        const auto pos = tokenizer.encode(fields.at("prompt").get<std::string>());
        metadata["truncated_tokens"] = {{"prompt", pos.truncated}, {"negative_prompt", neg.truncated}};
        const Network clip(root / "text_encoder/model.safetensors", progress);
        negative = clip.clip(neg);
        trace("negative", negative);
        progress.completed = 1;
        positive = clip.clip(pos);
        trace("positive", positive);
        metadata["clip_ops"] = clip.timings.report();
        progress.completed = 2;
    }
    metadata["conditioning_ms"] = service::elapsed(start);
    metadata["sampler"] = "euler";
    metadata["scheduler"] = "normal";
    metadata["steps"] = steps;
    metadata["cfg"] = guidance;
    progress.stage = "diffusion";
    progress.completed = 0;
    progress.total = steps;
    Map x(height / 8, width / 8, 4);
    if (!comparison.initial_noise.empty()) {
        if (comparison.initial_noise.size() != x.data.size()) throw std::invalid_argument("initial noise shape");
        std::copy(comparison.initial_noise.begin(), comparison.initial_noise.end(), x.data.begin());
    } else fill_noise(x, fields.value("seed", 0u));
    trace("noise", x);
    const float initial = std::sqrt(1.f + schedule.front().sigma * schedule.front().sigma);
    for (float& v : x.data) v *= initial;
    start = service::Clock::now();
    {
        const Network unet(root / "unet/diffusion_pytorch_model.safetensors", progress);
        for (int i = 0; i < steps; ++i) {
            progress.check();
            const auto [sigma, timestep] = schedule[i];
            const float denom = std::sqrt(sigma * sigma + 1.f);
            Map input = x;
            for (float& v : input.data) v /= denom;
            auto n = unet.unet(input, timestep, negative);
            if (!i) trace("eps_negative", n);
            auto p = unet.unet(input, timestep, positive);
            if (!i) trace("eps_positive", p);
            euler(x.data, n.data, p.data, guidance, schedule[i+1].sigma - sigma);
            trace("latent_" + std::to_string(i + 1), x);
            progress.completed = i + 1;
        }
        metadata["unet_ops"] = unet.timings.report();
    }
    metadata["diffusion_ms"] = service::elapsed(start);
    progress.stage = "decode";
    progress.completed = 0;
    progress.total = 1;
    progress.check();
    start = service::Clock::now();
    Network vae(root / "vae/diffusion_pytorch_model.safetensors", progress);
    auto rgb = comparison.vae_tile ?
        tiled_decode(x, comparison.vae_tile, comparison.vae_tile / 4, progress,
                     [&](Map region) { return vae.decode(std::move(region)); }) :
        vae.decode(std::move(x));
    trace("decoded", rgb);
    metadata["vae_ops"] = vae.timings.report();
    metadata["vae_ms"] = service::elapsed(start);
    std::vector<uint8_t> out(rgb.data.size());
    for (size_t i = 0; i < out.size(); ++i) {
        const float v = rgb.data[i];
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite SD1.5 output");
        out[i] = uint8_t(std::clamp((v + 1.f) * 127.5f, 0.f, 255.f));
    }
    progress.completed = 1;
    return out;
}
} // namespace dr::gen::sd

namespace dr::gen {
std::vector<uint8_t> image(const std::filesystem::path& root, const service::Json& fields,
                           int width, int height, service::Progress& progress, service::Json& metadata) {
    return sd::generate(root, fields, width, height, progress, metadata, {});
}
} // namespace dr::gen
