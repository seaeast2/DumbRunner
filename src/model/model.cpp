#include "model.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dr {
std::vector<Weight> Layer::matrices() const {
    return {gate, up, down, q, k, v, out, qkv, z, alpha, beta};
}
std::vector<Weight> Layer::vectors() const {
    return {norm, post, qbias, kbias, vbias, qnorm, knorm, conv, dt, a, ssm_norm};
}
uint64_t Layer::weight_bytes() const {
    uint64_t sum = 0;
    for (auto w : matrices()) if (w) sum += w->bytes;
    for (auto w : vectors()) if (w) sum += w->rows()*w->cols()*sizeof(float);
    return sum;
}

static void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

Model::Model(const ModelIndex& file) : index(file), arch(file.architecture()) {
    gated = arch == "qwen35";
    neox = gated || arch == "qwen2" || arch == "qwen3";
    require(neox || arch == "mistral3" || arch == "ministral3" || arch == "llama",
            "unsupported GGUF architecture: " + arch);
    const auto prefix = arch + ".";
    auto num = [&](std::string key, float def) {
        float val = float(file.number(prefix + key, def));
        require(std::isfinite(val), "invalid " + key);
        return val;
    };
    auto count = [&](std::string key, int def=0) {
        auto val = file.integer(prefix + key, def);
        require(val > 0 && val <= (1 << 24), "invalid or absent " + prefix + key);
        return int(val);
    };
    int blocks = count("block_count");
    int64_t mtp = file.integer(prefix + "nextn_predict_layers", 0);
    require(blocks <= 512 && mtp >= 0 && mtp < blocks, "invalid layer count");
    blocks -= int(mtp); // optional multi-token prediction head isn't used by greedy decoding
    width = count("embedding_length");
    hidden = count("feed_forward_length");
    context = count("context_length");
    heads = count("attention.head_count");
    kv_heads = count("attention.head_count_kv", heads);
    dim = count("attention.key_length", width/heads);
    int default_rotary=dim;
    if (gated && !file.has(prefix+"rope.dimension_count") && file.has(prefix+"rope.dimension_sections")) {
        int64_t total=0;
        for (auto n:file.integers(prefix+"rope.dimension_sections")) {
            require(n>=0 && n<=dim/2, "invalid RoPE section");
            total+=n;
        }
        require(total>0 && total<=dim/2, "invalid total RoPE section size");
        default_rotary=int(2*total);
    }
    rotary = count("rope.dimension_count",default_rotary);
    require(heads <= 512 && heads % kv_heads == 0 && dim <= 1024 && rotary <= dim && rotary%2 == 0
        && count("attention.value_length", dim) == dim, "unsupported attention shape");
    if (gated) {
        sk = count("ssm.group_count");
        sv = count("ssm.time_step_rank");
        sd = count("ssm.state_size");
        kernel = count("ssm.conv_kernel");
        require(sk <= sv && sv <= 512 && sv%sk == 0 && sd <= 512 && kernel >= 2 && kernel <= 64
            && count("ssm.inner_size") == sd*sv, "invalid recurrent shape");
        channels = (2*sk+sv)*sd;
    }
    eps = num("attention.layer_norm_rms_epsilon", 1e-6f);
    scale = num("attention.scale", 1/std::sqrt(float(dim)));
    temp = num("attention.temperature_scale", 0);
    original_ctx = count("rope.scaling.original_context_length", context);
    auto kind = file.str(prefix+"rope.scaling.type","none");
    require(kind == "none" || kind == "linear" || kind == "yarn" || kind == "default",
            "unsupported RoPE scaling: " + kind);
    float base = num("rope.freq_base", 10000);
    float factor = kind == "yarn" || kind == "linear" ? num("rope.scaling.factor",1) : 1;
    require(eps > 0 && base > 1 && factor > 0 && scale > 0, "invalid attention parameters");
    auto correction = [&](float rotations) {
        return rotary * std::log(original_ctx / (6.28318530718f*rotations)) / (2*std::log(base));
    };
    float low = std::max(0.f,std::floor(correction(num("rope.scaling.yarn_beta_fast",32))));
    float high = std::min(float(rotary-1),std::ceil(correction(num("rope.scaling.yarn_beta_slow",1))));
    if (kind == "yarn") {
        float m = num("rope.scaling.yarn_log_multiplier", arch=="mistral3" || arch=="ministral3" ? 1.f : 0.f);
        rope_scale = (1+0.1f*std::log(factor))/(1+0.1f*m*std::log(factor));
    }
    for (int i=0; i<rotary/2; ++i) {
        float mix = kind=="yarn" ? std::clamp((i-low)/std::max(0.001f,high-low),0.f,1.f) : 1.f;
        frequencies.push_back(std::pow(base, -2.f*i/rotary) * (1-mix+mix/factor));
    }

    std::string block;
    auto take = [&](std::string name, size_t in, size_t out=1, bool optional=false) -> Weight {
        auto t = file.find(block+name);
        if (!t && optional) return nullptr;
        require(t != nullptr, "missing tensor: "+block+name);
        require(t->cols()==in && t->rows()==out && t->ndim<=2, "unexpected shape: "+t->name+
            " expected ["+std::to_string(in)+","+std::to_string(out)+"] got ["+
            std::to_string(t->cols())+","+std::to_string(t->rows())+"]");
        return t;
    };
    auto tokens = file.tensor("token_embd.weight").rows();
    auto slice = [&](Weight w, int start, int rows) -> Weight {
        auto& part=slices.emplace_back(*w);
        part.data=w->row(start);
        part.ne[1]=rows;
        part.bytes=rows*part.row_size;
        return &part;
    };
    require(tokens > 0 && tokens <= (1<<24), "vocabulary size out of range");
    vocab = int(tokens);
    embed = take("token_embd.weight",width,vocab);
    norm = take("output_norm.weight",width);
    output = take("output.weight",width,vocab,true);
    if (!output) output = embed;
    for (int i=0; i<blocks; ++i) {
        block = "blk."+std::to_string(i)+".";
        Layer l;
        l.norm = take("attn_norm.weight",width);
        l.post = take(file.find(block+"post_attention_norm.weight") ? "post_attention_norm.weight" :
                      file.find(block+"attn_post_norm.weight") ? "attn_post_norm.weight" : "ffn_norm.weight",width);
        l.gate = take("ffn_gate.weight",width,hidden);
        l.up = take("ffn_up.weight",width,hidden);
        l.down = take("ffn_down.weight",hidden,width);
        if (gated && file.find(block+"ssm_conv1d.weight")) {
            l.conv = take("ssm_conv1d.weight",kernel,channels);
            if(auto combined=take("attn_qkv_gate.weight",width,channels+sv*sd,true)) {
                l.qkv=slice(combined,0,channels);
                l.z=slice(combined,channels,sv*sd);
            } else {
                l.qkv = take("attn_qkv.weight",width,channels);
                l.z = take("attn_gate.weight",width,sv*sd);
            }
            if(auto combined=take("ssm_beta_alpha.weight",width,sv*2,true)) {
                l.beta=slice(combined,0,sv);
                l.alpha=slice(combined,sv,sv);
            } else {
                l.alpha = take("ssm_alpha.weight",width,sv);
                l.beta = take("ssm_beta.weight",width,sv);
            }
            l.dt = take("ssm_dt.bias",sv);
            l.a = take("ssm_a",sv);
            l.ssm_norm = take("ssm_norm.weight",sd);
            l.out = take("ssm_out.weight",sv*sd,width);
        } else {
            int qsize = heads*dim*(gated ? 2 : 1), kv = kv_heads*dim;
            if(auto combined=take("attn_qkv.weight",width,qsize+2*kv,true)) {
                l.q=slice(combined,0,qsize);
                l.k=slice(combined,qsize,kv);
                l.v=slice(combined,qsize+kv,kv);
            } else {
                l.q = take("attn_q.weight",width,qsize);
                l.k = take("attn_k.weight",width,kv);
                l.v = take("attn_v.weight",width,kv);
            }
            l.qbias = take("attn_q.bias",qsize,1,true);
            l.kbias = take("attn_k.bias",kv,1,true);
            l.vbias = take("attn_v.bias",kv,1,true);
            l.qnorm = take("attn_q_norm.weight",dim,1,!gated);
            l.knorm = take("attn_k_norm.weight",dim,1,!gated);
            l.out = take("attn_output.weight",heads*dim,width);
        }
        layers.push_back(l);
    }
}

uint64_t Model::cache(const Layer& l, int ctx, bool half) const {
    if (l.recurrent()) return 4ull*(uint64_t(sv)*sd*sd + uint64_t(channels)*(kernel-1));
    return uint64_t(ctx)*kv_heads*dim*(half ? 4 : 8);
}
float Model::attention_scale(int pos) const {
    return scale * (1.f + temp*std::log(1.f+float(pos/original_ctx)));
}
}
