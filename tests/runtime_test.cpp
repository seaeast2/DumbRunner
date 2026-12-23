#include "runtime/session.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#ifdef _WIN32
#include <process.h>
constexpr auto process_id = _getpid;
#else
#include <unistd.h>
constexpr auto process_id = getpid;
#endif

using namespace dr;
namespace {

void check(bool value, const char* msg) {
    if (!value) throw std::runtime_error(msg);
}

template<class Fn> void rejects(Fn fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid session input accepted");
}

// Tiny standalone GGUF writer. Never requires a model download or tokenizer.
struct Bytes : std::vector<uint8_t> {
    template<class T> void put(T v) {
        auto p = reinterpret_cast<const uint8_t*>(&v);
        insert(end(), p, p + sizeof v);
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        insert(end(), s.begin(), s.end());
    }
    void align32() { resize((size() + 31) & ~size_t(31)); }
};

struct File {
    std::filesystem::path path = "runtime-test-" + std::to_string(process_id()) + ".gguf";
    ~File() { std::error_code ignored; std::filesystem::remove(path, ignored); }
};

constexpr int width = 64, vocab = 17, dim = 32;

void write_fixture(const File& file, const std::string& arch, bool analytic = false) {
    const bool gated = arch == "qwen35";
    const int hidden = arch == "qwen2" && !analytic ? 1024 : 128; // cross worker threshold
    Bytes metadata, info, data;
    uint64_t nk = 1, nt = 0;
    metadata.str("general.architecture");
    metadata.put<uint32_t>(8);
    metadata.str(arch);
    auto key = [&](const std::string& name, uint32_t value) {
        ++nk;
        metadata.str(arch + "." + name);
        metadata.put<uint32_t>(4);
        metadata.put(value);
    };
    key("block_count", 2);
    key("embedding_length", width);
    key("feed_forward_length", hidden);
    key("context_length", 16);
    key("attention.head_count", 2);
    key("attention.head_count_kv", 1);
    key("rope.dimension_count", gated ? 16 : dim);
    if (gated) {
        key("ssm.group_count", 1);
        key("ssm.time_step_rank", 2);
        key("ssm.state_size", dim);
        key("ssm.inner_size", 2 * dim);
        key("ssm.conv_kernel", 4);
    }
    std::string prefix;
    std::mt19937 rng(7261);
    auto header = [&](const std::string& name, int n, int m, GgmlType type) {
        ++nt;
        data.align32();
        info.str(prefix + name);
        info.put<uint32_t>(m > 1 ? 2 : 1);
        info.put<uint64_t>(n);
        if (m > 1) info.put<uint64_t>(m);
        info.put(type);
        info.put<uint64_t>(data.size());
    };
    auto vec = [&](const std::string& name, int n, float value) {
        header(name, n, 1, GgmlType::F32);
        for (int i = 0; i < n; ++i) data.put(value);
    };
    auto mat = [&](const std::string& name, int n, int m) {
        header(name, n, m, GgmlType::Q8_0);
        const bool identity = name == "token_embd.weight" ||
            (prefix == "blk.0." && (name == "attn_v.weight" || name == "attn_output.weight"));
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < n; ++c) {
                if (c % 32 == 0) data.put<uint16_t>(analytic ? 0x3c00 : 0x1c00); // 1 or 1/256
                int q = analytic ? int(identity && r == c) : int(rng() % 17) - 8;
                data.put<int8_t>(int8_t(q));
            }
        }
    };
    mat("token_embd.weight", width, vocab);
    vec("output_norm.weight", width, 1);
    if (arch != "qwen2") mat("output.weight", width, vocab);
    for (int i = 0; i < 2; ++i) {
        prefix = "blk." + std::to_string(i) + ".";
        vec("attn_norm.weight", width, 1);
        vec(gated ? "post_attention_norm.weight" : "ffn_norm.weight", width, 1);
        mat("ffn_gate.weight", width, hidden);
        mat("ffn_up.weight", width, hidden);
        mat("ffn_down.weight", hidden, width);
        if (gated && i == 0) {
            header("ssm_conv1d.weight", 4, 4 * dim, GgmlType::F32);
            for (int c = 0; c < 4 * dim; ++c)
                for (float v : {0.1f, -0.25f, 0.4f, 0.9f}) data.put(v);
            mat("attn_qkv.weight", width, 4 * dim);
            mat("attn_gate.weight", width, 2 * dim);
            mat("ssm_alpha.weight", width, 2);
            mat("ssm_beta.weight", width, 2);
            vec("ssm_dt.bias", 2, -0.75f);
            vec("ssm_a", 2, -1);
            vec("ssm_norm.weight", dim, 1);
            mat("ssm_out.weight", 2 * dim, width);
        } else {
            mat("attn_q.weight", width, gated ? 4 * dim : 2 * dim);
            mat("attn_k.weight", width, dim);
            mat("attn_v.weight", width, dim);
            if (gated) {
                vec("attn_q_norm.weight", dim, 1);
                vec("attn_k_norm.weight", dim, 1);
            } else if (arch == "qwen2" && !analytic) {
                vec("attn_q.bias", width, -0.02f);
                vec("attn_k.bias", dim, 0.05f);
                vec("attn_v.bias", dim, 0.01f);
            }
            mat("attn_output.weight", width, width);
        }
    }
    Bytes blob;
    blob.put<uint32_t>(0x46554747);
    blob.put<uint32_t>(3);
    blob.put(nt);
    blob.put(nk);
    blob.insert(blob.end(), metadata.begin(), metadata.end());
    blob.insert(blob.end(), info.begin(), info.end());
    blob.align32();
    std::ofstream out(file.path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (auto* part : {&blob, &data})
        out.write(reinterpret_cast<const char*>(part->data()), std::streamsize(part->size()));
    out.close();
}

using Scores = std::vector<float>;
void compare(const Scores& actual, const Scores& expected, float tol) {
    check(actual.size() == vocab && expected.size() == vocab, "logit count");
    for (int i = 0; i < vocab; ++i) {
        if (!(std::abs(actual[i] - expected[i]) <= tol * (1 + std::abs(expected[i])))) {
            std::cerr << "logit " << i << " expected " << expected[i] << " got " << actual[i] << '\n';
            throw std::runtime_error("logit mismatch");
        }
    }
}

Settings defaults() {
    Settings s;
    s.ctx = 7;
    s.chunk = 2;
    s.threads = 1;
    s.strict = true;
    s.half = false;
    s.mode = cpu::Mode::Scalar;
    return s;
}

void analytical_attention() {
    File file;
    write_fixture(file, "qwen2", true);
    Model m{ModelIndex(file.path)};
    Session session(m, defaults());
    // Q and K are zero, hence weight 1/2 on both values. With identity
    // embedding/V/O the first two coordinates before the final norm are
    // [a, a+1]. Both query heads see the same V, so coordinates 32,33
    // are [a,a]. All FFNs and the second attention have zero output.
    const int ids[]{0, 1};
    Scores actual, expected(vocab);
    check(session.forward(ids, &actual) == 1, "known argmax");
    const double a = 0.5 / std::sqrt(1.0 / width + 1e-6);
    const double d = std::sqrt((3 * a * a + (a + 1) * (a + 1)) / width + 1e-6);
    expected[0] = float(a / d);
    expected[1] = float((a + 1) / d);
    compare(actual, expected, 1e-6f);
}

constexpr int tokens[]{1, 5, 4, 8, 2, 6, 7};

void verify(const Model& m, Settings s, const Scores& prefill, const Scores& last, float tol) {
    Session session(m, s);
    const auto ids = std::span<const int>(tokens);
    Scores y;
    int id = session.forward(ids.first(6), &y);
    check(id == std::max_element(y.begin(), y.end()) - y.begin(), "greedy argmax");
    compare(y, prefill, tol);
    check(session.position() == 6, "prefill position");
    check(session.snapshot(1).position==0, "snapshot exceeded byte limit");
    auto saved=session.snapshot(1<<20);
    check(saved.position==6, "missing prefix");
    session.forward(ids.last(1), &y);
    compare(y, last, tol);
    rejects([&] { session.forward(ids.first(1)); });
    check(session.position() == 7, "context limit mutated position");
    if (s.mode == cpu::Mode::Generated) {
        const auto& a = session.stats();
        check(a.cpu_calls && !a.fallbacks && a.cpu_calls == a.generated_calls, "generated kernel bypassed");
    }
    if (s.gpu_layers > 0) {
        const auto& a = session.stats();
        check(a.gpu_calls && a.resident, "GPU did not execute");
        const size_t boundary = s.gpu_layers < 2 ? 7 * width * sizeof(float) : 0;
        check(a.h2d == boundary, "unexpected host to device transfer");
    }
    const auto reference=y;
    session.reset();
    check(session.restore(saved), "failed to restore prefix");
    session.forward(ids.last(1), &y);
    compare(y, reference, 0.f);
    saved.data.pop_back();
    check(!session.restore(saved), "accepted incomplete snapshot");
    session.reset();
    check(!session.position(), "session reset");
    int invalid[]{1, vocab};
    rejects([&] { session.forward(invalid); });
    rejects([&] { session.forward({}); });
    check(!session.position(), "invalid input consumed positions");
    session.forward(ids, &y);
    compare(y, last, tol);
}

void test_model(const std::string& arch) {
    File file;
    write_fixture(file, arch);
    Model m{ModelIndex(file.path)};
    check((m.embed == m.output) == (arch == "qwen2"), "tied embedding resolution");
    check(m.layers[0].recurrent() == (arch == "qwen35"), "recurrent block type");
    check(m.neox == (arch != "mistral3"), "rotary layout");
    if (arch == "qwen35") {
        const auto ids = std::span<const int>(tokens);
        std::vector<float> image(4 * width);
        for (int j = 0; j < 4; ++j) m.embed->dequantize(tokens[1+j],image.data()+j*width);
        Settings opts = defaults();
        Session cpu(m,opts);
        Scores expected, plain, vision, next;
        cpu.forward(ids, &plain);
        cpu.reset();
        rejects([&]{cpu.prefill(ids, 1, 2, 3, image);});
        rejects([&]{cpu.prefill(ids, 4, 2, 2, image);});
        auto verify_recovery = [&](Session& session, float tol) {
            // Invalid trailing ID after a valid image span. No explicit reset
            // before the plain forward: stale M-RoPE state changes its logits.
            std::vector<int> bad(ids.begin(), ids.end());
            bad.back() = vocab;
            rejects([&]{session.prefill(bad, 1, 2, 2, image);});
            check(!session.position(), "invalid visual IDs consumed positions");
            session.forward(ids, &expected);
            compare(expected, plain, tol);
            session.reset();

            // The first two-token chunk includes one patch. Abort before
            // the next chunk and ensure recurrent state and coordinates reset.
            int polls = 0;
            struct Cancelled {};
            try {
                session.prefill(ids, 1, 2, 2, image, nullptr, [&] {
                    if (++polls == 2) throw Cancelled{};
                });
                throw std::runtime_error("visual prefill ignored cancellation");
            } catch (const Cancelled&) {}
            check(!session.position(), "cancelled prefill consumed positions");
            session.forward(ids, &expected);
            compare(expected, plain, tol);
            session.reset();
        };
        verify_recovery(cpu, 0);
        cpu.prefill(ids.first(6), 1, 2, 2, image, &vision);
        cpu.forward(ids.last(1), &next);
        check(next!=plain, "M-RoPE failed to change visual positions");
        cpu.reset();
        int polls = 0;
        cpu.prefill(ids.first(6), 1, 2, 2, image, &expected, [&]{ ++polls; });
        check(polls == 3, "expected a check before every visual chunk");
        compare(expected, vision, 0);
        cpu.forward(ids.last(1), &expected);
        compare(expected, next, 0);
        cpu.reset();
        cpu.forward(ids, &expected);
        compare(expected,plain,0);
        // Replacing one ID with its own embedding at a 1x1 grid should be a no-op.
        cpu.reset();
        cpu.prefill(ids, 1, 1, 1, std::span(image).first(width), &expected);
        compare(expected,plain,0);
#ifdef DR_CUDA
        if (!device_info().starts_with("CUDA unavailable")) {
            for(int count:{1,2}) {
                opts.gpu_layers=count;
                Session device(m,opts);
                verify_recovery(device, 3e-5f);
                device.prefill(ids.first(6),1,2,2,image,&expected,[]{});
                compare(expected,vision,3e-5f);
                device.forward(ids.last(1),&expected);
                compare(expected,next,3e-5f);
            }
        }
#endif
    }
    Settings invalid = defaults();
    invalid.ctx = 17;
    rejects([&] { plan(m, invalid); });
    for (int policy = 0; policy < 3; ++policy) {
        Settings s = defaults();
        s.i8 = policy == 1;
        s.half = policy == 2;
        Scores prefill, last;
        Session ref(m, s);
        for (int i = 0; i < 7; ++i)
            ref.forward(std::span<const int>(tokens + i, 1), i == 6 ? &last : &prefill);
        verify(m, s, prefill, last, 0);
        s.threads = 3;
        if (cpu::has_avx2()) {
            s.mode = cpu::Mode::Avx2;
            verify(m, s, prefill, last, s.half ? 8e-4f : 1e-5f);
            if (s.i8) {
                s.mode = cpu::Mode::Generated;
                verify(m, s, prefill, last, 1e-5f);
            }
        }
#ifdef DR_CUDA
        if (!s.i8 && !device_info().starts_with("CUDA unavailable")) {
            for (int count : {1, 2}) {
                s.gpu_layers = count;
                verify(m, s, prefill, last, s.half ? 8e-4f : 2e-5f);
            }
            s.gpu_layers = -1;
            s.reserve = SIZE_MAX;
            check(plan(m, s).split == 2, "GPU budget fallback");
        }
#endif
    }
    std::cout << arch << " fixture passed\n";
}
} // namespace

int main() {
    try {
        analytical_attention();
        for (const auto* arch : {"qwen2", "qwen35", "mistral3"}) test_model(arch);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
