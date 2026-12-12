#include "whisper.h"

#include "gguf/gguf.h"
#include "tensor/ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace dr::whisper {
namespace {
using Floats = std::vector<float>;
using Samples = std::span<const float>;
using Check = std::function<void()>;

// The multilingual Whisper Tiny GGUF produced by transcribe.cpp. GGUF dimensions
// list the contiguous (innermost) dimension first. Activations are time-major.
constexpr int rate = 16000, seconds = 30, samples = rate * seconds;
constexpr int fft = 400, bins = fft / 2 + 1, hop = 160, mel = 80;
constexpr int frames = samples / hop, positions = frames / 2, tick = 2 * hop;
constexpr int width = 384, heads = 6, depth = 4, hidden = 4 * width;
constexpr int context = 448, vocab = 51865;
constexpr float masked = -std::numeric_limits<float>::infinity();

void poll(const Check& check) {
    if (check) check();
}

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("Whisper: " + message);
}

// Factor the 400-point real DFT into 16 length-25 transforms followed by
// 201 length-16 sums. Only the nonnegative frequency bins are consumed.
struct Spectrum {
    struct Complex { double re, im; };
    std::array<Complex, fft> roots;
    Spectrum() {
        for (int i = 0; i < fft; ++i) {
            const double a = -2.0 * std::numbers::pi * i / fft;
            roots[i] = {std::cos(a), std::sin(a)};
        }
    }
    void power(const float* x, float* out) const {
        Complex partial[25][16]{};
        for (int k = 0; k < 25; ++k)
            for (int a = 0; a < 25; ++a) {
                const auto r = roots[16 * ((k * a) % 25)];
                for (int b = 0; b < 16; ++b) {
                    partial[k][b].re += x[16*a+b] * r.re;
                    partial[k][b].im += x[16*a+b] * r.im;
                }
            }
        for (int k = 0; k < bins; ++k) {
            double re = 0, im = 0;
            for (int b = 0; b < 16; ++b) {
                const auto z = partial[k % 25][b], r = roots[(k * b) % fft];
                re += z.re * r.re - z.im * r.im;
                im += z.re * r.im + z.im * r.re;
            }
            out[k] = static_cast<float>(re * re + im * im);
        }
    }
};
} // namespace

std::size_t detail::trimmed_length(Samples segment) {
    // Whisper sometimes extends the final timestamp through digital silence.
    // Require 500 ms below one PCM16 quantization step, retaining 120 ms
    // after the last audible sample for a soft release. No leading trim.
    constexpr size_t min_tail = rate / 2, keep = rate * 120 / 1000;
    size_t end = segment.size();
    while (end && std::abs(segment[end - 1]) < 1e-5f) --end;
    if (!end || segment.size() - end < min_tail) return segment.size();
    return end + keep;
}

Floats detail::log_mel(Samples pcm, Samples window, Samples filters, const Check& check) {
    require(pcm.size() <= samples && window.size() == fft && filters.size() == mel * bins,
            "invalid frontend dimensions");
    static const Spectrum spectrum;
    Floats result(frames * mel, -10.f);
    // Centered windows reflect at the boundaries of the 30 s padded signal.
    // Drop the final centered STFT frame, as in Whisper's feature extractor.
    std::array<float, fft> x;
    std::array<float, bins> power;
    for (int t = 0; t < frames; ++t) {
        if (t % 128 == 0) poll(check);
        if (t * hop - fft / 2 >= int(pcm.size())) break;
        bool nonzero = false;
        for (int j = 0; j < fft; ++j) {
            int p = std::abs(t * hop + j - fft / 2);
            if (p >= samples) p = 2 * samples - 2 - p;
            x[j] = p < int(pcm.size()) ? pcm[p] * window[j] : 0.f;
            nonzero |= x[j] != 0.f;
        }
        if (!nonzero) continue;
        spectrum.power(x.data(), power.data());
        for (int m = 0; m < mel; ++m) {
            float sum = 0;
            for (int b = 0; b < bins; ++b) sum += filters[m * bins + b] * power[b];
            result[t * mel + m] = std::log10(std::max(sum, 1e-10f));
        }
    }
    const float floor = *std::max_element(result.begin(), result.end()) - 8;
    for (float& v : result) v = (std::max(v, floor) + 4) * 0.25f;
    return result;
}

void detail::timestamp_rules(std::span<float> scores, std::span<const int> sampled,
                             int eot, int first) {
    // Unlike plain-language generation, Whisper compares all remaining
    // timestamp probability mass to the best individual text token.
    require(eot >= 0 && first > eot && first < int(scores.size()), "invalid timestamp range");
    auto ts = scores.begin() + first;
    std::fill(scores.begin() + eot + 1, ts, masked); // controls and language codes
    if (sampled.empty()) {
        std::fill(scores.begin(), ts, masked);
        if (scores.size() - first > 51) std::fill(ts + 51, scores.end(), masked); // <=1 s
        return;
    }
    auto last = std::find_if(sampled.rbegin(), sampled.rend(), [=](int i){ return i >= first; });
    require(last != sampled.rend() && *last < int(scores.size()), "invalid timestamp history");
    bool after_end = last == sampled.rbegin() && sampled.size() > 1 &&
                     sampled[sampled.size() - 2] < first;
    if (last == sampled.rbegin() && !after_end) {
        std::fill(ts, scores.end(), masked); // start -> text or EOT
        return;
    }
    if (after_end) std::fill(scores.begin(), scores.begin() + eot, masked); // end -> start or EOT
    std::fill(ts, scores.begin() + *last + (after_end ? 0 : 1), masked);
    const float best_time = *std::max_element(ts, scores.end());
    if (best_time == masked) return;
    float mass = 0;
    for (auto it = ts; it != scores.end(); ++it) mass += std::exp(*it - best_time);
    if (best_time + std::log(mass) > *std::max_element(scores.begin(), ts))
        std::fill(scores.begin(), ts, masked);
}

namespace {
Floats read(const ModelIndex& model, const std::string& name, std::initializer_list<int> dims) {
    const auto& t = model.tensor(name);
    require(t.ndim == dims.size() && std::equal(dims.begin(), dims.end(), t.ne,
            [](int n, uint64_t d){ return uint64_t(n) == d; }), "bad shape for " + name);
    Floats data(t.rows() * t.cols());
    for (size_t i = 0; i < t.rows(); ++i) t.dequantize(i, data.data() + i * t.cols());
    require(std::all_of(data.begin(), data.end(), [](float f){ return std::isfinite(f); }),
            "nonfinite value in " + name);
    return data;
}

void gelu(Floats& x) {
    for (auto& v : x) v *= 0.5f * (1.f + std::erf(v * 0.7071067811865475f));
}

void residual(Floats& x, const Floats& delta) {
    for (size_t i = 0; i < x.size(); ++i) x[i] += delta[i];
}

struct Norm {
    Floats w, b;
    Norm(const ModelIndex& m, const std::string& prefix)
        : w(read(m, prefix + ".weight", {width})), b(read(m, prefix + ".bias", {width})) {}
    void operator()(const Floats& x, Floats& y) const {
        y.resize(x.size());
        tensor::layer_norm(x.data(), w.data(), b.data(), y.data(), int(x.size() / width), width);
    }
};

struct Linear {
    int in, out;
    Floats w, b;
    Linear(const ModelIndex& m, const std::string& prefix, int inputs, int outputs,
           bool bias = true)
        : in(inputs), out(outputs), w(read(m, prefix + ".weight", {inputs, outputs})) {
        if (bias) b = read(m, prefix + ".bias", {outputs});
    }
    void apply(Samples x, float* y) const {
        tensor::linear(x.data(), w.data(), b.empty() ? nullptr : b.data(), y,
                       int(x.size() / in), in, out);
    }
    void operator()(Samples x, Floats& y) const {
        y.resize(x.size() / in * out);
        apply(x, y.data());
    }
};

struct Conv {
    int in, stride;
    Floats w, b;
    Conv(const ModelIndex& m, const std::string& prefix, int inputs, int step)
        : in(inputs), stride(step), w(read(m, prefix + ".weight", {3, inputs, width})),
          b(read(m, prefix + ".bias", {width})) {}
    Floats operator()(const Floats& x) const {
        // Unfold [time, channel] into [output time, channel, kernel]. Padding 1.
        const int n = int(x.size() / in), rows = n / stride;
        Floats cols(rows * in * 3), y(rows * width);
        for (int t = 0; t < rows; ++t) {
            for (int i = 0; i < in; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const int p = t * stride + j - 1;
                    if (p >= 0 && p < n) cols[3 * (t * in + i) + j] = x[p * in + i];
                }
            }
        }
        tensor::linear(cols.data(), w.data(), b.data(), y.data(), rows, 3 * in, width);
        gelu(y);
        return y;
    }
};

struct Scratch {
    Floats norm, q, k, v, attended, out, ff;
};

struct Attention {
    Norm norm;
    Linear q, k, v, out;
    Attention(const ModelIndex& m, const std::string& block, const std::string& kind,
              const std::string& path)
        : norm(m, block + ".norm_" + kind), q(m, block + path + ".q", width, width),
          k(m, block + path + ".k", width, width, false), v(m, block + path + ".v", width, width),
          out(m, block + path + ".out", width, width) {}
    void query(const Floats& x, Scratch& s) const {
        norm(x, s.norm);
        q(s.norm, s.q);
    }
    void attend(Floats& x, Scratch& s, const float* keys, const float* values, int n) const {
        s.attended.resize(x.size());
        tensor::attention(s.q.data(), keys, values, s.attended.data(),
                          int(x.size() / width), n, heads, width / heads, 0.125f);
        out(s.attended, s.out);
        residual(x, s.out);
    }
};

struct FFN {
    Norm norm;
    Linear up, down;
    FFN(const ModelIndex& m, const std::string& block)
        : norm(m, block + ".norm_ffn"), up(m, block + ".ffn.fc1", width, hidden),
          down(m, block + ".ffn.fc2", hidden, width) {}
    void apply(Floats& x, Scratch& s) const {
        norm(x, s.norm);
        up(s.norm, s.ff);
        gelu(s.ff);
        down(s.ff, s.out);
        residual(x, s.out);
    }
};

struct EncoderLayer {
    Attention attn;
    FFN ff;
    EncoderLayer(const ModelIndex& m, const std::string& p) : attn(m,p,"attn",".attn"), ff(m,p) {}
    void apply(Floats& x, Scratch& s, const Check& check) const {
        attn.query(x, s);
        attn.k(s.norm, s.k);
        attn.v(s.norm, s.v);
        poll(check);
        attn.attend(x, s, s.k.data(), s.v.data(), positions);
        poll(check);
        ff.apply(x, s);
    }
};

struct Cache {
    Floats k, v, cross_k, cross_v;
    Cache() : k(context * width), v(context * width) {}
};

struct DecoderLayer {
    Attention self, cross;
    FFN ff;
    DecoderLayer(const ModelIndex& m, const std::string& p)
        : self(m,p,"self",".self_attn"), cross(m,p,"cross",".cross_attn"), ff(m,p) {}
    void apply(Floats& x, Scratch& s, Cache& c, int pos) const {
        self.query(x, s);
        self.k.apply(s.norm, c.k.data() + pos * width);
        self.v.apply(s.norm, c.v.data() + pos * width);
        self.attend(x, s, c.k.data(), c.v.data(), pos + 1);
        cross.query(x, s);
        cross.attend(x, s, c.cross_k.data(), c.cross_v.data(), positions);
        ff.apply(x, s);
    }
};

struct Tokens {
    Tokenizer bpe;
    int eot, start, task, no_speech, first;
    std::vector<std::pair<std::string, int>> languages;
    std::vector<int64_t> suppress, begin_suppress;

    explicit Tokens(const ModelIndex& m) : bpe(m) {
        auto words = m.strings("tokenizer.ggml.tokens");
        require(words.size() == vocab, "wrong vocabulary size");
        auto id = [&](std::string_view name) {
            auto it = std::find(words.begin(), words.end(), name);
            require(it != words.end(), "missing " + std::string(name));
            return int(it - words.begin());
        };
        eot = id("<|endoftext|>");
        start = id("<|startoftranscript|>");
        task = id("<|transcribe|>");
        no_speech = id("<|nocaptions|>");
        first = id("<|0.00|>");
        require(first + positions == vocab - 1 && id("<|30.00|>") == vocab - 1 &&
                eot == bpe.eos_id() && eot < start && start < first &&
                m.integer("stt.whisper.decoder_start_token_id") == start &&
                m.integer("stt.whisper.transcribe_token_id") == task &&
                m.integer("stt.whisper.no_timestamps_token_id") == first - 1,
                "invalid multilingual control tokens");
        for (auto lang : m.strings("general.languages")) {
            require(lang.size() == 2 || lang.size() == 3, "invalid language code");
            languages.emplace_back(lang, id("<|" + std::string(lang) + "|>"));
        }
        require(!languages.empty() && languages.size() <= 100, "invalid language list");
        suppress = m.integers("stt.whisper.suppress_tokens");
        begin_suppress = m.integers("stt.whisper.begin_suppress_tokens");
        for (auto list : {&suppress, &begin_suppress}) {
            require(!list->empty(), "missing token suppression metadata");
            for (auto t : *list) require(0 <= t && t < vocab, "invalid suppressed token");
        }
    }
    int language(std::string_view lang) const {
        if (lang == "auto") return -1;
        for (const auto& [code, token] : languages) if (lang == code) return token;
        throw std::invalid_argument("Whisper: unsupported language code");
    }
    int detect(const Floats& scores) const {
        const auto cmp = [&](const auto& a, const auto& b) {
            return scores[a.second] < scores[b.second];
        };
        return std::max_element(languages.begin(), languages.end(), cmp)->second;
    }
    int choose(Floats& scores, const std::vector<int>& generated, double& log_prob) const {
        for (auto i : suppress) scores[i] = masked;
        if (generated.empty()) for (auto i : begin_suppress) scores[i] = masked;
        detail::timestamp_rules(scores, generated, eot, first);
        int best = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
        require(std::isfinite(scores[best]), "all decoder candidates masked");
        tensor::softmax(scores.data(), vocab);
        log_prob += std::log(scores[best]);
        return best;
    }
};

struct Network {
    Tokens tokens;
    Floats filters, window, enc_pos, dec_pos, embedding;
    Conv conv1, conv2;
    Norm enc_final, dec_final;
    std::vector<EncoderLayer> enc;
    std::vector<DecoderLayer> dec;

    explicit Network(const ModelIndex& m)
        : tokens(m), filters(read(m, "frontend.mel_filterbank", {bins, mel})),
          window(read(m, "frontend.window", {fft})),
          enc_pos(read(m, "enc.pos_emb.weight", {width, positions})),
          dec_pos(read(m, "dec.pos_emb.weight", {width, context})),
          embedding(read(m, "dec.token_embd.weight", {width, vocab})),
          conv1(m, "enc.conv.0", mel, 1), conv2(m, "enc.conv.1", width, 2),
          enc_final(m, "enc.final_norm"), dec_final(m, "dec.final_norm") {
        for (int i = 0; i < depth; ++i) {
            enc.emplace_back(m, "enc.blocks." + std::to_string(i));
            dec.emplace_back(m, "dec.blocks." + std::to_string(i));
        }
    }

    Floats encode(Samples input, const Check& check, Floats* dump = nullptr) const {
        auto x = detail::log_mel(input, window, filters, check);
        if (dump) *dump = x;
        x = conv1(x);
        poll(check);
        x = conv2(x);
        residual(x, enc_pos);
        Scratch s;
        for (const auto& layer : enc) {
            poll(check);
            layer.apply(x, s, check);
        }
        enc_final(x, x);
        return x;
    }
};

struct Decoder {
    const Network& net;
    const Check& check;
    std::array<Cache, depth> cache;
    Scratch scratch;
    Floats x, logits;
    int pos = 0;

    Decoder(const Network& n, Samples audio, const Check& callback)
        : net(n), check(callback), x(width), logits(vocab) {
        // Each layer reads the same encoder sequence on every token.
        for (int i = 0; i < depth; ++i) {
            poll(check);
            net.dec[i].cross.k(audio, cache[i].cross_k);
            net.dec[i].cross.v(audio, cache[i].cross_v);
        }
    }

    void step(int id, bool output = true) {
        poll(check);
        require(pos < context, "decoder context exhausted");
        for (int i = 0; i < width; ++i)
            x[i] = net.embedding[id * width + i] + net.dec_pos[pos * width + i];
        for (int i = 0; i < depth; ++i) net.dec[i].apply(x, scratch, cache[i], pos);
        ++pos;
        if (!output) return;
        net.dec_final(x, x);
        tensor::linear(x.data(), net.embedding.data(), nullptr, logits.data(), 1, width, vocab);
        require(std::all_of(logits.begin(), logits.end(), [](float f){ return std::isfinite(f); }),
                "nonfinite decoder output");
    }

    std::vector<int> run(int language) {
        const auto& tokens = net.tokens;
        step(tokens.start);
        if (language < 0) language = tokens.detect(logits);
        tensor::softmax(logits.data(), vocab);
        const float silence = logits[tokens.no_speech];
        step(language, false);
        step(tokens.task);
        std::vector<int> ids;
        double log_prob = 0;
        for (int i = 0; i < context / 2; ++i) {
            int next = tokens.choose(logits, ids, log_prob);
            if (next == tokens.eot) break;
            ids.push_back(next);
            step(next);
        }
        if (silence > 0.6f && log_prob <= -double(ids.size() + 1)) return {};
        return ids;
    }
};

void check_model(const ModelIndex& m) {
    require(m.architecture() == "whisper" && m.str("stt.variant") == "whisper-tiny",
            "expected a multilingual Whisper Tiny GGUF");
    for (const std::string prefix : {"stt.whisper.encoder.", "stt.whisper.decoder."}) {
        require(m.integer(prefix + "n_layers") == depth && m.integer(prefix + "n_heads") == heads &&
                m.integer(prefix + "d_model") == width && m.integer(prefix + "ffn_dim") == hidden &&
                m.str(prefix + "activation") == "gelu", "unsupported " + prefix + "configuration");
    }
    require(m.integer("stt.whisper.encoder.max_source_positions") == positions &&
            m.integer("stt.whisper.decoder.max_target_positions") == context &&
            m.integer("stt.whisper.decoder.vocab_size") == vocab &&
            m.boolean("stt.whisper.decoder.tie_word_embeddings") &&
            !m.boolean("stt.whisper.decoder.scale_embedding"), "unsupported decoder");
    require(m.integer("stt.frontend.sample_rate") == rate && m.integer("stt.frontend.n_fft") == fft &&
            m.integer("stt.frontend.win_length") == fft && m.integer("stt.frontend.hop_length") == hop &&
            m.integer("stt.frontend.num_mels") == mel && m.integer("stt.frontend.n_samples") == samples &&
            m.boolean("stt.frontend.center") && m.str("stt.frontend.pad_mode") == "reflect" &&
            m.str("stt.frontend.normalize") == "whisper_logmel", "unsupported audio frontend");
}

// A simple digital-silence gate. Restrict its use to removing very quiet
// boundaries; the model also estimates no-speech probability for each window.
bool active(Samples pcm) {
    return std::any_of(pcm.begin(), pcm.end(), [](float v){ return std::abs(v) > 1e-4f; });
}

size_t append_segments(std::vector<Segment>& result, const Tokens& tokens,
                       std::span<const int> ids, size_t base, Samples part, bool final) {
    size_t start = 0, confirmed = 0, text_begin = 0;
    auto append = [&](size_t end, size_t text_end) {
        end = std::min(end, part.size());
        if (start >= end || text_begin == text_end || !active(part.subspan(start, end-start))) return;
        auto text = tokens.bpe.decode(ids.subspan(text_begin, text_end - text_begin));
        const auto first = text.find_first_not_of(" \r\n\t");
        if (first == std::string::npos) return;
        text = text.substr(first, text.find_last_not_of(" \r\n\t") - first + 1);
        // Adjust only the reported endpoint, never the seek position, token
        // history or PCM used for this or subsequent inference windows.
        end = start + detail::trimmed_length(part.subspan(start, end - start));
        int64_t a = int64_t((base + start) / 16), b = int64_t((base + end) / 16);
        if (a < b) result.push_back({a, b, std::move(text)});
    };
    // Timestamp pairs have the form <start> text <end> <start> text <end>.
    // Don't commit an unfinished trailing phrase when another window follows.
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < tokens.first) continue;
        const size_t time = size_t(ids[i] - tokens.first) * tick;
        if (i > text_begin) {
            append(time, i);
            confirmed = std::min(time, part.size());
        }
        start = time;
        text_begin = i + 1;
    }
    if (final && text_begin < ids.size()) append(part.size(), ids.size());
    if (final || ids.empty() || (ids.size() > 1 && ids.back() >= tokens.first &&
                                ids[ids.size()-2] < tokens.first)) return part.size();
    // The model ran out of room, or predicted a new start without its end.
    // Retry from the last confirmed boundary, with a bound on repeated work.
    return confirmed >= size_t(rate) ? confirmed : std::min(part.size(), size_t(samples - 2 * rate));
}
} // namespace

struct Recognizer::Impl : Network {
    explicit Impl(const ModelIndex& m) : Network(m) {}
};

detail::Checkpoints detail::probe(const std::filesystem::path& file, Samples pcm,
                                  std::span<const int> prefix) {
    ModelIndex m(file);
    check_model(m);
    require(!prefix.empty() && prefix.size() <= context, "invalid prefix size");
    Network net(m);
    Checkpoints result;
    const Check check;
    result.encoder = net.encode(pcm, check, &result.mel);
    Decoder decoder(net, result.encoder, check);
    for (int id : prefix) {
        require(id >= 0 && id < vocab, "invalid prefix token");
        decoder.step(id);
        result.logits.insert(result.logits.end(), decoder.logits.begin(), decoder.logits.end());
    }
    return result;
}

Recognizer::Recognizer(const std::filesystem::path& file) {
    ModelIndex m(file);
    check_model(m);
    model = std::make_shared<Impl>(m);
}

std::vector<Segment> Recognizer::transcribe(Samples pcm, std::string_view lang,
                                           const Check& check) const {
    poll(check);
    const int language = model->tokens.language(lang);
    if (std::any_of(pcm.begin(), pcm.end(), [](float v){ return !std::isfinite(v); }))
        throw std::invalid_argument("Whisper: nonfinite PCM");
    std::vector<Segment> result;
    for (size_t offset = 0; offset < pcm.size();) {
        poll(check);
        // Keep up to 200 ms of pre-roll after long digital silence. This also
        // keeps the first timestamp inside Whisper's one-second initial range.
        while (pcm.size() - offset > rate / 5 &&
               !active(pcm.subspan(offset, rate / 5))) offset += rate / 5;
        auto part = pcm.subspan(offset, std::min(size_t(samples), pcm.size() - offset));
        if (!active(part)) break;
        if (part.size() < pcm.size() - offset) {
            // Prefer a quiet split within the last two seconds of the window.
            for (size_t cut = part.size(); cut >= part.size() - 2 * rate; cut -= tick) {
                if (!active(part.subspan(cut - rate / 5, rate / 5))) {
                    part = part.first(cut);
                    break;
                }
            }
        }
        auto features = model->encode(part, check);
        Decoder decoder(*model, features, check);
        const auto ids = decoder.run(language);
        offset += append_segments(result, model->tokens, ids, offset, part,
                                  offset + part.size() == pcm.size());
    }
    return result;
}
} // namespace dr::whisper
