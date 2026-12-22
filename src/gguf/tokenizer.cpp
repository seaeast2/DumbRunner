#include "gguf.h"

#ifdef _WIN32
#include <icu.h>
#pragma comment(lib, "icu.lib") // Windows SDK, Unicode regex with UTF-8 native offsets

#else
#include <unicode/unorm2.h>
#include <unicode/uregex.h>
#include <unicode/ustring.h>
#endif
#include <algorithm>
#include <array>
#include <optional>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace dr {
namespace {
using Text = std::string_view;

[[noreturn]] void fail(std::string message) {
    throw std::runtime_error("Tokenizer: " + message);
}

// Both Qwen tokenizers apply NFC before pre-tokenization. Tekken preserves
// the original bytes even for canonically equivalent Unicode sequences.
std::string normalized_utf8(Text text) {
    if (text.size() > INT_MAX - 1) fail("input exceeds ICU size limit");
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfc = unorm2_getNFCInstance(&status);
    std::vector<UChar> input(text.size() + 1);
    int32_t length = 0;
    u_strFromUTF8(input.data(), static_cast<int32_t>(input.size()), &length,
                  text.data(), static_cast<int32_t>(text.size()), &status);
    if (U_FAILURE(status)) fail(u_errorName(status));
    const auto needed = unorm2_normalize(nfc, input.data(), length, nullptr, 0, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR || needed <= 0 || needed > (INT_MAX - 1) / 3)
        fail("invalid NFC output size");
    status = U_ZERO_ERROR;
    std::vector<UChar> normalized(needed + 1);
    unorm2_normalize(nfc, input.data(), length, normalized.data(), needed + 1, &status);
    std::string bytes(needed * 3 + 1, '\0');
    u_strToUTF8(bytes.data(), static_cast<int32_t>(bytes.size()), &length, normalized.data(),
                needed, &status);
    if (U_FAILURE(status)) fail(u_errorName(status));
    bytes.resize(length);
    return bytes;
}

// Byte-level BPE maps 256 byte values to printable Unicode code points. The
// token table and merge pairs use this alphabet, not literal UTF-8 bytes.
std::array<std::string, 256> alphabet() {
    std::array<std::string, 256> result;
    int escaped = 256;
    for (int i = 0; i < 256; ++i) {
        const bool printable = (33 <= i && i <= 126) || (161 <= i && i <= 172) || i >= 174;
        const int cp = printable ? i : escaped++;
        if (cp < 128) result[i] += static_cast<char>(cp);
        else {
            result[i] += static_cast<char>(0xc0 | (cp >> 6));
            result[i] += static_cast<char>(0x80 | (cp & 63));
        }
    }
    return result;
}

std::string pattern_for(Text pre) {
    if (pre == "gpt2")
        return R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
    const std::string tail = R"(|\s*[\r\n]+|\s+(?!\S)|\s+)";
    if (pre == "tekken" || pre == "tekken-num3" || pre == "pixtral") {
        const std::string head = R"([^\r\n\p{L}\p{N}]?)";
        const std::string upper = R"([\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}])";
        const std::string lower = R"([\p{Ll}\p{Lm}\p{Lo}\p{M}])";
        const auto digits = pre == "tekken-num3" ? R"(\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})))" : R"(\p{N})";
        return head + upper + "*" + lower + "+|" + head + upper + "+" + lower + "*|" +
               digits + R"(| ?[^\s\p{L}\p{N}]+[\r\n/]*)" + tail;
    }
    if (pre != "qwen2" && pre != "qwen35" && pre != "deepseek-r1-qwen")
        fail("unsupported tokenizer.ggml.pre: " + std::string(pre));
    const std::string letters = pre == "qwen35" ? R"(\p{L}\p{M})" : R"(\p{L})";
    return R"('(?i:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?[)" + letters +
           R"(]+|\p{N}| ?[^\s\p{N})" + letters + R"(]+[\r\n]*)" + tail;
}

template<class Fn>
void split_utf8(const std::string& pattern, Text text, Fn emit) {
    if (text.empty()) return;
    UErrorCode status = U_ZERO_ERROR;
    using Input = std::unique_ptr<UText, decltype(&utext_close)>;
    using Regex = std::unique_ptr<URegularExpression, decltype(&uregex_close)>;
    Input input(utext_openUTF8(nullptr, text.data(), static_cast<int64_t>(text.size()), &status), utext_close);
    Regex re(uregex_openC(pattern.c_str(), 0, nullptr, &status), uregex_close);
    if (U_FAILURE(status)) fail(u_errorName(status));
    uregex_setUText(re.get(), input.get(), &status);
    size_t pos = 0;
    while (uregex_findNext(re.get(), &status)) {
        auto start = static_cast<size_t>(uregex_start64(re.get(), 0, &status));
        auto stop = static_cast<size_t>(uregex_end64(re.get(), 0, &status));
        if (U_FAILURE(status) || pos != start || stop <= start || stop > text.size())
            fail("invalid pre-tokenization boundary");
        emit(text.substr(start, stop - start));
        pos = stop;
    }
    if (U_FAILURE(status)) fail(u_errorName(status));
    if (pos != text.size()) fail("incomplete pre-tokenization");
}

uint64_t pair_key(int a, int b) {
    return (uint64_t(a) << 32) | uint32_t(b);
}

struct Merge {
    int rank;
    int result;
};

struct Candidate {
    int position;
    Merge merge;
    uint64_t key;
    bool operator<(const Candidate& rhs) const {
        if (merge.rank != rhs.merge.rank) return merge.rank > rhs.merge.rank;
        return position > rhs.position;
    }
};
} // namespace

struct Tokenizer::Impl {
    std::optional<ModelIndex> mapping;
    std::vector<std::string> strings;
    std::vector<Text> vocab;
    std::unordered_map<Text, int> ids;
    std::array<int, 256> bytes;
    std::unordered_map<Text, unsigned char> byte_for;
    std::array<std::string, 256> symbols = alphabet();
    std::unordered_map<uint64_t, Merge> merges;
    std::vector<bool> special;
    std::vector<int> controls, stops;
    std::string pre, pattern;
    int bos, eos;
    bool add_bos, add_eos, tekken, qwen35;

    Impl(std::vector<std::string> tokens, const std::vector<std::string>& ranks,
         const std::vector<int>& control_ids)
        : strings(std::move(tokens)), pre("qwen2"), pattern(pattern_for(pre)),
          bos(-1), eos(-1), add_bos(false), add_eos(false), tekken(false), qwen35(false) {
        if (strings.empty() || strings.size() > 2000000) fail("invalid vocabulary size");
        vocab.assign(strings.begin(), strings.end());
        special.resize(vocab.size());
        for (int id : control_ids) {
            if (id < 0 || size_t(id) >= vocab.size()) fail("invalid special ID");
            special[id] = true;
        }
        for (int i = 0; i < int(vocab.size()); ++i)
            if (!vocab[i].empty() && !ids.emplace(vocab[i], i).second) fail("duplicate token");
        build_bpe(std::vector<Text>(ranks.begin(), ranks.end()));
    }

    explicit Impl(const ModelIndex& m) : mapping(m), vocab(m.strings("tokenizer.ggml.tokens")) {
        if (m.str("tokenizer.ggml.model") != "gpt2")
            fail("expected a GPT-2 byte-level BPE vocabulary");
        if (vocab.empty() || vocab.size() > 2000000) fail("invalid vocabulary size");
        const std::string arch = m.architecture();
        pre = m.str("tokenizer.ggml.pre");
        if (pre.empty()) {
            if (arch == "qwen2") pre = "qwen2";
            if (arch == "qwen35") pre = "qwen35";
        }
        pattern = pattern_for(pre);
        tekken = pre == "tekken" || pre == "pixtral" || pre == "tekken-num3";
        qwen35 = pre == "qwen35" || arch == "qwen35";
        const auto token_id = [&](Text key) {
            const auto n = m.integer(key, -1);
            if (n < -1 || n >= static_cast<int64_t>(vocab.size())) fail("bad " + std::string(key));
            return static_cast<int>(n);
        };
        bos = token_id("tokenizer.ggml.bos_token_id");
        eos = token_id("tokenizer.ggml.eos_token_id");
        add_bos = m.boolean("tokenizer.ggml.add_bos_token", tekken);
        add_eos = m.boolean("tokenizer.ggml.add_eos_token", false);
        if ((add_bos && bos < 0) || (add_eos && eos < 0))
            fail("missing requested BOS/EOS token");
        auto types = m.integers("tokenizer.ggml.token_type");
        if (!types.empty() && types.size() != vocab.size()) fail("token_type length mismatch");
        ids.reserve(vocab.size());
        special.resize(vocab.size());
        for (int i = 0; i < static_cast<int>(vocab.size()); ++i) {
            ids.try_emplace(vocab[i], i);
            const auto kind = types.empty() ? 1 : types[i];
            special[i] = kind == 3 || kind == 4 || i == bos || i == eos;
        }
        for (auto token : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "[INST]", "[/INST]",
                           "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "<think>", "</think>"}) {
            if (auto it = ids.find(token); it != ids.end()) special[it->second] = true;
        }
        for (int n : {eos, token_id("tokenizer.ggml.eot_token_id"), token_id("tokenizer.ggml.eom_token_id")})
            if (n >= 0) stops.push_back(n);
        for (auto token : {"<|im_end|>", "<|endoftext|>", "</s>"})
            if (auto it = ids.find(token); it != ids.end()) stops.push_back(it->second);
        build_bpe(tekken ? std::vector<Text>{} : m.strings("tokenizer.ggml.merges"));
    }

    void build_bpe(const std::vector<Text>& rules) {
        for (int i = 0; i < static_cast<int>(vocab.size()); ++i)
            if (special[i] && !vocab[i].empty()) controls.push_back(i);
        std::sort(controls.begin(), controls.end(), [&](int i, int j) {
            return vocab[i].size() > vocab[j].size();
        });
        bytes.fill(-1);
        for (int i = 0; i < 256; ++i) {
            byte_for.emplace(symbols[i], static_cast<unsigned char>(i));
            if (auto it = ids.find(symbols[i]); it != ids.end()) bytes[i] = it->second;
        }
        // Tekken uses the rank of the resulting token. Qwen uses an explicit
        // rank for each pair, even when two pairs spell the same token.
        if (!tekken) {
            if (rules.empty()) fail("missing BPE merges");
            merges.reserve(rules.size());
            int rank = 0;
            for (const auto rule : rules) {
                const auto split = rule.find(' ');
                if (split == Text::npos) fail("BPE merge without separator");
                const auto a = rule.substr(0, split), b = rule.substr(split + 1);
                const auto left = ids.find(a), right = ids.find(b);
                const auto both = ids.find(std::string(a).append(b));
                if (left == ids.end() || right == ids.end() || both == ids.end())
                    fail("BPE merge references missing token: " + std::string(rule));
                merges.try_emplace(pair_key(left->second, right->second), Merge{rank++, both->second});
            }
        }
    }

    void bpe(Text word, std::vector<int>& out) const {
        struct Node { int id, prev, next; };
        if (word.size() >= INT_MAX) fail("pre-token too long");
        std::vector<Node> nodes;
        nodes.reserve(word.size());
        for (unsigned char c : word) {
            const int i = static_cast<int>(nodes.size());
            if (bytes[c] < 0) fail("missing byte token " + std::to_string(c));
            nodes.push_back({bytes[c], i - 1, i + 1});
        }
        nodes.back().next = -1;
        std::priority_queue<Candidate> candidates;
        const auto consider = [&](int left) {
            if (left < 0 || nodes[left].next < 0) return;
            const int a = nodes[left].id, b = nodes[nodes[left].next].id;
            const auto key = pair_key(a, b);
            if (tekken) {
                auto it = ids.find(std::string(vocab[a]).append(vocab[b]));
                if (it != ids.end() && !special[it->second])
                    candidates.push({left, {it->second, it->second}, key});
            } else if (auto it = merges.find(key); it != merges.end()) {
                candidates.push({left, it->second, key});
            }
        };
        for (int i = 0; i < static_cast<int>(nodes.size()); ++i) consider(i);
        while (!candidates.empty()) {
            const auto best = candidates.top();
            candidates.pop();
            auto& left = nodes[best.position];
            if (left.id < 0 || left.next < 0) continue;
            auto& right = nodes[left.next];
            if (pair_key(left.id, right.id) != best.key) continue;
            left.id = best.merge.result;
            left.next = right.next;
            right.id = -1;
            if (left.next >= 0) nodes[left.next].prev = best.position;
            consider(left.prev);
            consider(best.position);
        }
        for (const auto node : nodes) if (node.id >= 0) out.push_back(node.id);
    }

    void plain(Text text, std::vector<int>& out) const {
        std::string normalized;
        if (!tekken && std::any_of(text.begin(), text.end(), [](unsigned char c) { return c >= 128; })) {
            normalized = normalized_utf8(text);
            text = normalized;
        }
        split_utf8(pattern, text, [&](Text word) { bpe(word, out); });
    }

    void marker(Text text, std::vector<int>& out) const {
        auto it = ids.find(text);
        if (it == ids.end()) fail("missing chat marker: " + std::string(text));
        out.push_back(it->second);
    }
};

Tokenizer::Tokenizer(const ModelIndex& model) : impl_(std::make_shared<Impl>(model)) {}
Tokenizer::Tokenizer(std::vector<std::string> vocab, std::vector<std::string> merges,
                     std::vector<int> control_ids)
    : impl_(std::make_shared<Impl>(std::move(vocab), merges, control_ids)) {}
size_t Tokenizer::vocab_size() const { return impl_->vocab.size(); }
int Tokenizer::bos_id() const { return impl_->bos; }
int Tokenizer::eos_id() const { return impl_->eos; }
bool Tokenizer::is_eog(int id) const {
    const auto& stops = impl_->stops;
    return std::find(stops.begin(), stops.end(), id) != stops.end();
}

std::vector<int> Tokenizer::encode(Text text, bool add_special, bool parse_special) const {
    std::vector<int> out;
    if (add_special && impl_->add_bos) out.push_back(bos_id());
    while (parse_special && !text.empty()) {
        auto next = Text::npos;
        int id = -1;
        for (int i : impl_->controls) {
            auto pos = text.find(impl_->vocab[i]);
            if (pos < next) { next = pos; id = i; }
            if (next == 0) break;
        }
        if (id < 0) break;
        impl_->plain(text.substr(0, next), out);
        out.push_back(id);
        text.remove_prefix(next + impl_->vocab[id].size());
    }
    impl_->plain(text, out);
    if (add_special && impl_->add_eos) out.push_back(eos_id());
    return out;
}

std::string Tokenizer::piece(int id, bool render_special) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_size()) fail("token ID outside vocabulary");
    auto token = impl_->vocab[id];
    if (impl_->special[id]) return render_special ? std::string(token) : std::string{};
    std::string result;
    while (!token.empty()) {
        const size_t n = static_cast<unsigned char>(token.front()) < 128 ? 1 : 2;
        auto it = impl_->byte_for.find(token.substr(0, n));
        if (it == impl_->byte_for.end()) fail("invalid byte token " + std::to_string(id));
        result += static_cast<char>(it->second);
        token.remove_prefix(n);
    }
    return result;
}

std::string Tokenizer::decode(std::span<const int> ids, bool render_special) const {
    std::string result;
    for (int id : ids) result += piece(id, render_special);
    return result;
}

std::vector<int> Tokenizer::chat(Text user, Text system, bool thinking) const {
    std::vector<int> out;
    const auto marker = [&](Text text) { impl_->marker(text, out); };
    const auto plain = [&](Text text) { impl_->plain(text, out); };
    if (impl_->tekken) {
        if (bos_id() < 0) fail("Tekken chat requires BOS");
        out.push_back(bos_id());
        if (!system.empty()) {
            marker("[SYSTEM_PROMPT]");
            plain(system);
            marker("[/SYSTEM_PROMPT]");
        }
        marker("[INST]");
        plain(user);
        marker("[/INST]");
        return out;
    }
    if (system.empty() && !impl_->qwen35)
        system = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    const auto message = [&](Text role, Text content) {
        marker("<|im_start|>");
        plain(std::string(role).append("\n").append(content));
        marker("<|im_end|>");
        plain("\n");
    };
    if (!system.empty()) message("system", system);
    message("user", user);
    marker("<|im_start|>");
    if (impl_->qwen35) {
        const auto tail = encode(thinking ? "assistant\n<think>\n" :
                                "assistant\n<think>\n\n</think>\n\n", false, true);
        out.insert(out.end(), tail.begin(), tail.end());
    } else {
        plain("assistant\n");
    }
    return out;
}

} // namespace dr
