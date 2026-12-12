#include "internal.h"
#include <windows.h>
#include <fstream>
#include <algorithm>

namespace dr::gen::sd {
namespace {
std::string utf8(std::wstring_view text) {
    std::string out(text.size() * 4, '\0');
    int written = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), int(text.size()),
                                      out.data(), int(out.size()), nullptr, nullptr);
    if (!written) throw std::invalid_argument("CLIP invalid Unicode");
    out.resize(written);
    return out;
}

std::vector<std::string> words(std::string_view text) {
    if (text.empty()) return {};
    if (text.size() > 65536) throw std::invalid_argument("CLIP input limit");
    std::wstring wide(text.size(), L' ');
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), int(text.size()),
                                wide.data(), int(wide.size()));
    if (!n) throw std::invalid_argument("CLIP invalid UTF-8");
    std::wstring lower(n * 2, L' ');
    n = LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, wide.data(), n,
                      lower.data(), int(lower.size()), nullptr, nullptr, 0);
    if (!n) throw std::runtime_error("CLIP lowercasing failed");
    lower.resize(n);
    std::vector<WORD> types(n);
    if (!GetStringTypeW(CT_CTYPE1, lower.data(), n, types.data()))
        throw std::runtime_error("CLIP character classification failed");
    auto kind = [&](size_t i) {
        if (types[i] & C1_SPACE) return 0;
        if (types[i] & C1_DIGIT) return 1;
        if (types[i] & C1_ALPHA) return 2;
        return 3;
    };
    // CLIP splits numbers one digit at a time and merges punctuation runs.
    std::vector<std::string> result;
    std::wstring_view input(lower);
    for (size_t i = 0; i < input.size();) {
        const int type = kind(i);
        if (type == 0) { ++i; continue; }
        size_t count = 0;
        if (type == 3)
            for (std::wstring_view token : {L"'s", L"'t", L"'re", L"'ve", L"'m", L"'ll", L"'d",
                                            L"<|startoftext|>", L"<|endoftext|>"})
                if (input.substr(i).starts_with(token)) { count = token.size(); break; }
        if (!count) {
            count = 1;
            if (type != 1)
                while (i + count < input.size() && kind(i + count) == type) ++count;
        }
        result.emplace_back(utf8(input.substr(i, count)));
        i += count;
    }
    return result;
}

std::array<std::string, 256> byte_alphabet() {
    std::array<std::string, 256> alphabet;
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        wchar_t c = wchar_t(visible ? b : extra++);
        alphabet[b] = utf8({&c, 1});
    }
    return alphabet;
}
} // namespace

Tokenizer::Tokenizer(const Path& dir) {
    const auto settings = Json::parse(std::ifstream(dir / "tokenizer_config.json"));
    if (settings.at("tokenizer_class") != "CLIPTokenizer" || settings.at("model_max_length") != 77 ||
        settings.at("pad_token") != "<|endoftext|>" || settings.at("do_lower_case") != true)
        throw std::runtime_error("expected CLIP tokenizer");
    const auto vocab = Json::parse(std::ifstream(dir / "vocab.json", std::ios::binary));
    std::array<bool, 49408> seen{};
    for (const auto& [piece, value] : vocab.items()) {
        if (!value.is_number_unsigned() || value >= seen.size() || seen[value.get<size_t>()])
            throw std::runtime_error("invalid CLIP vocabulary");
        seen[value.get<size_t>()] = true;
        vocabulary.emplace(piece, value.get<int>());
    }
    std::ifstream merges(dir / "merges.txt");
    std::string line;
    std::getline(merges, line);
    while (std::getline(merges, line)) {
        if (line.empty()) continue;
        if (!ranks.emplace(line, int(ranks.size())).second)
            throw std::runtime_error("duplicate CLIP merge");
    }
    if (ranks.size() != 48894 || vocabulary.size() != seen.size() ||
        vocabulary.at("<|startoftext|>") != 49406 || vocabulary.at("<|endoftext|>") != 49407)
        throw std::runtime_error("invalid SD1.5 tokenizer files");
}

Tokens Tokenizer::encode(std::string_view text) const {
    static const auto alphabet = byte_alphabet();
    Tokens out;
    out.ids.fill(49407);
    out.ids[0] = 49406;
    size_t next = 1;
    auto append = [&](const std::string& symbol) {
        if (next < out.ids.size() - 1) out.ids[next++] = vocabulary.at(symbol);
        else ++out.truncated;
    };
    for (const auto& word : words(text)) {
        if (word == "<|startoftext|>" || word == "<|endoftext|>") {
            append(word);
            continue;
        }
        std::vector<std::string> pieces;
        for (unsigned char b : word) pieces.push_back(alphabet[b]);
        pieces.back() += "</w>";
        // Merge every non-overlapping occurrence of the lowest-ranked pair.
        while (pieces.size() > 1) {
            int rank = INT_MAX;
            size_t best = 0;
            for (size_t i = 1; i < pieces.size(); ++i) {
                auto it = ranks.find(pieces[i - 1] + " " + pieces[i]);
                if (it != ranks.end() && it->second < rank) {
                    rank = it->second;
                    best = i;
                }
            }
            if (!best) break;
            const auto left = pieces[best - 1], right = pieces[best];
            size_t dst = 0;
            for (size_t i = 0; i < pieces.size(); ++i) {
                if (pieces[i] == left && i + 1 < pieces.size() && pieces[i + 1] == right) {
                    pieces[dst] = left + right;
                    ++i;
                } else if (dst != i) pieces[dst] = std::move(pieces[i]);
                ++dst;
            }
            pieces.resize(dst);
        }
        for (const auto& symbol : pieces) append(symbol);
    }
    return out;
}
} // namespace dr::gen::sd
