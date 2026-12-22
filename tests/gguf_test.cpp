#include "gguf/gguf.h"

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using namespace dr;
namespace fs = std::filesystem;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template<class Fn>
void reject(Fn fn, const char* what) {
    try { fn(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error(what);
}

struct TempFile {
    fs::path path;
    ~TempFile() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};

// Tiny test GGUF writer. All fields are little endian. The tensor itself
// starts 32 bytes beyond the aligned end of its descriptor.
struct File {
    std::vector<uint8_t> bytes;

    template<class T> void put(T n) {
        auto p = reinterpret_cast<const uint8_t*>(&n);
        bytes.insert(bytes.end(), p, p + sizeof n);
    }

    void text(std::string_view s) {
        put<uint64_t>(s.size());
        bytes.insert(bytes.end(), s.begin(), s.end());
    }

    void write(const fs::path& file) const {
        std::ofstream out(file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!out) throw std::runtime_error("cannot write test fixture");
    }

    void string(std::string_view key, std::string_view value) {
        text(key); put<uint32_t>(8); text(value);
    }

    void integer(std::string_view key, int value) {
        text(key); put<uint32_t>(5); put<int32_t>(value);
    }

    void array(std::string_view key, const std::vector<std::string>& items) {
        text(key); put<uint32_t>(9); put<uint32_t>(8); put<uint64_t>(items.size());
        for (const auto& t : items) text(t);
    }

    File(uint64_t tensors, uint64_t fields) {
        put<uint32_t>(0x46554747); put<uint32_t>(3);
        put(tensors); put(fields);
    }
};

File single(std::string_view name, int shard, int total = 2, uint64_t offset = 32, int count = 2) {
    File f(1, 4);
    f.string("general.architecture", "qwen2");
    f.integer("split.count", count);
    f.integer("split.no", shard);
    f.integer("split.tensors.count", total);
    f.text(name); f.put<uint32_t>(2); f.put<uint64_t>(32); f.put<uint64_t>(1);
    f.put<uint32_t>(2); f.put(offset);
    f.bytes.resize((f.bytes.size() + 31) / 32 * 32 + 32);
    f.put<uint16_t>(0x3800);
    f.put<uint8_t>(0xf0);
    f.bytes.insert(f.bytes.end(), 15, 0x88);
    return f;
}

void test_files(const fs::path& prefix) {
    TempFile a{prefix.string() + "-00001-of-00002.gguf"};
    TempFile b{prefix.string() + "-00002-of-00002.gguf"};
    const auto first = single("embd", 0), last = single("output", 1);
    single("embd", 0, 1, 32, 0).write(a.path);
    check(ModelIndex(a.path).tensors().size() == 1, "complete unsplit export");
    single("embd", 0, 2, 32, 0).write(a.path);
    reject([&]{ ModelIndex model(a.path); }, "incomplete unsplit export accepted");
    first.write(a.path);
    reject([&]{ ModelIndex model(a.path); }, "missing shard accepted");
    last.write(b.path);
    {
        ModelIndex model(a.path);
        check(model.tensors().size() == 2 && model.find("missing") == nullptr, "tensor index");
        check(model.architecture() == "qwen2" && model.integer("split.count") == 2, "metadata");
        check(model.file_size() == first.bytes.size() + last.bytes.size(), "combined size");
        const auto& t = model.tensor("output");
        check(t.shard == 1 && t.row_size == 18 && t.bytes == 18 && t.rows() == 1, "shard layout");
        float w[32];
        t.dequantize(0, w);
        check(w[0] == -4 && w[1] == 0 && w[16] == 3.5f && w[31] == 0, "Q4_0 order");
        check((2 * w[0] - 3 * w[16]) * 0.25f == -4.625f, "Q4_0 dot");
        reject([&]{ t.row(1); }, "bad row accepted");
        reject([&]{ model.integer("general.architecture"); }, "wrong metadata type");
    }
    reject([&]{ ModelIndex model(b.path); }, "second shard accepted as first");
    for (auto bad : {single("embd", 1), single("output", 0), single("output", 1, 3),
                     single("output", 1, 2, 1), single("output", 1, 2, UINT64_MAX - 31)}) {
        bad.write(b.path);
        reject([&]{ ModelIndex model(a.path); }, "invalid shard accepted");
    }
    auto truncated = last;
    truncated.bytes.pop_back();
    truncated.write(b.path);
    reject([&]{ ModelIndex model(a.path); }, "truncated tensor accepted");
    File malformed(0, 1);
    malformed.put<uint64_t>(UINT64_MAX);
    malformed.bytes.resize(64);
    malformed.write(a.path);
    reject([&]{ ModelIndex model(a.path); }, "bad key length accepted");
    File duplicate(0, 2);
    duplicate.integer("key", 1); duplicate.integer("key", 2);
    duplicate.write(a.path);
    reject([&]{ ModelIndex model(a.path); }, "duplicate metadata accepted");
}

void test_quant() {
    using enum GgmlType;
    check(fp16_to_float(0x3c00) == 1 && fp16_to_float(1) == 0x1p-24f, "float16");
    check(std::isinf(fp16_to_float(0xfc00)) && std::isnan(fp16_to_float(0x7e00)), "nonfinite float16");
    reject([]{ row_bytes(Q4_K, 32); }, "partial superblock accepted");
    reject([]{ row_bytes(F32, SIZE_MAX); }, "overflowing row accepted");
    uint8_t b[256]{};
    float w[256];
    b[1] = 0x3c; b[2] = 0x80; b[3] = 0x7f;
    dequantize_row(Q8_0, b, w, 32);
    check(w[0] == -128 && w[1] == 127, "Q8_0 signed");
    // K-quant group 0 has scale 3 and min 2. Group 4 has scale 17 and min 34.
    b[2] = 0; b[3] = 0x38; b[4] = 0x43; b[8] = 0x82; b[12] = 0x21;
    b[16] = 5; b[80] = 3;
    dequantize_row(Q4_K, b, w, 256);
    check(w[0] == 14 && w[128] == 34, "Q4_K scale/min");
    b[16] = 17; b[48] = 5; b[112] = 3;
    dequantize_row(Q5_K, b, w, 256);
    check(w[0] == 62 && w[128] == 306, "Q5_K high bits");
    b[0] = 0xa1; b[128] = 0x32; b[192] = 0xff; b[196] = 2; b[209] = 0x3c;
    dequantize_row(Q6_K, b, w, 256);
    check(w[0] == -1 && w[64] == 52, "Q6_K bit planes");
}

void test_tokenizer(const fs::path& prefix) {
    TempFile file{prefix.string() + ".gguf"};
    std::vector<std::string> tokens;
    // Complete GPT-2 byte vocabulary, with each byte's numeric value as its ID.
    int extra = 0;
    for (int i = 0; i < 256; ++i) {
        const int cp = i < 33 || (i > 126 && i < 161) || i == 173 ? 256 + extra++ : i;
        std::string value;
        if (cp > 127) value += static_cast<char>(0xc0 + cp / 64);
        value += static_cast<char>(cp > 127 ? 128 + cp % 64 : cp);
        tokens.push_back(value);
    }
    for (auto t : {"Hi", "i!", "12", "<s>", "</s>", "[INST]", "[/INST]", "<|im_start|>", "<|im_end|>"})
        tokens.push_back(t);

    for (std::string pre : {"qwen2", "qwen35", "tekken", "tekken-num3"}) {
        File f(0, 7);
        f.string("general.architecture", pre == "qwen35" ? "qwen35" : "qwen2");
        f.string("tokenizer.ggml.model", "gpt2");
        f.string("tokenizer.ggml.pre", pre);
        f.array("tokenizer.ggml.tokens", tokens);
        f.array("tokenizer.ggml.merges", {"i !", "H i", "1 2"});
        f.integer("tokenizer.ggml.bos_token_id", 259);
        f.integer("tokenizer.ggml.eos_token_id", 260);
        f.write(file.path);
        Tokenizer tok{ModelIndex(file.path)};
        const auto ids = tok.encode("Hi!12", false);
        const std::vector<int> expected = pre == "tekken-num3" ?
            std::vector<int>{256, 33, 258} : std::vector<int>{256, 33, 49, 50};
        check(ids == expected, "BPE punctuation or number boundaries");
        const std::string input = "Hi!  한글🙂\n  A";
        check(tok.decode(tok.encode(input)) == input, "UTF-8 and whitespace round trip");
        const std::string decomposed = "e\u0301 \u1100\u1161";
        check(tok.decode(tok.encode(decomposed)) == (pre.starts_with("tekken") ? decomposed : "é 가"),
              "model-specific Unicode normalization");
        check(tok.encode("[INST]", false, true) == std::vector<int>{261}, "parse special");
        check(tok.encode("[INST]", false, false).size() > 1, "special injection");
        check(tok.is_eog(260) && tok.is_eog(264) && !tok.is_eog(42), "end tokens");
        const auto chat = tok.chat("Hi");
        if (pre.starts_with("tekken"))
            check(chat == std::vector<int>{259, 261, 256, 262}, "Tekken chat");
        else {
            auto rendered = tok.decode(chat, true);
            check(rendered.find("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n") != std::string::npos,
                  "ChatML framing");
            const auto thinking = tok.decode(tok.chat("Hi", "", true), true);
            if (pre == "qwen35") {
                check(rendered.ends_with("<think>\n\n</think>\n\n"), "thinking off");
                check(thinking.ends_with("assistant\n<think>\n"), "thinking on");
            } else check(thinking == rendered, "unaffected chat template");
        }
    }
}
// Optional external reference mode used by verify_tokenizers.py. ASCII hex
// keeps the test independent of the console's code page and newline mode.
void verify_reference(const fs::path& fixture) {
    Tokenizer tok{ModelIndex(fixture)};
    std::string line;
    int count = 0;
    while (std::getline(std::cin, line)) {
        std::istringstream row(line);
        char mode;
        std::string hex, text;
        if (!(row >> mode >> hex) || hex.size() % 2)
            throw std::runtime_error("invalid reference input");
        for (size_t pos = 0; pos < hex.size(); pos += 2)
            text.push_back(static_cast<char>(std::stoi(hex.substr(pos, 2), nullptr, 16)));
        int id;
        std::vector<int> expected;
        while (row >> id) expected.push_back(id);
        check(row.eof() && !expected.empty(), "invalid reference token IDs");
        const auto actual = mode == 'c' ? tok.chat(text, "You are helpful.") :
                                         tok.encode(text, false, mode == 's');
        ++count;
        if (actual != expected || (mode == 'p' && tok.decode(actual) != text))
            throw std::runtime_error("tokenizer mismatch on reference case " + std::to_string(count));
    }
    check(count > 0, "no reference cases supplied");
    std::cout << count << " tokenizer reference cases passed\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--check-tokenizer") {
            verify_reference(argv[2]);
            return 0;
        }
        check(argc == 1, "expected no arguments or --check-tokenizer FILE");
        const auto name = "dr_gguf_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const auto prefix = fs::temp_directory_path() / name;
        test_files(prefix);
        test_quant();
        test_tokenizer(prefix);
        std::cout << "GGUF tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
