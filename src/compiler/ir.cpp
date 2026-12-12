#include "compiler/ir.h"
#include "gguf/gguf.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace dr::compiler {
namespace {

int weight(Format fmt, const uint8_t* data, int i) {
    if (fmt == Format::Q8) return static_cast<int8_t>(data[i]);
    const unsigned packed = data[i % 16];
    return int((packed >> (4 * (i / 16))) & 15) - 8;
}

float scale(const uint8_t* data) {
    uint16_t bits;
    std::memcpy(&bits, data, sizeof bits);
    return fp16_to_float(bits);
}

// K4/K5 have a per-group minimum. K6 uses a second signed scale for
// the upper sixteen lanes. Each activation group has its own f32 scale.
float k_dot(Format f, const uint8_t* p, int g, const cpu::ActI8x32& act) {
    int dot = 0, extra = 0;
    if (f == Format::K6) {
        for (int i = 0; i < 32; ++i) {
            const int j = 32 * g + i;
            const int lo = (p[j / 128 * 64 + j % 64] >> (j / 64 % 2 * 4)) & 15;
            const int hi = (p[128 + j / 128 * 32 + i] >> (g % 4 * 2)) & 3;
            (i < 16 ? dot : extra) += (lo + hi * 16 - 32) * act.q[i];
        }
        const float d = scale(p + 208);
        return (d * int8_t(p[192 + 2 * g]) * float(dot) +
                d * int8_t(p[193 + 2 * g]) * float(extra)) * act.d;
    }
    const auto* q = p + (f == Format::K5 ? 48 : 16) + g / 2 * 32;
    for (int i = 0; i < 32; ++i) {
        int value = (q[i] >> (g % 2 * 4)) & 15;
        if (f == Format::K5) value += ((p[16 + i] >> g) & 1) * 16;
        dot += value * act.q[i];
        extra += act.q[i];
    }
    const auto* s = p + 4;
    const int d = g < 4 ? s[g] & 63 : (s[g + 4] & 15) + (s[g - 4] >> 6) * 16;
    const int m = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) + (s[g] >> 6) * 16;
    return (scale(p) * float(d) * float(dot) - scale(p + 2) * float(m) * float(extra)) * act.d;
}

} // namespace

void interpret(LoopIR ir, const uint8_t* weights, const cpu::ActI8x32* x, float* y) {
    const auto op = ir.op;
    for (int t = 0; t < op.tokens; ++t) {
        for (size_t m = 0; m < size_t(op.rows); m += ir.row_tile) {
            for (size_t r = m; r < std::min<size_t>(m + ir.row_tile, op.rows); ++r) {
                float acc = 0;
                for (int b = 0; b < ir.blocks; ++b) {
                    const auto* w = weights + (r * ir.blocks + b) * ir.bytes;
                    if (is_k(op.weights)) {
                        const auto* input = x + (size_t(t) * ir.blocks + b) * 8;
                        for (int g = 0; g < 8; ++g)
                            acc += k_dot(op.weights, w, g, input[g]);
                        continue;
                    }
                    const auto& act = x[size_t(t) * ir.blocks + b];
                    int32_t dot = 0;
                    for (int i = 0; i < 32; i += ir.lanes)
                        for (int l = 0; l < ir.lanes; ++l)
                            dot += weight(op.weights, w + 2, i + l) * act.q[i + l];
                    acc += (scale(w) * act.d) * float(dot);
                }
                y[size_t(t) * op.rows + r] = acc;
            }
        }
    }
}

Npu read_device(std::istream& in) {
    Npu device;
    std::set<std::string> seen;
    auto trim = [](std::string text) {
        auto start = text.find_first_not_of(" \t\r");
        if (start == std::string::npos) return std::string{};
        auto stop = text.find_last_not_of(" \t\r");
        return text.substr(start, stop - start + 1);
    };
    for (std::string line; std::getline(in, line); ) {
        line = trim(line.substr(0, line.find_first_of(";#")));
        if (line.empty()) continue;
        const auto sep = line.find('=');
        if (sep == std::string::npos) throw std::invalid_argument("NPU: expected key=value");
        const auto key = trim(line.substr(0, sep));
        const auto value = trim(line.substr(sep + 1));
        int v = 0;
        const auto end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, v);
        if (v <= 0 || result.ec != std::errc{} || result.ptr != end || !seen.insert(key).second)
            throw std::invalid_argument("NPU: invalid or duplicate setting " + key);
        if (key == "tokens") device.tokens = v;
        else if (key == "rows") device.rows = v;
        else if (key == "lanes") device.lanes = v;
        else if (key == "sram") device.sram = v;
        else if (key == "dma_align") device.dma_align = v;
        else if (key == "accumulator_bits") device.accumulator_bits = v;
        else throw std::invalid_argument("NPU: unknown setting " + key);
    }
    if (in.bad()) throw std::runtime_error("NPU: failed to read device settings");
    return device;
}

Program compile_npu(QLinear op, Npu device) {
    if (is_k(op.weights)) throw std::invalid_argument("NPU supports Q8_0 and Q4_0 only");
    auto ir = lower(op, device.rows, device.lanes);
    if (device.accumulator_bits != 32 || device.tokens <= 0 ||
        device.tokens > 4096 || device.rows > 4096 || !device.dma_align ||
        device.dma_align > 65536 || (device.dma_align & (device.dma_align - 1)))
        throw std::invalid_argument("unsupported NPU geometry, alignment or accumulator");

    const auto aligned = [&](size_t bytes) {
        return (bytes + device.dma_align - 1) & ~(device.dma_align - 1);
    };
    // Local SRAM layout uses 32 unpacked signed weights and one f32 scale
    // per row, even when the input DMA fetches packed 4-bit weights.
    const size_t T = device.tokens, M = device.rows;
    const auto scratch = aligned(M * 32) + aligned(T * 32) +
                         aligned(M * 4) + aligned(T * 4) +
                         aligned(T * M * 4) + aligned(T * M * 4);
    if (scratch > device.sram) throw std::invalid_argument("NPU tile exceeds SRAM");
    Program p{ir, device, scratch, 0, {}};
    // Model one gather DMA for each tensor tile. Padding is billed in the
    // simulated traffic only. Never read past the end of the host buffers.
    for (int t = 0; t < op.tokens; ) {
        const int nt = std::min(device.tokens, op.tokens - t);
        for (int m = 0; m < op.rows; ) {
            const int nr = std::min(device.rows, op.rows - m);
            for (int b = 0; b < ir.blocks; ++b) {
                p.code.push_back({Op::LoadTile, t, m, b, 0});
                p.dma_bytes += aligned(nr * ir.bytes) + aligned(nt * sizeof(cpu::ActI8x32));
                for (int lane = 0; lane < 32; lane += ir.lanes)
                    p.code.push_back({Op::MatMulI8, t, m, b, lane});
                p.code.push_back({Op::ScaleAccumulate, t, m, b, 0});
            }
            p.code.push_back({Op::StoreTile, t, m, 0, 0});
            p.dma_bytes += aligned(nt * nr * 4);
            m += nr;
        }
        t += nt;
    }
    return p;
}

void simulate(const Program& p, const uint8_t* weights, const cpu::ActI8x32* x, float* y) {
    const int T = p.device.tokens, M = p.device.rows, B = p.ir.blocks;
    const auto op = p.ir.op;
    std::vector<int8_t> w(M * 32), a(T * 32);
    std::vector<float> dw(M), dx(T), accum(T * M);
    std::vector<int32_t> dot(T * M);
    for (const auto& cmd : p.code) {
        const int nt = std::min(T, op.tokens - cmd.t);
        const int nr = std::min(M, op.rows - cmd.m);
        switch (cmd.op) {
        case Op::LoadTile:
            std::fill(dot.begin(), dot.end(), 0);
            if (!cmd.block) std::fill(accum.begin(), accum.end(), 0.0f);
            for (int m = 0; m < nr; ++m) {
                const auto* src = weights + (size_t(cmd.m + m) * B + cmd.block) * p.ir.bytes;
                dw[m] = scale(src);
                for (int i = 0; i < 32; ++i)
                    w[32 * m + i] = int8_t(weight(op.weights, src + 2, i));
            }
            for (int t = 0; t < nt; ++t) {
                const auto& act = x[size_t(cmd.t + t) * B + cmd.block];
                dx[t] = act.d;
                std::copy_n(act.q, 32, a.data() + 32 * t);
            }
            break;
        case Op::MatMulI8:
            for (int t = 0; t < nt; ++t)
                for (int m = 0; m < nr; ++m)
                    for (int i = cmd.lane; i < cmd.lane + p.ir.lanes; ++i)
                        dot[t * M + m] += w[m * 32 + i] * a[t * 32 + i];
            break;
        case Op::ScaleAccumulate:
            for (int t = 0; t < nt; ++t)
                for (int m = 0; m < nr; ++m)
                    accum[t * M + m] += (dw[m] * dx[t]) * float(dot[t * M + m]);
            break;
        case Op::StoreTile:
            for (int t = 0; t < nt; ++t)
                std::copy_n(accum.data() + t * M, nr, y + size_t(cmd.t + t) * op.rows + cmd.m);
            break;
        }
    }
}

} // namespace dr::compiler

namespace dr::cpu {

std::string npu_test(const std::string& config_path) {
    // Both dimensions cross a partial tile, K crosses multiple scale boundaries.
    constexpr int M = 67, T = 19, K = 96;
    const compiler::QLinear op{compiler::Format::Q8, M, K, T};
    const auto ir = compiler::lower(op);
    std::vector<uint8_t> w(M * ir.blocks * ir.bytes);
    std::vector<ActI8x32> x(T * ir.blocks);
    for (int b = 0; b < M * ir.blocks; ++b) {
        auto* p = w.data() + b * ir.bytes;
        p[1] = uint8_t(0x20 + b % 13);
        for (int i = 0; i < 32; ++i) p[2 + i] = uint8_t(i * 13 + b * 11);
    }
    for (int b = 0; b < T * ir.blocks; ++b) {
        x[b].d = float(1 + b % 5) / 256;
        for (int i = 0; i < 32; ++i) x[b].q[i] = int8_t((i * 7 + b * 13) % 255 - 127);
    }
    compiler::Npu device;
    if (!config_path.empty()) {
        const auto path = std::u8string(config_path.begin(), config_path.end());
        std::ifstream in{std::filesystem::path(path)};
        if (!in) throw std::invalid_argument("cannot open NPU settings: " + config_path);
        device = compiler::read_device(in);
    }
    const auto program = compiler::compile_npu(op, device);
    std::vector<float> ref(T * M), y(T * M);
    compiler::interpret(ir, w.data(), x.data(), ref.data());
    compiler::simulate(program, w.data(), x.data(), y.data());
    if (ref != y) throw std::runtime_error("NPU interpreter comparison failed");
    std::ostringstream out;
    out << R"({"backend":"npu-simulator","passed":true,"tokens":)" << T
        << R"(,"rows":)" << M << R"(,"columns":)" << K
        << R"(,"tile_tokens":)" << device.tokens << R"(,"tile_rows":)" << device.rows
        << R"(,"lanes":)" << device.lanes << R"(,"dma_align":)" << device.dma_align
        << R"(,"sram_limit":)" << device.sram
        << R"(,"sram_bytes":)" << program.sram_bytes
        << R"(,"dma_bytes":)" << program.dma_bytes
        << R"(,"instructions":)" << program.code.size() << '}';
    return out.str();
}

} // namespace dr::cpu
