#include "backends/cpu/cpu.h"
#include "compiler/ir.h"
#include "gguf/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

using namespace dr;
using namespace dr::cpu;

namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template<class Fn> void rejects(Fn f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid input accepted");
}

void activations() {
    float x[64]{127, -127, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f};
    ActI8x32 a[2]{};
    quantize(x, 64, a);
    int8_t expected[]{127, -127, 0, 0, 2, -2, 2, -2};
    check(a[0].d == 1 && std::equal(expected, expected + 8, a[0].q), "round-to-even");
    check(a[1].d == 0, "zero scale");
    for (auto v : a[1].q) check(!v, "zero block");
    rejects([&] { quantize(x, 63, a); });
    x[1] = std::numeric_limits<float>::infinity();
    rejects([&] { quantize(x, 64, a); });
}

void known_dots() {
    uint8_t q4[18]{0, 0x38, 0xf0};
    std::fill(q4 + 3, q4 + 18, uint8_t{0x88});
    ActI8x32 x{0.25f, {2}};
    x.q[16] = -3;
    uint8_t q8[34]{0, 0x38, 2, 252};
    float a[32]{3, 1}, result = 0;
    for (auto m : {Mode::Scalar, Mode::Avx2, Mode::Generated, Mode::Interpreter, Mode::Npu}) {
        if (supports(m, 2, true)) {
            gemv(2, q4, nullptr, &result, 1, 32, m, &x);
            check(result == -4.625f, "signed Q4_0 nibble test");
        }
        if (supports(m, 8, false)) {
            gemv(8, q8, a, &result, 1, 32, m);
            check(result == 1, "Q8_0 f32 example");
        }
    }
    for (auto& v : x.q) v = -127;
    std::fill(q8 + 2, q8 + 34, uint8_t{128});
    for (auto m : {Mode::Scalar, Mode::Avx2, Mode::Generated, Mode::Interpreter, Mode::Npu}) {
        if (!supports(m, 8, true)) continue;
        gemv(8, q8, nullptr, &result, 1, 32, m, &x);
        check(result == 32 * 128 * 127 / 8, "signed pair overflow");
    }
    rejects([&] { gemv(8, q8, a, &result, 1, 31, Mode::Scalar); });
    rejects([&] { gemv(8, q8, a, &result, 1, 32, Mode::Generated); });
    rejects([&] { gemv(8, q8, a, &result, 1, 32, Mode::Generated, &x, 3); });
    rejects([&] { bench(8, q8, 1, 32, "generated", false, true); });
    const auto fallback = bench(8, q8, 1, 32, "generated", false, false);
    check(fallback.find("fallback_reason") != std::string::npos, "fallback hidden");
    check(!bench(8, q8, 1, 32, "scalar,interpreter,npu", true, true).empty(), "empty bench");
}

void differential(GgmlType type, int n, bool i8) {
    constexpr int M = 7;
    const auto bytes = row_bytes(type, n);
    // Offset by one so all paths must handle unaligned rows.
    std::vector<uint8_t> buffer(M * bytes + 1);
    auto* w = buffer.data() + 1;
    std::mt19937 rng(1739);
    for (size_t i = 0; i < M * bytes; ++i) w[i] = uint8_t(rng());
    const bool simple = type == GgmlType::Q4_0 || type == GgmlType::Q8_0;
    const bool dense = type == GgmlType::F32 || type == GgmlType::F16 || type == GgmlType::BF16;
    const auto step = row_bytes(type, dense ? 1 : (simple ? 32 : 256));
    for (size_t pos = 0; pos < M * bytes; pos += step) {
        uint8_t* p = w + pos;
        if (type == GgmlType::F32) {
            const float f = float(int(rng() % 31) - 15) / 32;
            std::memcpy(p, &f, 4);
        } else if (type == GgmlType::BF16) {
            p[1] = 0x3d;
        } else {
            const int offset = type == GgmlType::Q6_K ? 209 : 1;
            p[offset] = uint8_t((rng() & 1 ? 0x90 : 0x10) + rng() % 4);
            if (type == GgmlType::Q4_K || type == GgmlType::Q5_K) p[3] = 0x17;
        }
    }
    std::vector<float> x(n), ref(M), y(M + 2, 777.0f);
    for (float& f : x) f = float(int(rng() % 2001) - 1000) / 1024;
    std::vector<ActI8x32> q(n / 32);
    if (i8) quantize(x.data(), n, q.data());
    auto run = [&](Mode mode, int tile, float* out) {
        gemv(int(type), w, x.data(), out, M, n, mode, i8 ? q.data() : nullptr, tile);
    };
    run(Mode::Scalar, 1, ref.data());
    for (Mode mode : {Mode::Avx2, Mode::Generated, Mode::Interpreter, Mode::Npu}) {
        if (!supports(mode, int(type), i8)) continue;
        for (int tile : {1, 2, 4}) {
            run(mode, tile, y.data() + 1);
            check(y.front() == 777 && y.back() == 777, "row tail clobber");
            for (int m = 0; m < M; ++m) {
                const float atol = simple && i8 ? 0 : 1e-5f + 1e-4f * std::abs(ref[m]);
                if (!(std::abs(y[1 + m] - ref[m]) <= atol)) {
                    std::cerr << type_name(type) << " mode=" << int(mode) << " i8=" << i8
                              << " row=" << m << " ref=" << ref[m] << " result=" << y[1 + m] << '\n';
                    throw std::runtime_error("kernel mismatch");
                }
            }
        }
    }
}

void npu() {
    using namespace dr::compiler;
    QLinear op{Format::Q8, 16, 32, 16};
    auto p = compile_npu(op);
    check(p.code.size() == 5 && p.dma_bytes == 2176 && p.sram_bytes == 3200, "NPU memory layout");
    check(p.code[1].op == Op::MatMulI8 && p.code[2].lane == 16 &&
          p.code[3].op == Op::ScaleAccumulate, "NPU scale order");
    Npu device;
    device.sram = 3199;
    rejects([&] { compile_npu(op, device); });
    device.sram = 3200;
    device.lanes = 8;
    check(compile_npu(op, device).code.size() == 7, "NPU lane tile");
    device.dma_align = 3;
    rejects([&] { compile_npu(op, device); });
    rejects([] { lower({Format::Q8, 1, 31}); });
    std::istringstream config("# small NPU\ntokens=8\nrows = 4\nlanes=8\nsram=2048\n");
    auto small = compile_npu(op, read_device(config));
    check(small.code.size() == 56 && small.sram_bytes <= 2048, "NPU settings");
    std::istringstream invalid("tokens = 16\ntokens=2\n");
    rejects([&] { read_device(invalid); });
    std::cout << npu_test() << '\n';
}
} // namespace

int main() {
    try {
        activations();
        known_dots();
        for (auto type : {GgmlType::F32, GgmlType::F16, GgmlType::BF16,
                          GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_K,
                          GgmlType::Q5_K, GgmlType::Q6_K}) {
            differential(type, 512, false);
            differential(type, 512, true);
        }
        differential(GgmlType::F16, 19, false);
        differential(GgmlType::F32, 3, false);
        differential(GgmlType::Q8_0, 96, true);
        npu();
        std::cout << "CPU, compiler and NPU checks passed. AVX2 tested: " << has_avx2() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
