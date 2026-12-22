#include "backends/cpu/cpu.h"
#include "compiler/ir.h"
#include "gguf/gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace dr::cpu {

namespace detail {
void generated(int type, const uint8_t* w, const ActI8x32* x, float* y,
               int rows, int n, int tile);
void avx2(int type, const uint8_t* w, const float* x, float* y,
          int rows, int n, const ActI8x32* q, size_t stride);
}

Features features() {
    static const Features result = [] {
#ifndef _MSC_VER
        return Features{bool(__builtin_cpu_supports("avx2")), bool(__builtin_cpu_supports("fma")),
                        bool(__builtin_cpu_supports("f16c"))};
#else
        int r[4];
        __cpuid(r, 0);
        const int max_leaf = r[0];
        if (max_leaf < 1) return Features{};
        __cpuidex(r, 1, 0);
        constexpr int required = (1 << 27) | (1 << 28); // OSXSAVE, AVX
        if ((r[2] & required) != required || (_xgetbv(0) & 6) != 6)
            return Features{};
        Features f{false, (r[2] & (1 << 12)) != 0, (r[2] & (1 << 29)) != 0};
        if (max_leaf >= 7) {
            __cpuidex(r, 7, 0);
            f.avx2 = (r[1] & (1 << 5)) != 0;
        }
        return f;
#endif
    }();
    return result;
}

bool has_avx2() {
    const auto f = features();
    return f.avx2 && f.f16c && f.fma;
}

namespace {

bool simple(GgmlType t) {
    return t == GgmlType::Q8_0 || t == GgmlType::Q4_0;
}

// Keep signed integer accumulation independent from the compiler's IR.
float integer_dot(GgmlType type, const uint8_t* p, const ActI8x32* x, int blocks) {
    float sum = 0;
    for (int b = 0; b < blocks; ++b) {
        uint16_t scale;
        std::memcpy(&scale, p, 2);
        int32_t dot = 0;
        if (type == GgmlType::Q8_0) {
            for (int i = 0; i < 32; ++i)
                dot += int8_t(p[2 + i]) * x[b].q[i];
            p += 34;
        } else {
            for (int i = 0; i < 16; ++i) {
                dot += ((p[2 + i] & 15) - 8) * x[b].q[i];
                dot += ((p[2 + i] >> 4) - 8) * x[b].q[i + 16];
            }
            p += 18;
        }
        sum += (fp16_to_float(scale) * x[b].d) * float(dot);
    }
    return sum;
}

void scalar(GgmlType type, const uint8_t* w, const float* x, float* y,
            int rows, int n, const ActI8x32* q, size_t stride) {
    if (q && simple(type)) {
        for (int r = 0; r < rows; ++r)
            y[r] = integer_dot(type, w + r * stride, q, n / 32);
        return;
    }
    float block[256];
    const size_t step = row_bytes(type, 256);
    for (int r = 0; r < rows; ++r) {
        float sum = 0;
        for (int i = 0; i < n; ) {
            int len = std::min(256, n - i);
            dequantize_row(type, w + r * stride + (i / 256) * step, block, len);
            for (int j = 0; j < len; ++j) {
                const int k = i + j;
                const float a = q ? q[k / 32].d * q[k / 32].q[k % 32] : x[k];
                sum += block[j] * a;
            }
            i += len;
        }
        y[r] = sum;
    }
}

Mode parse(const std::string& name) {
    if (name == "scalar") return Mode::Scalar;
    if (name == "avx2") return Mode::Avx2;
    if (name == "generated") return Mode::Generated;
    if (name == "interpreter" || name == "ir") return Mode::Interpreter;
    if (name == "npu") return Mode::Npu;
    throw std::invalid_argument("unknown kernel: " + name);
}

} // namespace

bool supports(Mode mode, int type, bool i8) {
    auto t = GgmlType(type);
    if (mode == Mode::Npu) return simple(t) && i8;
    if (mode == Mode::Generated || mode == Mode::Interpreter)
        return (simple(t) || compiler::is_k(compiler::Format(type))) && i8 &&
               (mode != Mode::Generated || has_avx2());
    if (mode != Mode::Scalar && (mode != Mode::Avx2 || !has_avx2())) return false;
    switch (t) {
    case GgmlType::F32: case GgmlType::F16: case GgmlType::BF16:
    case GgmlType::Q4_0: case GgmlType::Q8_0:
    case GgmlType::Q4_K: case GgmlType::Q5_K: case GgmlType::Q6_K:
        return true;
    case GgmlType::Q4_1: case GgmlType::Q5_0: case GgmlType::Q5_1:
    case GgmlType::Q2_K: case GgmlType::Q3_K:
        return mode == Mode::Scalar;
    default:
        return false;
    }
}

void quantize(const float* x, int n, ActI8x32* out) {
    if (!x || !out || n <= 0 || n % 32)
        throw std::invalid_argument("ActI8x32 needs complete 32-element blocks");
    for (int b = 0; b < n / 32; ++b) {
        float peak = 0;
        for (int i = 0; i < 32; ++i) {
            const float v = x[b * 32 + i];
            if (!std::isfinite(v)) throw std::domain_error("non-finite activation");
            peak = std::max(peak, std::abs(v));
        }
        auto& dst = out[b];
        dst.d = peak / 127.0f;
        if (dst.d == 0) {
            std::fill_n(dst.q, 32, int8_t{0});
            continue;
        }
        for (int i = 0; i < 32; ++i) {
            // Explicit nearest-even tie rule, independent of nearbyint's rounding mode.
            float v = std::clamp(x[b * 32 + i] / dst.d, -127.0f, 127.0f);
            int base = int(v);
            float fraction = std::abs(v - float(base));
            if (fraction > 0.5f || (fraction == 0.5f && (base & 1)))
                base += v < 0 ? -1 : 1;
            dst.q[i] = int8_t(base);
        }
    }
}

void gemv(int type, const void* weights, const float* x, float* y,
          int rows, int n, Mode mode, const ActI8x32* q, int tile) {
    if (rows == 0) return;
    if (!weights || (!x && !q) || !y || rows < 0 || n <= 0 || (q && n % 32))
        throw std::invalid_argument("invalid matrix, vector or activation shape");
    if (!supports(mode, type, q != nullptr))
        throw std::invalid_argument("unsupported kernel, CPU ISA or activation type");
    const auto t = GgmlType(type);
    const auto stride = row_bytes(t, n);
    if (stride > std::numeric_limits<size_t>::max() / rows)
        throw std::overflow_error("matrix size overflow");
    const auto* w = static_cast<const uint8_t*>(weights);
    switch (mode) {
    case Mode::Scalar:
        return scalar(t, w, x, y, rows, n, q, stride);
    case Mode::Avx2:
        return detail::avx2(type, w, x, y, rows, n, q, stride);
    case Mode::Generated:
        if (tile != 1 && tile != 2 && tile != 4)
            throw std::invalid_argument("generated kernel row tile must be 1, 2 or 4");
        return detail::generated(type, w, q, y, rows, n, tile);
    case Mode::Interpreter:
    case Mode::Npu:
        const compiler::QLinear op{compiler::Format(type), rows, n};
        if (mode == Mode::Interpreter)
            return compiler::interpret(compiler::lower(op, tile), w, q, y);
        return compiler::simulate(compiler::compile_npu(op), w, q, y);
    }
}

std::string bench(int type, const void* weights, int rows, int n,
                  const std::string& compare, bool i8, bool strict, int repeats, int tile) {
    if (rows <= 0 || n <= 0 || repeats <= 0 || compare.empty() || (i8 && n % 32))
        throw std::invalid_argument("invalid benchmark parameters");
    const auto bytes = row_bytes(GgmlType(type), n) * rows;
    std::vector<float> x(n), ref(rows), y(rows);
    uint32_t seed = 0xc0ffee;
    for (auto& v : x) {
        seed = seed * 1664525u + 1013904223u;
        v = float(int(seed >> 16) - 32768) / 32768;
    }
    std::vector<ActI8x32> act(i8 ? n / 32 : 0);
    if (i8) quantize(x.data(), n, act.data());
    auto run = [&](Mode m, float* out) {
        gemv(type, weights, x.data(), out, rows, n, m, i8 ? act.data() : nullptr, tile);
    };
    run(Mode::Scalar, ref.data());
    std::ostringstream json;
    json << R"({"weight":")" << type_name(GgmlType(type)) << R"(","rows":)" << rows
         << R"(,"columns":)" << n << R"(,"activation":")" << (i8 ? "i8x32" : "f32")
         << R"(","threads":1,"tile":)" << tile << R"(,"repeats":)" << repeats
         << R"(,"activation_precomputed":)" << (i8 ? "true" : "false") << R"(,"results":[)";
    std::istringstream modes(compare);
    std::string name;
    bool first = true;
    while (std::getline(modes, name, ',')) {
        Mode mode = parse(name);
        const bool fallback = !supports(mode, type, i8);
        if (fallback && strict)
            throw std::runtime_error(name + " unavailable for CPU, weight or activation format");
        if (fallback) mode = Mode::Scalar;
        run(mode, y.data());
        run(mode, y.data());
        float maximum = 0;
        double mean = 0;
        for (int i = 0; i < rows; ++i) {
            const float diff = std::abs(y[i] - ref[i]);
            if (!std::isfinite(diff) || diff > 1e-5f + 1e-4f * std::abs(ref[i]))
                throw std::runtime_error(name + " differs from scalar at row " + std::to_string(i));
            maximum = std::max(maximum, diff);
            mean += diff;
        }
        using Clock = std::chrono::steady_clock;
        std::vector<double> times(repeats);
        for (double& ms : times) {
            auto begin = Clock::now();
            run(mode, y.data());
            ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        }
        std::sort(times.begin(), times.end());
        const auto median = (times[repeats / 2] + times[(repeats - 1) / 2]) * 0.5;
        const auto p95 = times[size_t(std::ceil(0.95 * repeats)) - 1];
        if (!first) json << ',';
        first = false;
        json << R"({"requested":")" << name << R"(","actual":")" << (fallback ? "scalar" : name)
             << R"(","max_abs_error":)" << maximum << R"(,"mean_abs_error":)" << mean / rows
             << R"(,"median_ms":)" << median << R"(,"p95_ms":)" << p95
             << R"(,"weight_GiB_s":)" << (median > 0 ? double(bytes) * 1000 / median / 1073741824 : 0);
        if (fallback) json << R"(,"fallback_reason":"weight, activation or ISA unsupported")";
        if (mode == Mode::Generated) json << R"(,"ir":"QLinear.v1","lanes":16)";
        json << '}';
    }
    json << "]}";
    return json.str();
}

} // namespace dr::cpu
