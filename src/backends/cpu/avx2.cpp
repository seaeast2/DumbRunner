#include "backends/cpu/detail.h"
#include "gguf/gguf.h"

namespace dr::cpu::detail {
namespace {

inline __m256 signed8(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}

inline __m256 input(const float* x, const ActI8x32* q, int i) {
    if (!q) return _mm256_loadu_ps(x + i);
    const auto& a = q[i / 32];
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(a.q + i % 32));
    return _mm256_mul_ps(_mm256_set1_ps(a.d), signed8(bytes));
}

inline float sum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

inline __m256i q4_unpack(const uint8_t* data) {
    // The high nibble represents lane i+16, not i+1.
    const auto p = load16(data);
    return _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p),
                            _mm256_set1_epi8(15));
}

template<bool Q4>
float integer_dot(const uint8_t* p, const ActI8x32* x, int n) {
    float sum = 0.f;
    for (int b = 0; b < n / 32; ++b, p += Q4 ? 18 : 34) {
        const auto* a = x[b].q;
        __m256i pairs;
        if constexpr (Q4) {
            const auto q = load32(a);
            // Both products fit i16. Apply the zero-point correction once.
            auto dot = _mm256_maddubs_epi16(q4_unpack(p + 2), q);
            auto bias = _mm256_maddubs_epi16(_mm256_set1_epi8(8), q);
            pairs = _mm256_madd_epi16(_mm256_sub_epi16(dot, bias), _mm256_set1_epi16(1));
        } else {
            const auto lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(load16(p + 2)),
                                              _mm256_cvtepi8_epi16(load16(a)));
            const auto hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(load16(p + 18)),
                                              _mm256_cvtepi8_epi16(load16(a + 16)));
            pairs = _mm256_add_epi32(lo, hi);
        }
        sum += (half(p) * x[b].d) * float(sum32(pairs));
    }
    return sum;
}

// Decode 16 weights and accumulate their two products into the row reduction.
inline __m256 accumulate16(__m256 sum, __m128i w, float scale, float minimum,
                           const float* x, const ActI8x32* q, int offset) {
    const auto d = _mm256_set1_ps(scale);
    const auto bias = _mm256_set1_ps(minimum);
    auto lo = _mm256_sub_ps(_mm256_mul_ps(d, signed8(w)), bias);
    auto hi = _mm256_sub_ps(_mm256_mul_ps(d, signed8(_mm_srli_si128(w, 8))), bias);
    sum = _mm256_fmadd_ps(lo, input(x, q, offset), sum);
    return _mm256_fmadd_ps(hi, input(x, q, offset + 8), sum);
}

template<bool Q4>
float simple_dot(const uint8_t* p, const float* x, int n) {
    auto a = _mm256_setzero_ps(), b = a;
    for (int i = 0; i < n; i += 32, p += Q4 ? 18 : 34) {
        const float d = half(p);
        const auto w = Q4 ? _mm256_sub_epi8(q4_unpack(p + 2), _mm256_set1_epi8(8))
                          : load32(p + 2);
        a = accumulate16(a, _mm256_castsi256_si128(w), d, 0, x, nullptr, i);
        b = accumulate16(b, _mm256_extracti128_si256(w, 1), d, 0, x, nullptr, i + 16);
    }
    return sum8(_mm256_add_ps(a, b));
}

template<GgmlType Type>
float k_dot(const uint8_t* p, const float* x, const ActI8x32* q, int n) {
    constexpr bool q5 = Type == GgmlType::Q5_K, q6 = Type == GgmlType::Q6_K;
    constexpr int bytes = q6 ? 210 : (q5 ? 176 : 144);
    auto a = _mm256_setzero_ps(), b = a;
    for (int i = 0; i < n; i += 256, p += bytes) {
        for (int g = 0; g < 8; ++g) {
            const auto [w, lo_scale, hi_scale, minimum] = k_group<int(Type)>(p, g);
            const int k = i + g * 32;
            a = accumulate16(a, _mm256_castsi256_si128(w), lo_scale, minimum, x, q, k);
            b = accumulate16(b, _mm256_extracti128_si256(w, 1), hi_scale, minimum, x, q, k + 16);
        }
    }
    return sum8(_mm256_add_ps(a, b));
}

float dense_dot(GgmlType t, const uint8_t* p, const float* x, const ActI8x32* q, int n) {
    auto sum = _mm256_setzero_ps();
    int k = 0;
    for (; k <= n - 8; k += 8) {
        __m256 w;
        if (t == GgmlType::F32) {
            w = _mm256_castsi256_ps(load32(p));
            p += 32;
        } else {
            auto u = load16(p);
            w = t == GgmlType::F16 ? _mm256_cvtph_ps(u) :
                _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u), 16));
            p += 16;
        }
        sum = _mm256_fmadd_ps(w, input(x, q, k), sum);
    }
    float result = sum8(sum);
    if (k != n) {
        // Quantized activations require n%32 == 0, so only f32 x has tails.
        float tail[8];
        dequantize_row(t, p, tail, n - k);
        for (int j = k; j < n; ++j) result += x[j] * tail[j - k];
    }
    return result;
}

} // namespace

void avx2(int type, const uint8_t* w, const float* x, float* y,
          int rows, int n, const ActI8x32* q, size_t stride) {
    for (int i = 0; i < rows; ++i, w += stride) {
        switch (GgmlType(type)) {
        case GgmlType::Q8_0:
            y[i] = q ? integer_dot<false>(w, q, n) : simple_dot<false>(w, x, n);
            break;
        case GgmlType::Q4_0:
            y[i] = q ? integer_dot<true>(w, q, n) : simple_dot<true>(w, x, n);
            break;
        case GgmlType::Q4_K: y[i] = k_dot<GgmlType::Q4_K>(w, x, q, n); break;
        case GgmlType::Q5_K: y[i] = k_dot<GgmlType::Q5_K>(w, x, q, n); break;
        case GgmlType::Q6_K: y[i] = k_dot<GgmlType::Q6_K>(w, x, q, n); break;
        default: y[i] = dense_dot(GgmlType(type), w, x, q, n); break;
        }
    }
}

} // namespace dr::cpu::detail
