#pragma once

#include "backends/cpu/cpu.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

// Only include this header from AVX2 translation units.
namespace dr::cpu::detail {

inline float half(const uint8_t* p) {
    uint16_t bits;
    std::memcpy(&bits, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

inline __m128i load16(const void* p) {
    return _mm_loadu_si128(static_cast<const __m128i*>(p));
}

inline int sum32(__m256i a) {
    __m128i v = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_srli_si128(v, 4)));
}

inline __m256i load32(const void* p) {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

inline __m256i bits(__m256i v, int shift, char mask) {
    return _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(shift)),
                            _mm256_set1_epi8(mask));
}

// Shared layout primitive for the hand-written float kernel and generated
// integer kernels. Data lanes are signed; minima are subtracted after scaling.
struct Group {
    __m256i w;
    float lo_scale, hi_scale, minimum;
};

template<int Type>
inline Group k_group(const uint8_t* p, int g) {
    static_assert(Type == 12 || Type == 13 || Type == 14);
    if constexpr (Type == 14) {
        const auto lo = load32(p + (g / 4) * 64 + (g % 2) * 32);
        const auto hi = load32(p + 128 + (g / 4) * 32);
        auto w = _mm256_or_si256(bits(lo, (g & 2) * 2, 15),
                                _mm256_slli_epi16(bits(hi, (g % 4) * 2, 3), 4));
        w = _mm256_sub_epi8(w, _mm256_set1_epi8(32));
        const float d = half(p + 208);
        return {w, d * int8_t(p[192 + 2 * g]), d * int8_t(p[193 + 2 * g]), 0};
    } else {
        const auto* s = p + 4;
        const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        const int offset = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        const float d = half(p) * float(scale);
        const auto lo = load32(p + (Type == 13 ? 48 : 16) + (g / 2) * 32);
        auto w = bits(lo, (g % 2) * 4, 15);
        if constexpr (Type == 13) {
            const auto high = bits(load32(p + 16), g, 1);
            w = _mm256_or_si256(w, _mm256_slli_epi16(high, 4));
        }
        return {w, d, d, half(p + 2) * float(offset)};
    }
}

void generated(int type, const uint8_t* w, const ActI8x32* x, float* y,
               int rows, int n, int tile);
void avx2(int type, const uint8_t* w, const float* x, float* y,
          int rows, int n, const ActI8x32* q, size_t stride);

} // namespace dr::cpu::detail
