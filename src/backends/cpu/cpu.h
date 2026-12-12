#pragma once

#include <cstdint>
#include <string>

namespace dr::cpu {

enum class Mode { Scalar, Avx2, Generated, Interpreter, Npu };

struct Features {
    bool avx2;
    bool fma;
    bool f16c;
};

Features features();
bool has_avx2();
bool supports(Mode mode, int type, bool i8);

// Runtime activation format. Unlike a GGUF Q8_0 block, the scale is float.
struct ActI8x32 {
    float d;
    int8_t q[32];
};

void quantize(const float* x, int n, ActI8x32* out);

// Caller owns contiguous row range and disjoint output. Pass the same
// quantized activation to every worker for an integer dot product.
void gemv(int type, const void* weights, const float* x, float* y, int rows,
          int n, Mode mode, const ActI8x32* q = nullptr, int tile = 4);

std::string bench(int type, const void* weights, int rows, int n,
                  const std::string& compare, bool i8, bool strict,
                  int repeats = 5, int tile = 4);
std::string npu_test(const std::string& config_path = {});

} // namespace dr::cpu
