#pragma once

#include "backends/cpu/cpu.h"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <stdexcept>
#include <vector>

namespace dr::compiler {

// QLinear: signed i32 dots per scale group, f32 scaling and accumulation.
// Tags match GGML. K-quants store 8 activation groups per packed block.
enum class Format { Q8 = 8, Q4 = 2, K4 = 12, K5 = 13, K6 = 14 };
constexpr bool is_k(Format f) {
    return f == Format::K4 || f == Format::K5 || f == Format::K6;
}
struct QLinear {
    Format weights;
    int rows;
    int columns;
    int tokens = 1;
};

struct LoopIR {
    QLinear op;
    int blocks;
    int bytes;
    int row_tile;
    int lanes;
};

inline LoopIR lower(QLinear op, int row_tile = 1, int lanes = 1) {
    const int width = is_k(op.weights) ? 256 : 32;
    if (op.columns <= 0 || op.rows <= 0 || op.tokens <= 0 || op.columns % width)
        throw std::invalid_argument("invalid QLinear shape or partial weight block");
    if (row_tile < 1 || lanes <= 0 || 32 % lanes)
        throw std::invalid_argument("invalid QLinear tile");
    int bytes;
    switch (op.weights) {
    case Format::Q8: bytes = 34; break;
    case Format::Q4: bytes = 18; break;
    case Format::K4: bytes = 144; break;
    case Format::K5: bytes = 176; break;
    case Format::K6: bytes = 210; break;
    default: throw std::invalid_argument("invalid weight format");
    }
    return {op, op.columns / width, bytes, row_tile, lanes};
}

void interpret(LoopIR ir, const uint8_t* weights, const cpu::ActI8x32* x, float* y);

enum class Op { LoadTile, MatMulI8, ScaleAccumulate, StoreTile };
struct Instruction {
    Op op;
    int t, m, block, lane;
};

struct Npu {
    int tokens = 16;
    int rows = 16;
    int lanes = 16;
    size_t sram = 256 * 1024;
    size_t dma_align = 64;
    int accumulator_bits = 32;
};

Npu read_device(std::istream& in);

struct Program {
    LoopIR ir;
    Npu device;
    size_t sram_bytes;
    uint64_t dma_bytes;
    std::vector<Instruction> code;
};

Program compile_npu(QLinear op, Npu device = {});
void simulate(const Program& program, const uint8_t* weights, const cpu::ActI8x32* x, float* y);

} // namespace dr::compiler
