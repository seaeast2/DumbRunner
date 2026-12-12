#pragma once
#include "ir.h"
#include <algorithm>
#include <bit>

namespace dr::compiler {
// Single-token FFN projections have a fixed K but can use padded row strides.
enum class Precision { bf16, f32 };
struct Projection {
    int rows, columns, stride;
    Precision storage=Precision::bf16, accumulator=Precision::f32;
};
struct ProjectionIR {
    Projection op;
    int tile, lanes;
    size_t sram, dma;
};

inline ProjectionIR lower_projection(Projection op,int tile,Npu npu={}) {
    if(op.columns<=0 || op.rows<=0 || op.stride<op.columns || op.columns%8 ||
       op.storage!=Precision::bf16 || op.accumulator!=Precision::f32 ||
       tile<1 || tile>npu.rows || !npu.dma_align || npu.accumulator_bits<32)
        throw std::invalid_argument("invalid BF16 projection");
    auto aligned=[&](size_t n){return (n+npu.dma_align-1)/npu.dma_align*npu.dma_align;};
    size_t weights=aligned(2ull*op.columns);
    size_t activation=aligned(4ull*op.columns), result=aligned(4ull*tile);
    size_t sram=weights*tile+activation+result;
    if(sram>npu.sram) throw std::invalid_argument("projection exceeds SRAM");
    return {op,tile,8,sram,activation+weights*op.rows+result*((size_t(op.rows)+tile-1)/tile)};
}

inline void simulate(ProjectionIR ir,const uint16_t* weights,const float* x,float* y) {
    auto [rows,k,stride,store,accum]=ir.op;
    std::vector<float> input(x,x+k),tile(ir.tile);
    std::vector<uint16_t> w(size_t(ir.tile)*k);
    for(int r=0;r<rows;r+=ir.tile) {
        int count=std::min(ir.tile,rows-r);
        for(int j=0;j<count;++j)
            std::copy_n(weights+size_t(r+j)*stride,k,w.data()+size_t(j)*k);
        std::fill(tile.begin(),tile.end(),0.f);
        for(int i=0;i<k;i+=ir.lanes) for(int j=0;j<count;++j)
            for(int l=0;l<ir.lanes;++l)
                tile[j]+=input[i+l]*std::bit_cast<float>(uint32_t(w[size_t(j)*k+i+l])<<16);
        std::copy_n(tile.data(),count,y+r);
    }
}
void generated_projection(const uint16_t* weights,const float* x,float* y,int rows,int stride);
}
