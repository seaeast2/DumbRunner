#pragma once
#include "pipeline.h"

namespace dr::gen::sky::vae_tiles {
// Experimental decoder. Tile dimensions, overlap and Shape are latent units.
// The regular inference path continues to decode at full spatial resolution.
struct Tile {
    int x,y,width,height;
};
std::vector<Tile> split(Shape shape,int edge,int overlap);

class Frame {
    int width,height,fade;
    Vec values,weights;
public:
    Frame(Shape shape,int overlap);
    void accumulate(Tile tile,std::span<const uint8_t> rgb);
    Pixels finish() const;
    size_t bytes() const {return (values.capacity()+weights.capacity())*sizeof(float);}
};

Json decode(const Path& root,Shape shape,Data latent,int edge,int overlap,
            const EmitFrame& emit,Progress& progress,size_t history_budget=0);
}
