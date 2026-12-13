#pragma once
#include <cstddef>
namespace dr::tensor {
// NHWC inputs. Spatial filters are OIHW (SD); causal filters are packed
// OTHWI (Wan). With time=3 either of the two past frames may be absent.
struct Spatial {
    int width, height, channels, output, time, kernel, stride, pad;
    bool upsample, channels_last;
    int out_width() const { return upsample?width*2:(width+stride-1)/stride; }
    int out_height() const { return upsample?height*2:(height+stride-1)/stride; }
};
// One ring per causal layer and spatial region, consumed in frame order.
// The host history remains authoritative for fallback. Reset on any skipped
// frame. The ring starts empty and can only be enabled at sequence start.
class SpatialHistory {
    float* data=nullptr;
    size_t plane=0;
    unsigned next=0;
    friend bool try_spatial(const Spatial&,const float*,const float*,const float*,
                            const float*,const float*,float*,SpatialHistory*);
public:
    SpatialHistory()=default;
    SpatialHistory(const SpatialHistory&)=delete;
    SpatialHistory& operator=(const SpatialHistory&)=delete;
    ~SpatialHistory();
    size_t reserve(size_t elements,size_t budget);
    void reset();
};
bool try_spatial(const Spatial& shape,const float* x,const float* older,const float* previous,
                 const float* weights,const float* bias,float* y,SpatialHistory* history=nullptr);
}
