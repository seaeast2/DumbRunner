#pragma once
namespace dr::tensor {
// NHWC inputs. Spatial filters are OIHW (SD); causal filters are packed
// OTHWI (Wan). With time=3 either of the two past frames may be absent.
struct Spatial {
    int width, height, channels, output, time, kernel, stride, pad;
    bool upsample, channels_last;
    int out_width() const { return upsample?width*2:(width+stride-1)/stride; }
    int out_height() const { return upsample?height*2:(height+stride-1)/stride; }
};
bool try_spatial(const Spatial& shape,const float* x,const float* older,const float* previous,
                 const float* weights,const float* bias,float* y);
}
