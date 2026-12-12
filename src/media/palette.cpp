#include "palette.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace dr::media {
namespace {
// Coarse display names for RGB samples, not semantic labels for objects.
std::string hue(int r,int g,int b) {
    int low=std::min({r,g,b}), high=std::max({r,g,b});
    float delta=float(high-low);
    if(high<32) return "검정색";
    if(delta<16 || delta<high*.14f) return low>224?"흰색":"회색";
    float h=60.f*(high==r?(g-b)/delta:high==g?2.f+(b-r)/delta:4.f+(r-g)/delta);
    if(h<0) h+=360;
    if(h>=345 || h<15) return low>120?"분홍색":"빨간색";
    if(h<42) return high<165?"갈색":"주황색";
    if(h<70) return "노란색";
    if(h<95) return "연두색";
    if(h<165) return "녹색";
    if(h<195) return "청록색";
    if(h<255) return "파란색";
    if(h<295) return "보라색";
    return "분홍색";
}
}
std::vector<Swatch> palette(const Frame& f) {
    if(f.width<=0 || f.height<=0 || f.rgb.size()!=size_t(f.width)*f.height*3)
        throw std::invalid_argument("invalid RGB frame");
    struct Bin { int count=0,edge=0,r=0,g=0,b=0; };
    std::vector<Bin> bins(4096);
    int total=0,border=0;
    int step=std::max(1,std::max(f.width,f.height)/256);
    for(int y=0;y<f.height;y+=step) for(int x=0;x<f.width;x+=step) {
        auto p=f.rgb.data()+3*(size_t(y)*f.width+x);
        auto& bucket=bins[(p[0]>>4)*256+(p[1]>>4)*16+(p[2]>>4)];
        ++bucket.count;
        ++total;
        if(x==0 || y==0 || x+step>=f.width || y+step>=f.height) { ++border; ++bucket.edge; }
        bucket.r+=p[0]; bucket.g+=p[1]; bucket.b+=p[2];
    }
    std::partial_sort(bins.begin(),bins.begin()+4,bins.end(),[](const Bin& a,const Bin& b){
        return a.count>b.count;
    });
    std::vector<Swatch> samples;
    for(int i=0;i<4;++i) {
        auto& bin=bins[i];
        if(bin.count*10<total) break;
        int r=bin.r/bin.count,g=bin.g/bin.count,b=bin.b/bin.count;
        std::ostringstream code;
        code<<'#'<<std::setfill('0')<<std::hex<<std::setw(2)<<r<<std::setw(2)<<g<<std::setw(2)<<b;
        samples.push_back({code.str(),hue(r,g,b),int(std::round(100.*bin.count/total)),bin.edge*5>=border*4});
    }
    return samples;
}
}
