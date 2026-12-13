#include "ops.h"
#include <algorithm>
#include <immintrin.h>

namespace dr::tensor {
namespace {
float hsum(__m256 x) {
    auto v=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    v=_mm_hadd_ps(v,v);
    return _mm_cvtss_f32(_mm_hadd_ps(v,v));
}
// Store eight consecutive input columns from eight output rows in the
// 16-column panel. Every store writes a half row, not a strided scalar.
void transpose8(const __m256* x,float* out) {
    __m256 pairs[8],quad[8];
    for(int i=0;i<8;i+=2) {
        pairs[i]=_mm256_unpacklo_ps(x[i],x[i+1]);
        pairs[i+1]=_mm256_unpackhi_ps(x[i],x[i+1]);
    }
    for(int i=0;i<8;i+=4) {
        quad[i]=_mm256_shuffle_ps(pairs[i],pairs[i+2],0x44);
        quad[i+1]=_mm256_shuffle_ps(pairs[i],pairs[i+2],0xee);
        quad[i+2]=_mm256_shuffle_ps(pairs[i+1],pairs[i+3],0x44);
        quad[i+3]=_mm256_shuffle_ps(pairs[i+1],pairs[i+3],0xee);
    }
    for(int i=0;i<4;++i) {
        _mm256_storeu_ps(out+i*16,_mm256_permute2f128_ps(quad[i],quad[i+4],0x20));
        _mm256_storeu_ps(out+(i+4)*16,_mm256_permute2f128_ps(quad[i],quad[i+4],0x31));
    }
}
}
void linear_bf16_avx(const float* x,const std::byte* w,const float* bias,float* y,
                     int rows,int in,int out,int begin,int end) {
    for(int j=begin;j<end;++j) {
        auto a=_mm256_setzero_ps(), b=a, c=a;
        const auto* row=w+size_t(j)*in*2;
        for(int k=0;k<in;k+=8) {
            auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(row+size_t(k)*2));
            auto weight=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw),16));
            a=_mm256_fmadd_ps(_mm256_loadu_ps(x+k),weight,a);
            if(rows>1) b=_mm256_fmadd_ps(_mm256_loadu_ps(x+in+k),weight,b);
            if(rows>2) c=_mm256_fmadd_ps(_mm256_loadu_ps(x+2ull*in+k),weight,c);
        }
        float offset=bias?bias[j]:0;
        y[j]=hsum(a)+offset;
        if(rows>1) y[size_t(out)+j]=hsum(b)+offset;
        if(rows>2) y[2ull*out+j]=hsum(c)+offset;
    }
}
// Use a 4 x 16 register tile. Packing one narrow panel of W also keeps the
// decoder's one-row case free of a full transposed weight copy.
void linear_avx(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out,int begin,int end,
                bool last_single) {
    int col=begin;
    int packed=rows-int(last_single);
    if(packed>=4) {
        std::vector<float> panel(size_t(in)*16);
        for(;col+16<=end;col+=16) {
            if(last_single) {
                // Preserve the one-row GEMV reduction order for the empty
                // condition. Consume each mapped weight while packing it for
                // the other rows, so we never revisit a cold weight matrix.
                auto src=x+size_t(packed)*in;
                __m256 acc[16]{};
                int k=0;
                for(;k+8<=in;k+=8) {
                    auto input=_mm256_loadu_ps(src+k);
                    for(int j:{0,8}) {
                        __m256 v[8];
                        for(int r=0;r<8;++r) {
                            v[r]=_mm256_loadu_ps(w+size_t(col+j+r)*in+k);
                            acc[j+r]=_mm256_fmadd_ps(input,v[r],acc[j+r]);
                        }
                        transpose8(v,panel.data()+size_t(k)*16+j);
                    }
                }
                for(int j=0;j<16;++j) {
                    auto weight=w+size_t(col+j)*in;
                    float sum=hsum(acc[j])+(bias?bias[col+j]:0);
                    for(int l=k;l<in;++l) {
                        panel[size_t(l)*16+j]=weight[l];
                        sum+=src[l]*weight[l];
                    }
                    y[size_t(packed)*out+col+j]=sum;
                }
            } else for(int k=0;k<in;++k)
                for(int j=0;j<16;++j) panel[size_t(k)*16+j]=w[size_t(col+j)*in+k];
            auto b0=bias?_mm256_loadu_ps(bias+col):_mm256_setzero_ps();
            auto b1=bias?_mm256_loadu_ps(bias+col+8):_mm256_setzero_ps();
            for(int r=0;r<packed;r+=4) {
                int last=std::min(4,packed-r);
                auto a=b0,b=b1,c=b0,d=b1,e=b0,f=b1,g=b0,h=b1;
                auto src=x+size_t(r)*in;
                const float* p=panel.data();
                for(int k=0;k<in;++k,p+=16) {
                    auto lo=_mm256_loadu_ps(p),hi=_mm256_loadu_ps(p+8);
                    auto t=_mm256_broadcast_ss(src+k);
                    a=_mm256_fmadd_ps(t,lo,a); b=_mm256_fmadd_ps(t,hi,b);
                    if(last>=2) {
                        t=_mm256_broadcast_ss(src+in+k);
                        c=_mm256_fmadd_ps(t,lo,c); d=_mm256_fmadd_ps(t,hi,d);
                    }
                    if(last>=3) {
                        t=_mm256_broadcast_ss(src+2*in+k);
                        e=_mm256_fmadd_ps(t,lo,e); f=_mm256_fmadd_ps(t,hi,f);
                    }
                    if(last==4) {
                        t=_mm256_broadcast_ss(src+3*in+k);
                        g=_mm256_fmadd_ps(t,lo,g); h=_mm256_fmadd_ps(t,hi,h);
                    }
                }
                auto dst=y+size_t(r)*out+col;
                _mm256_storeu_ps(dst,a); _mm256_storeu_ps(dst+8,b);
                if(last>=2){dst+=out; _mm256_storeu_ps(dst,c); _mm256_storeu_ps(dst+8,d);}
                if(last>=3){dst+=out; _mm256_storeu_ps(dst,e); _mm256_storeu_ps(dst+8,f);}
                if(last==4){dst+=out; _mm256_storeu_ps(dst,g); _mm256_storeu_ps(dst+8,h);}
            }
        }
    }
    for(;col<end;++col) for(int r=0;r<rows;++r) {
        auto src=x+size_t(r)*in,weight=w+size_t(col)*in;
        __m256 z=_mm256_setzero_ps();
        int i=0;
        for(;i+8<=in;i+=8) z=_mm256_fmadd_ps(_mm256_loadu_ps(src+i),_mm256_loadu_ps(weight+i),z);
        float val=hsum(z)+(bias?bias[col]:0);
        for(;i<in;++i) val+=src[i]*weight[i];
        y[size_t(r)*out+col]=val;
    }
}
void attention_avx(const float* q,const float* k,const float* v,float* y,int,int nk,int heads,int dim,float scale,int a,int b) {
    int stride=heads*dim;
    std::vector<float> p(nk);
    for(int s=a;s<b;++s) {
        auto src=q+size_t(s)*dim;
        auto dst=y+size_t(s)*dim;
        int h=s%heads*dim;
        for(int j=0;j<nk;++j) {
            auto key=k+size_t(j)*stride+h;
            __m256 sum=_mm256_setzero_ps();
            for(int d=0;d<dim;d+=8) sum=_mm256_fmadd_ps(_mm256_loadu_ps(src+d),_mm256_loadu_ps(key+d),sum);
            p[j]=hsum(sum)*scale;
        }
        softmax(p.data(),nk);
        std::fill_n(dst,dim,0.f);
        for(int j=0;j<nk;++j) {
            auto value=v+size_t(j)*stride+h;
            auto z=_mm256_set1_ps(p[j]);
            for(int d=0;d<dim;d+=8)
                _mm256_storeu_ps(dst+d,_mm256_fmadd_ps(z,_mm256_loadu_ps(value+d),_mm256_loadu_ps(dst+d)));
        }
    }
}
}
