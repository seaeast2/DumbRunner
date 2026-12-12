#include "projection.h"
#include <fstream>

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    // Shape of Qwen3-TTS Talker's gate and up projections.
    auto ir=dr::compiler::lower_projection({6144,2048,2048},4);
    std::ofstream out(argv[1]);
    out<<"#include <immintrin.h>\n#include <cstdint>\nnamespace dr::compiler {\n"
       <<"void generated_projection(const uint16_t* w,const float* x,float* y,int rows,int stride) {\n"
       <<"  for(int r=0;r<rows;r+="<<ir.tile<<") {\n";
    for(int j=0;j<ir.tile;++j)
        out<<"    __m256 a"<<j<<"=_mm256_setzero_ps();\n";
    out<<"    for(int k=0;k<"<<ir.op.columns<<";k+="<<ir.lanes<<") {\n"
       <<"      auto v=_mm256_loadu_ps(x+k);\n";
    for(int j=0;j<ir.tile;++j)
        out<<"      if(r+"<<j<<"<rows) {\n"
           <<"        auto p=reinterpret_cast<const __m128i*>(w+size_t(r+"<<j<<")*stride+k);\n"
           <<"        auto b=_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(p)),16);\n"
           <<"        a"<<j<<"=_mm256_fmadd_ps(v,_mm256_castsi256_ps(b),a"<<j<<");\n      }\n";
    out<<"    }\n";
    for(int j=0;j<ir.tile;++j)
        out<<"    if(r+"<<j<<"<rows) {\n"
           <<"      auto s=_mm_add_ps(_mm256_castps256_ps128(a"<<j<<"),_mm256_extractf128_ps(a"<<j<<",1));\n"
           <<"      s=_mm_hadd_ps(s,s); y[r+"<<j<<"]=_mm_cvtss_f32(_mm_hadd_ps(s,s));\n    }\n";
    out<<"  }\n}\n}\n";
    out.close();
    return out?0:1;
}
