#include "compiler/projection.h"
#include "tensor/ops.h"
#include <cmath>
#include <chrono>
#include <iostream>

int main() try {
    using namespace dr;
    constexpr int m=6144,k=2048;
    auto ir=compiler::lower_projection({m,k,k},4);
    auto npu=compiler::Npu{};
    npu.sram=ir.sram-1;
    try {
        compiler::lower_projection(ir.op,4,npu);
        return 2;
    } catch(const std::invalid_argument&) {}
    std::vector<uint16_t> w(m*k);
    std::vector<float> x(k),ref(m),y(m);
    for(int i=0;i<k;++i) x[i]=float(i%37-18)/32;
    for(int i=0;i<m*k;++i) w[i]=uint16_t(std::bit_cast<uint32_t>(float(i%71-35)/1024)>>16);
    auto run=[&](const char* name,auto fn) {
        std::fill(y.begin(),y.end(),NAN);
        auto t=std::chrono::steady_clock::now();
        fn();
        auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        for(int j=0;j<m;++j)
            if(!(std::abs(y[j]-ref[j])<=1e-5f+1e-4f*std::abs(ref[j]))) throw std::runtime_error(name);
        std::cout<<name<<" ms="<<ms<<"\n";
    };
    auto project=[&](tensor::Device d) {
        tensor::configure(d,1);
        tensor::linear_bf16(x.data(),reinterpret_cast<const std::byte*>(w.data()),nullptr,y.data(),1,k,m);
    };
    run("scalar",[&]{project(tensor::Device::Scalar);ref=y;});
    if(cpu::has_avx2() && cpu::features().fma) {
        run("avx2",[&]{project(tensor::Device::Cpu);});
        run("generated",[&]{compiler::generated_projection(w.data(),x.data(),y.data(),m,k);});
    }
    run("simulator",[&]{compiler::simulate(ir,w.data(),x.data(),y.data());});
    std::cout<<"sram="<<ir.sram<<" dma="<<ir.dma<<"\n";
#ifdef DR_CUDA
    run("cuda_with_transfer",[&]{project(tensor::Device::Cuda);});
#endif
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
