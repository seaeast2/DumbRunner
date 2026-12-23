#include "backends/cuda/kernels.h"
#include "gguf/gguf.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace dr;
using Vec = std::vector<float>;
constexpr float eps = 1e-6f;

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<typename T = float>
struct Device {
    T* ptr{};
    size_t n;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    explicit Device(size_t count) : n(count) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
        check(cudaMemset(ptr, 0, n * sizeof(T)));
    }
    explicit Device(const std::vector<T>& v) : Device(v.size()) { upload(v); }
    ~Device() { cudaFree(ptr); }
    operator T*() const { return ptr; }
    void upload(const std::vector<T>& v) {
        if (v.size() != n) throw std::runtime_error("test shape mismatch");
        check(cudaMemcpy(ptr, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

std::mt19937 rng(751);
Vec random_vector(size_t size, float amplitude = 1) {
    Vec v(size);
    std::uniform_real_distribution<float> uniform(-amplitude, amplitude);
    for (float& x : v) x = uniform(rng);
    return v;
}

void equal(const char* op, const Vec& got, const Vec& want, float tolerance = 4e-5f) {
    if (got.size() != want.size()) throw std::runtime_error("test count mismatch");
    for (size_t i = 0; i < want.size(); ++i) {
        if (std::abs(got[i] - want[i]) <= tolerance * (1 + std::abs(want[i]))) continue;
        throw std::runtime_error(std::string(op) + "[" + std::to_string(i) + "] GPU=" +
                                 std::to_string(got[i]) + ", CPU=" + std::to_string(want[i]));
    }
}

void matrix_test() {
    constexpr int n = 1280, rows = 8;
    Vec x = random_vector(n, 0.125f);
    std::fill_n(x.begin(), 32, 0.f); // Exercise a zero-scale activation block.
    Vec iq(x);
    for (int i = 0; i < n; i += 32) {
        float peak = 0;
        for (int j = 0; j < 32; ++j) peak = std::max(peak, std::abs(x[i+j]));
        if (peak == 0) continue;
        const float scale = peak / 127.f;
        for (int j = 0; j < 32; ++j)
            iq[i+j] = std::nearbyint(x[i+j] / scale) * scale;
    }
    Device<> input(x), y(rows), row(n), workspace(9*n/32);
    for (int type : {0,1,2,3,6,7,8,10,11,12,13,14,30}) {
        const GgmlType t = static_cast<GgmlType>(type);
        const size_t stride = row_bytes(t,n);
        std::vector<unsigned char> data(stride * rows);
        for (auto& b : data) b = static_cast<unsigned char>(rng());
        // Random codes with finite scales, including negative Q4_0 scales.
        const int group = type <= 1 || type == 30 ? 1 : (type >= 10 ? 256 : 32);
        const size_t width = stride / (n / group);
        for (size_t i = 0; i < data.size(); i += width) {
            if (type == 0) {
                float f = float(int(data[i]) - 128) / 512;
                std::memcpy(&data[i], &f, sizeof(float));
            } else if (type == 30) {
                data[i+1] = (i % 4) ? 0x3d : 0xbd;
            } else {
                size_t scale = i + (type == 10 ? 80 : type == 11 ? 108 : type == 14 ? 208 : 0);
                data[scale+1] = (i % 4) ? 0x15 : 0x95;
                if (type == 12 || type == 13 || type == 7 || type == 3 || type == 10)
                    data[scale+3] = 0x18;
            }
        }
        Device<unsigned char> matrix(data);
        gpu::gemv(type, matrix, input, y, rows, n);
        gpu::embedding(type, matrix, rows - 1, row, n);
        Vec expected(rows), expected_i8(rows), values(n);
        for (int r = 0; r < rows; ++r) {
            dequantize_row(t, data.data() + r * stride, values.data(), n);
            expected[r] = static_cast<float>(std::inner_product(values.begin(), values.end(), x.begin(), 0.));
            expected_i8[r] = static_cast<float>(std::inner_product(values.begin(), values.end(), iq.begin(), 0.));
        }
        std::printf("GGML type %d GEMV + embedding: ", type);
        equal("GEMV", y.read(), expected);
        equal("unpack", row.read(), values, 2e-6f);
        constexpr int pitch=n+32;
        Device<> inputs(random_vector(pitch*gpu::prefill_tile)), outputs(pitch*gpu::prefill_tile);
        for(int count : {2, gpu::prefill_tile-1, gpu::prefill_tile}) {
            gpu::gemv_batch(type,matrix,inputs,outputs,rows,n,count,pitch);
            const auto result=outputs.read();
            for(int j=0;j<count;++j) {
                gpu::gemv(type,matrix,inputs.ptr+j*pitch,y,rows,n);
                equal("batch GEMV",Vec(result.begin()+j*pitch,result.begin()+j*pitch+rows),y.read(),0.f);
            }
        }
        if (group > 1) {
            gpu::gemv_i8(type, matrix, input, y, rows, n, workspace);
            equal("DP4A", y.read(), expected_i8);
            std::printf("DP4A ");
        }
        std::puts("passed");
    }
}

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
void norm(float* x, const Vec& weight) {
    float sum = std::inner_product(x, x + weight.size(), x, 0.f);
    float inv = 1.f / std::sqrt(sum / float(weight.size()) + eps);
    for (size_t i = 0; i < weight.size(); ++i) x[i] *= weight[i] * inv;
}

void vector_test() {
    constexpr int n = 673;
    Vec a = random_vector(3*n), b = random_vector(3*n), w = random_vector(n);
    Device<> da(a), db(b), dw(w);
    gpu::rmsnorm(da,dw,da,n,eps,3);
    gpu::silu_mul(da,db,3*n);
    gpu::add(da,db,3*n);
    for (int h = 0; h < 3; ++h) norm(&a[h*n],w);
    for (int i = 0; i < n*3; ++i) a[i] = a[i] * sigmoid(a[i]) * b[i] + b[i];
    equal("vector",da.read(),a);
    a[257] = a[1024] = 42;
    da.upload(a);
    Device<int> token(1);
    gpu::argmax(da,3*n,token);
    if (token.read()[0] != 257) throw std::runtime_error("argmax tie");
}

void gdn_test() {
    constexpr int d = 128, nk = 2, nv = 4, n = (2*nk+nv)*d, width = 4;
    Vec w = random_vector(width*n), a(nv,-0.8f), dt = random_vector(nv);
    Vec gamma = random_vector(d), history(n*(width-1)), state(nv*d*d);
    Device<> dw(w), da(a), ddt(dt), dg(gamma), dh(history), ds(state), out(d*nv);
    for (int pos = 0; pos < 6; ++pos) {
        Vec qkv = random_vector(n), z = random_vector(d*nv);
        Vec alpha = random_vector(nv), beta = random_vector(nv);
        Device<> dq(qkv), dz(z), dp(alpha), db(beta);
        gpu::conv1d(dq,dw,dh,n,width);
        gpu::gdn(dq,dz,dp,db,ddt,da,dg,ds,out,nk,nv,d,eps);
        for (int i = 0; i < n; ++i) {
            float v = 0;
            for (int j = 0; j < width-1; ++j) v += w[i*width+j] * history[j*n+i];
            v += w[i*width+width-1] * qkv[i];
            for (int j = 0; j < width-2; ++j) history[j*n+i] = history[(j+1)*n+i];
            history[(width-2)*n+i] = qkv[i];
            qkv[i] = v * sigmoid(v);
        }
        equal("convolution",dq.read(),qkv);
        equal("history",dh.read(),history);
        for (int k = 0; k < 2*nk; ++k) {
            float* p = qkv.data() + k*d;
            const float inv = 1.f / std::sqrt(std::inner_product(p,p+d,p,eps));
            for (int j = 0; j < d; ++j) p[j] *= inv;
        }
        Vec expected(nv*d);
        for (int h = 0; h < nv; ++h) {
            const float* q = qkv.data() + (h%nk)*d;
            const float* k = q + nk*d;
            const float gamma_t = std::exp(a[h] * std::log1p(std::exp(alpha[h]+dt[h])));
            for (int j = 0; j < d; ++j) {
                const int index = h*d+j;
                float* s = state.data() + index*d;
                for (int i = 0; i < d; ++i) s[i] *= gamma_t;
                float diff = qkv[nk*2*d+index] - std::inner_product(s,s+d,k,0.f);
                for (int i = 0; i < d; ++i) s[i] += k[i] * diff * sigmoid(beta[h]);
                expected[index] = std::inner_product(s,s+d,q,0.f) / std::sqrt(float(d));
            }
            norm(expected.data()+h*d,gamma);
        }
        for (int i = 0; i < d*nv; ++i) expected[i] *= z[i] * sigmoid(z[i]);
        equal("recurrent state",ds.read(),state);
        equal("GatedDeltaNet",out.read(),expected);
    }
}

void attention_test(bool gated, bool fp16) {
    constexpr int d = 128, heads = 6, kv = 2, steps = 13;
    const int rot = gated ? 64 : d;
    const int stride = gated ? 2*d : d;
    float scale = 1.f / std::sqrt(float(d));
    float magnitude = gated ? 1.f : 1.15f;
    Vec freq(rot/2), qw = random_vector(d), kw = random_vector(d);
    for (int i = 0; i < rot/2; ++i) freq[i] = std::pow(10000.f,-2.f*i/rot);
    Vec keys(steps*kv*d), values(steps*kv*d);
    Device<> df(freq), dqnorm(qw), dknorm(kw), scores(steps*heads), out(heads*d);
    Device<> dk_cache(keys.size()/(fp16 ? 2 : 1)), dv_cache(dk_cache.n);
    for (int pos = 0; pos < steps; ++pos) {
        Vec q = random_vector(heads*stride), k = random_vector(kv*d), v = random_vector(kv*d);
        Device<> dq(q), dk(k), dv(v);
        gpu::attention(dq, dk, dv, out, gated ? dqnorm.ptr : nullptr, gated ? dknorm.ptr : nullptr,
            df, dk_cache, dv_cache, scores, heads, kv, d, rot, pos, eps, scale,
            gated, gated, fp16, magnitude);
        auto rotate = [&](float* a, const Vec& gamma) {
            if (gated) norm(a,gamma);
            for (int i = 0; i < rot/2; ++i) {
                const int p = gated ? i : i*2, r = gated ? i+rot/2 : p+1;
                const float x = a[p], y = a[r];
                const float c = std::cos(freq[i]*pos), s = std::sin(freq[i]*pos);
                a[p] = magnitude * (x*c - y*s);
                a[r] = magnitude * (x*s + y*c);
            }
        };
        for (int j = 0; j < kv; ++j) rotate(k.data()+j*d,kw);
        std::copy(k.begin(),k.end(), keys.begin()+pos*kv*d);
        std::copy(v.begin(),v.end(), values.begin()+pos*kv*d);
        Vec expected(heads*d);
        for (int h = 0; h < heads; ++h) {
            float* query = q.data()+h*stride;
            rotate(query,qw);
            const int j = h/(heads/kv);
            Vec score(pos+1);
            for (int i = 0; i <= pos; ++i) {
                float* key = keys.data()+(i*kv+j)*d;
                score[i] = scale * std::inner_product(query,query+d,key,0.f);
            }
            const float mx = *std::max_element(score.begin(),score.end());
            for (auto& a : score) a = std::exp(a-mx);
            const float z = std::accumulate(score.begin(),score.end(),0.f);
            for (int c = 0; c < d; ++c) {
                float x = 0;
                for (int i = 0; i <= pos; ++i) x += score[i] * values[(i*kv+j)*d+c];
                expected[h*d+c] = (x/z) * (gated ? sigmoid(query[d+c]) : 1.f);
            }
        }
        equal("RoPE query",dq.read(),q);
        equal("RoPE key",dk.read(),k);
        equal("attention",out.read(),expected,fp16 ? 0.001f : 4e-5f);
    }
}
} // namespace

int main() try {
    int current = 0;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&current));
    check(cudaGetDeviceProperties(&prop, current));
    std::printf("%s sm_%d%d\n",prop.name,prop.major,prop.minor);
    matrix_test();
    vector_test();
    attention_test(true,false);
    attention_test(true,true);
    attention_test(false,false);
    attention_test(false,true);
    gdn_test();
    check(cudaDeviceSynchronize());
    std::puts("CUDA: vectors, RoPE, grouped attention, FP16 and FP32 KV, GatedDeltaNet passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"CUDA test failed: %s\n",e.what());
    return 1;
}
