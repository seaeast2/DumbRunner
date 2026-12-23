#include "kernels.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

namespace dr::gpu {
namespace {

using Byte = unsigned char;
constexpr int block = 256;
constexpr int warps = 4;
constexpr unsigned active = 0xffffffffu;

void checked() {
    const auto result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("GPU kernel launch: ") + cudaGetErrorString(result));
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(active, x, d);
    return x;
}

template<bool Max = false>
__device__ __forceinline__ float reduce(float x) {
    // All threads receive the result. The trailing barrier lets subsequent
    // reductions reuse the same shared storage regardless of warp scheduling.
    __shared__ float partial[32];
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        const float v = __shfl_xor_sync(active, x, d);
        x = Max ? fmaxf(x, v) : x + v;
    }
    if (lane == 0) partial[threadIdx.x / 32] = x;
    __syncthreads();
    x = lane < blockDim.x / 32 ? partial[lane] : (Max ? -CUDART_INF_F : 0.f);
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        const float v = __shfl_xor_sync(active, x, d);
        x = Max ? fmaxf(x, v) : x + v;
    }
    __syncthreads();
    return x;
}

__device__ __forceinline__ float fp16(const Byte* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

// Row and block dimensions are validated on the host. Decoders only issue
// naturally aligned accesses, including 18-byte Q4_0 and 210-byte Q6_K blocks.
template<int T> constexpr int group = T == 0 || T == 1 || T == 30 ? 1 : (T >= 10 ? 256 : 32);
template<int T> constexpr int bytes = T == 0 ? 4 : T == 1 || T == 30 ? 2 :
    T == 2 ? 18 : T == 3 ? 20 : T == 6 ? 22 : T == 7 ? 24 : T == 8 ? 34 :
    T == 10 ? 84 : T == 11 ? 110 : T == 12 ? 144 : T == 13 ? 176 : 210;

struct Coefficient {
    int code;
    float scale;
    float offset;
};

// A common decoder for FP32 GEMV, embedding, and quantized dot products.
// A run of four consecutive codes always has a shared scale and offset.
template<int T>
__device__ __forceinline__ Coefficient unpack_code(const Byte* b, int i) {
    if constexpr (T == 8) {
        return {reinterpret_cast<const signed char*>(b)[2 + i], fp16(b), 0.f};
    } else if constexpr (T < 8) {
        constexpr int payload = bytes<T> - 16;
        int quant = (b[payload + (i & 15)] >> ((i >> 4) * 4)) & 15;
        if constexpr (T == 6 || T == 7)
            quant |= ((b[payload - 4 + i / 8] >> (i & 7)) & 1) << 4;
        if constexpr (T == 2 || T == 6)
            return {quant - (T == 2 ? 8 : 16), fp16(b), 0.f};
        return {quant, fp16(b), fp16(b + 2)};
    } else if constexpr (T == 12 || T == 13) {
        const int lane = i & 31;
        const int sub = i / 32;
        const Byte* s = b + 4;
        const int ds = sub < 4 ? (s[sub] & 63) :
            ((s[sub + 4] & 15) | ((s[sub - 4] >> 6) << 4));
        const int dm = sub < 4 ? (s[sub + 4] & 63) :
            ((s[sub + 4] >> 4) | ((s[sub] >> 6) << 4));
        int q = (b[bytes<T> - 128 + 32 * (sub / 2) + lane] >> (4 * (sub & 1))) & 15;
        if constexpr (T == 13) q |= ((b[16 + lane] >> sub) & 1) << 4;
        return {q, fp16(b) * ds, -fp16(b + 2) * dm};
    } else {
        const int lane = i & 31;
        const int sub = i / 32;
        const int j = i / 16;
        const int pair = (sub / 4) * 32 + lane;
        const int shift = 2 * (sub & 3);
        if constexpr (T == 10) {
            const int q = (b[16 + pair] >> shift) & 3;
            return {q, fp16(b + 80) * (b[j] & 15), -fp16(b + 82) * (b[j] >> 4)};
        } else if constexpr (T == 11) {
            const int q = ((b[32 + pair] >> shift) & 3) - (((b[lane] >> sub) & 1) ? 0 : 4);
            const int lo = (b[96 + (j & 7)] >> (4 * (j >> 3))) & 15;
            const int hi = (b[104 + (j & 3)] >> (2 * (j >> 2))) & 3;
            return {q, fp16(b + 108) * (lo + (hi << 4) - 32), 0.f};
        } else {
            const int low_index = (sub / 4) * 64 + (sub & 1) * 32 + lane;
            const int lo = (b[low_index] >> ((sub & 2) * 2)) & 15;
            const int hi = (b[128 + pair] >> shift) & 3;
            const int sc = reinterpret_cast<const signed char*>(b)[192 + j];
            return {lo + (hi << 4) - 32, fp16(b + 208) * sc, 0.f};
        }
    }
}

template<int T>
__device__ __forceinline__ float decode(const Byte* b, int i) {
    if constexpr (T == 0) {
        return *reinterpret_cast<const float*>(b);
    } else if constexpr (T == 1) {
        return fp16(b);
    } else if constexpr (T == 30) {
        return __uint_as_float(unsigned(*reinterpret_cast<const unsigned short*>(b)) << 16);
    } else {
        const auto v = unpack_code<T>(b, i);
        return v.scale * v.code + v.offset;
    }
}

__global__ void pack_activations(const float* x, float* scales, signed char* codes) {
    const int i = blockIdx.x * 32 + threadIdx.x;
    float peak = fabsf(x[i]);
    #pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(active, peak, d));
    const float scale = peak / 127.f;
    const int q = scale == 0 ? 0 : __float2int_rn(x[i] / scale);
    codes[i] = static_cast<signed char>(max(-127, min(127, q)));
    if (!threadIdx.x) scales[blockIdx.x] = scale;
}

template<int T>
__global__ void matvec_i8(const Byte* matrix, const float* scales, const int* packed_x,
                          float* y, int n) {
    const Byte* row = matrix + size_t(blockIdx.x) * (n / group<T>) * bytes<T>;
    float sum = 0;
    for (int p = threadIdx.x; p < n / 4; p += blockDim.x) {
        const Byte* b = row + (4 * p / group<T>) * bytes<T>;
        const int i = 4 * p % group<T>;
        const auto d = unpack_code<T>(b, i);
        unsigned packed = unsigned(d.code) & 255;
        #pragma unroll
        for (int j = 1; j < 4; ++j)
            packed |= (unsigned(unpack_code<T>(b, i + j).code) & 255) << (8 * j);
        const int a = packed_x[p];
        const float v = d.scale * __dp4a(int(packed), a, 0) + d.offset * __dp4a(0x01010101, a, 0);
        sum += scales[p / 8] * v;
    }
    sum = reduce(sum);
    if (!threadIdx.x) y[blockIdx.x] = sum;
}

template<int T, int Batch>
__global__ void matvec(const Byte* matrix, const float* __restrict__ x, float* y, int n,
                       int count, int stride) {
    const int row = blockIdx.x;
    const Byte* w = matrix + size_t(row) * (n / group<T>) * bytes<T>;
    float sums[Batch] = {};
    // Decode each quantized weight once for all tokens in this tile.
    auto accumulate = [&](int i, float value) {
        #pragma unroll
        for (int j = 0; j < Batch; ++j)
            sums[j] = fmaf(value, x[min(j, count - 1) * stride + i], sums[j]);
    };
    if constexpr (group<T> == 256) {
        int lane = threadIdx.x & 31;
        for (int b = threadIdx.x / 32; b < n / 256; b += warps) {
            const Byte* data = w + b * bytes<T>;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = j * 32 + lane;
                accumulate(256 * b + i, decode<T>(data, i));
            }
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            accumulate(i, decode<T>(w + i / group<T> * bytes<T>, i % group<T>));
    }
    if constexpr (Batch == 1) {
        const float sum = reduce(sums[0]);
        if (!threadIdx.x) y[row] = sum;
    } else {
        // Reduce every token with the same tree as GEMV, sharing a barrier.
        __shared__ float partial[Batch][warps];
        const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
        #pragma unroll
        for (int j = 0; j < Batch; ++j) {
            float sum = warp_sum(sums[j]);
            if (!lane) partial[j][warp] = sum;
        }
        __syncthreads();
        for (int j = warp; j < count; j += warps) {
            float sum = warp_sum(lane < warps ? partial[j][lane] : 0.f);
            if (!lane) y[j * stride + row] = sum;
        }
    }
}

// Large K-quant projections reuse activations across adjacent output rows.
template<int T, int Rows>
__global__ void project_tile(const Byte* matrix, const float* __restrict__ x,
                             float* y, int n, int stride) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int row = blockIdx.x * Rows;
    const size_t pitch = size_t(n / 256) * bytes<T>;
    float sums[Rows][prefill_tile] = {};
    for (int b = warp; b < n / 256; b += warps) {
        #pragma unroll
        for (int block_index = 0; block_index < 8; ++block_index) {
            const int i = 32 * block_index + lane;
            float activation[prefill_tile];
            #pragma unroll
            for (int j = 0; j < prefill_tile; ++j)
                activation[j] = x[j * stride + 256 * b + i];
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float w = decode<T>(matrix + (row + r) * pitch + b * bytes<T>, i);
                #pragma unroll
                for (int j = 0; j < prefill_tile; ++j)
                    sums[r][j] = fmaf(w, activation[j], sums[r][j]);
            }
        }
    }
    __shared__ float partial[Rows][prefill_tile][warps];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int j = 0; j < prefill_tile; ++j) {
            float sum = warp_sum(sums[r][j]);
            if (!lane) partial[r][j][warp] = sum;
        }
    }
    __syncthreads();
    for (int r = 0; r < Rows; ++r)
        for (int j = warp; j < prefill_tile; j += warps) {
            float sum = warp_sum(lane < warps ? partial[r][j][lane] : 0.f);
            if (!lane) y[j * stride + row + r] = sum;
        }
}

template<int T>
__global__ void unpack(const Byte* w, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = decode<T>(w + i / group<T> * bytes<T>, i % group<T>);
}

template<int T>
void launch(const Byte* w, const float* x, float* y, int row_or_count, int n,
            float* workspace, int count, int stride) {
    if (n <= 0 || n % group<T> || (x ? row_or_count <= 0 : row_or_count < 0))
        throw std::invalid_argument("Invalid CUDA matrix shape");
    if (workspace) {
        if constexpr (group<T> > 1) {
            auto* data = reinterpret_cast<signed char*>(workspace + n / 32);
            pack_activations<<<n / 32, 32>>>(x, workspace, data);
            matvec_i8<T><<<row_or_count, 32 * warps>>>(
                w, workspace, reinterpret_cast<const int*>(data), y, n);
        } else {
            throw std::invalid_argument("ActI8x32 requires a quantized matrix");
        }
    } else if (x) {
        if constexpr (T == 12 || T == 13 || T == 14) {
            constexpr int rows = 4;
            if (count == prefill_tile && row_or_count % rows == 0) {
                project_tile<T, rows><<<row_or_count / rows, 32 * warps>>>(w, x, y, n, stride);
                checked();
                return;
            }
        }
        if (count == 1)
            matvec<T, 1><<<row_or_count, 32 * warps>>>(w, x, y, n, 1, 0);
        else
            matvec<T, prefill_tile><<<row_or_count, 32 * warps>>>(w, x, y, n, count, stride);
    } else {
        const size_t offset = size_t(row_or_count) * (n / group<T>) * bytes<T>;
        unpack<T><<<(n + block - 1) / block, block>>>(w + offset, y, n);
    }
    checked();
}

void dispatch(int type, const void* w, const float* x, float* y, int rows, int n,
              float* workspace = nullptr, int count = 1, int stride = 0) {
    using Op = void (*)(const Byte*, const float*, float*, int, int, float*, int, int);
    Op op;
    switch (type) {
        case 0: op = launch<0>; break;
        case 1: op = launch<1>; break;
        case 2: op = launch<2>; break;
        case 3: op = launch<3>; break;
        case 6: op = launch<6>; break;
        case 7: op = launch<7>; break;
        case 8: op = launch<8>; break;
        case 10: op = launch<10>; break;
        case 11: op = launch<11>; break;
        case 12: op = launch<12>; break;
        case 13: op = launch<13>; break;
        case 14: op = launch<14>; break;
        case 30: op = launch<30>; break;
        default: throw std::invalid_argument("Unsupported CUDA GGML type " + std::to_string(type));
    }
    op(static_cast<const Byte*>(w), x, y, rows, n, workspace, count, stride);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

template<bool Silu>
__global__ void vector_op(float* dst, const float* src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = dst[i];
        dst[i] = Silu ? x * sigmoid(x) * src[i] : x + src[i];
    }
}

__global__ void normalize(const float* in, const float* w, float* out, int n,
                          float eps, const float* gate) {
    const int offset = blockIdx.x * n;
    float sq = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = in[offset + i];
        sq += x * x;
    }
    const float inv = rsqrtf(reduce(sq) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float y = in[offset + i] * inv * w[i];
        if (gate) {
            const float z = gate[offset + i];
            y *= z * sigmoid(z);
        }
        out[offset + i] = y;
    }
}

__global__ void maximum(const float* x, int n, int* result) {
    // Highest score, tie-broken by smallest index. NaNs never win.
    __shared__ int indices[block];
    __shared__ float scores[block];
    const int lane = threadIdx.x;
    int idx = n;
    float value = -CUDART_INF_F;
    for (int i = lane; i < n; i += block) {
        const float v = x[i];
        if (v > value || (v == value && i < idx)) { idx = i; value = v; }
    }
    scores[lane] = value;
    indices[lane] = idx;
    for (int d = block / 2; d > 0; d /= 2) {
        __syncthreads();
        if (lane < d) {
            const float other = scores[lane + d];
            if (other > scores[lane] ||
                (other == scores[lane] && indices[lane + d] < indices[lane])) {
                scores[lane] = other;
                indices[lane] = indices[lane + d];
            }
        }
    }
    if (lane == 0) *result = indices[0] == n ? -1 : indices[0];
}

// Normalize before rotating. A lane owns a pair of dimensions, so q and k can
// safely be modified in place (also for a partial rotary embedding).
__global__ void rotate(float* q, float* k, const float* qw, const float* kw,
                       const float* frequency, int nq, int dim, int nrot, int t, int height, int width,
                       float eps, bool neox, bool gated, float magnification) {
    const int h = blockIdx.x;
    float* a = h < nq ? q + h * dim * (gated ? 2 : 1) : k + (h - nq) * dim;
    const float* w = h < nq ? qw : kw;
    float inv = 1.f;
    if (w) {
        float sq = 0;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) sq += a[i] * a[i];
        inv = rsqrtf(reduce(sq) / dim + eps);
    }
    for (int i = threadIdx.x; i < nrot / 2; i += blockDim.x) {
        const int p = neox ? i : 2 * i;
        const int r = neox ? i + nrot / 2 : p + 1;
        float s, c;
        const int coordinate=i%3==1 ? height : i%3==2 ? width : t;
        sincosf(coordinate * frequency[i], &s, &c);
        float x = a[p], y = a[r];
        if (w) { x *= inv * w[p]; y *= inv * w[r]; }
        a[p] = magnification * (x * c - y * s);
        a[r] = magnification * (y * c + x * s);
    }
    if (w)
        for (int i = nrot + threadIdx.x; i < dim; i += blockDim.x)
            a[i] *= inv * w[i];
}

template<class T>
__global__ void append_kv(const float* k, const float* v, T* keys, T* values,
                          int n, int pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const size_t index = size_t(pos) * n + i;
        keys[index] = T(k[i]);
        values[index] = T(v[i]);
    }
}

template<class T>
__global__ void score_qk(const float* q, const T* keys, float* score, int length,
                         int nhkv, int dim, float scale, bool gated) {
    const int step = blockIdx.x * warps + threadIdx.x / 32;
    const int head = blockIdx.y;
    if (step >= length) return;
    const int kh = head / (gridDim.y / nhkv);
    const T* p = keys + (size_t(step) * nhkv + kh) * dim;
    q += head * (gated ? 2 : 1) * dim;
    float v = 0;
    for (int i = threadIdx.x & 31; i < dim; i += 32) v += q[i] * float(p[i]);
    v = warp_sum(v);
    if (!(threadIdx.x & 31)) score[size_t(head) * length + step] = v * scale;
}

__global__ void softmax(float* score, int length) {
    score += size_t(blockIdx.x) * length;
    float mx = -CUDART_INF_F;
    for (int i = threadIdx.x; i < length; i += blockDim.x) mx = fmaxf(mx, score[i]);
    mx = reduce<true>(mx);
    float z = 0;
    for (int i = threadIdx.x; i < length; i += blockDim.x) {
        const float e = expf(score[i] - mx);
        score[i] = e;
        z += e;
    }
    float inv = 1.f / reduce(z);
    for (int i = threadIdx.x; i < length; i += blockDim.x) score[i] *= inv;
}

template<class T>
__global__ void attend(const T* values, const float* score, const float* q, float* out,
                       int length, int nhkv, int dim, bool gated) {
    // One warp reads 32 contiguous channels of a value head. The warps in
    // a block divide the temporal dimension, then merge their partial sums.
    __shared__ float sums[block];
    const int h = blockIdx.y;
    const int channel = blockIdx.x * 32 + (threadIdx.x & 31);
    const int kh = h / (gridDim.y / nhkv);
    float x = 0;
    if (channel < dim) {
        for (int t = threadIdx.x / 32; t < length; t += block / 32) {
            const size_t i = (size_t(t) * nhkv + kh) * dim + channel;
            x += score[size_t(h) * length + t] * float(values[i]);
        }
    }
    sums[threadIdx.x] = x;
    __syncthreads();
    if (threadIdx.x < 32 && channel < dim) {
        #pragma unroll
        for (int i = 32; i < block; i += 32) x += sums[threadIdx.x + i];
        if (gated) x *= sigmoid(q[(h * 2 + 1) * dim + channel]);
        out[h * dim + channel] = x;
    }
}

template<class T>
void cached_attention(const float* q, const float* k, const float* v, float* out,
                      void* keys, void* values, float* scores, int heads, int kv_heads,
                      int dim, int pos, float scale, bool gated) {
    int length = pos + 1;
    const int n = kv_heads * dim;
    append_kv<<<(n + block - 1) / block, block>>>(k, v, static_cast<T*>(keys),
                                                    static_cast<T*>(values), n, pos);
    score_qk<<<dim3((length + warps - 1) / warps, heads), 32 * warps>>>(
        q, static_cast<T*>(keys), scores, length, kv_heads, dim, scale, gated);
    softmax<<<heads, block>>>(scores, length);
    attend<<<dim3((dim + 31) / 32, heads), block>>>(static_cast<T*>(values),
        scores, q, out, length, kv_heads, dim, gated);
    checked();
}

__global__ void causal_conv(float* qkv, const float* w, float* history, int n, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float value = qkv[i] * w[i * width + width - 1];
    for (int tap = 0; tap < width - 1; ++tap) {
        const int ix = tap * n + i;
        value += history[ix] * w[i * width + tap];
        history[ix] = tap == width - 2 ? qkv[i] : history[ix + n];
    }
    qkv[i] = value * sigmoid(value);
}

__global__ void delta_rule(const float* qkv, const float* alpha, const float* beta,
                           const float* dt, const float* a, float* state,
                           float* out, int nk, int dim, float eps) {
    // One warp updates one V coordinate of a head. GGUF groups V channels
    // in tiled K-head order, so matching K head is h % nk.
    const int h = blockIdx.y;
    const int v = blockIdx.x * warps + threadIdx.x / 32;
    if (v >= dim) return;
    const int lane = threadIdx.x & 31;
    const float* q = qkv + (h % nk) * dim;
    const float* k = q + nk * dim;
    const int ti = h * dim + v;
    float* s = state + size_t(ti) * dim;
    const float t = alpha[h] + dt[h];
    float decay = expf(a[h] * (fmaxf(t, 0.f) + log1pf(expf(-fabsf(t)))));
    float qs = 0, ks = 0, dot = 0;
    for (int i = lane; i < dim; i += 32) {
        qs += q[i] * q[i];
        ks += k[i] * k[i];
        dot += (s[i] * decay) * k[i];
    }
    float iq = rsqrtf(warp_sum(qs) + eps) * rsqrtf(float(dim));
    float ik = rsqrtf(warp_sum(ks) + eps);
    const float value = qkv[2 * nk * dim + ti];
    float diff = (value - warp_sum(dot) * ik) * sigmoid(beta[h]);
    float result = 0;
    for (int i = lane; i < dim; i += 32) {
        const float next = s[i] * decay + k[i] * ik * diff;
        s[i] = next;
        result += next * q[i];
    }
    result = warp_sum(result) * iq;
    if (!lane) out[ti] = result;
}

} // namespace

void gemv(int type, const void* weight, const float* x, float* y, int rows, int n) {
    if (!x) throw std::invalid_argument("Missing CUDA input vector");
    dispatch(type, weight, x, y, rows, n);
}

void gemv_batch(int type, const void* weight, const float* x, float* y,
                int rows, int n, int count, int stride) {
    if (!x || !y || count < 1 || count > prefill_tile || stride < n || stride < rows ||
        stride > 0x7fffffff / count)
        throw std::invalid_argument("Invalid CUDA prefill tile");
    dispatch(type, weight, x, y, rows, n, nullptr, count, stride);
}

void gemv_i8(int type, const void* weight, const float* x, float* y, int rows, int n,
             float* workspace) {
    if (!x || !workspace) throw std::invalid_argument("Missing ActI8x32 buffers");
    dispatch(type, weight, x, y, rows, n, workspace);
}

void embedding(int type, const void* weight, int token, float* out, int n) {
    dispatch(type, weight, nullptr, out, token, n);
}

void add(float* dst, const float* src, int n) {
    vector_op<false><<<(n + block - 1) / block, block>>>(dst, src, n);
    checked();
}

void silu_mul(float* gate, const float* up, int n) {
    vector_op<true><<<(n + block - 1) / block, block>>>(gate, up, n);
    checked();
}

void rmsnorm(const float* x, const float* w, float* y, int n, float eps, int heads) {
    normalize<<<heads, block>>>(x, w, y, n, eps, nullptr);
    checked();
}

void argmax(const float* x, int n, int* token) {
    maximum<<<1, block>>>(x, n, token);
    checked();
}

__global__ void linear_tile(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out) {
    __shared__ float a[16][16], b[16][17];
    int i=threadIdx.y, j=threadIdx.x;
    int row=blockIdx.y*16+i, col=blockIdx.x*16+j;
    float sum=bias && col<out ? bias[col] : 0.f;
    for(int k=0;k<in;k+=16) {
        int wr=blockIdx.x*16+i;
        a[i][j]=(row<rows && k+j<in)?x[size_t(row)*in+k+j]:0.f;
        b[i][j]=(wr<out && k+j<in)?w[size_t(wr)*in+k+j]:0.f;
        __syncthreads();
        #pragma unroll
        for(int z=0;z<16;++z) sum=fmaf(a[i][z],b[j][z],sum);
        __syncthreads();
    }
    if(row<rows && col<out) y[size_t(row)*out+col]=sum;
}
void linear(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out) {
    linear_tile<<<dim3((out+15)/16,(rows+15)/16),dim3(16,16)>>>(x,w,bias,y,rows,in,out);
}

// Larger FP32 projections and attention products. Each thread owns a 4x4
// register tile. Adjacent lanes read consecutive elements even for Q*K^T.
// Preserve the order of the inner reduction of the small reference kernel.
template<bool transpose>
__global__ void block_product(const float* a,const float* b,const float* bias,float* y,
                              int rows,int inner,int cols,int heads) {
    __shared__ float left[16][65],right[16][65];
    const int i=threadIdx.y,j=threadIdx.x,h=blockIdx.z;
    int row=64*blockIdx.y+i,col=64*blockIdx.x+j;
    float sum[4][4];
    #pragma unroll
    for(int v=0;v<4;++v) {
        float base=bias && col+16*v<cols?bias[col+16*v]:0.f;
        #pragma unroll
        for(int u=0;u<4;++u) sum[u][v]=base;
    }
    for(int t=0;t<inner;t+=16) {
        #pragma unroll
        for(int u=0;u<4;++u) {
            int r=row+16*u;
            left[j][i+16*u]=(r<rows && t+j<inner)?a[(size_t(r)*heads+h)*inner+t+j]:0.f;
            if(transpose) {
                int c=64*blockIdx.x+i+16*u;
                right[j][i+16*u]=(c<cols && t+j<inner)?b[(size_t(c)*heads+h)*inner+t+j]:0.f;
            } else {
                int c=col+16*u;
                right[i][j+16*u]=(t+i<inner && c<cols)?b[(size_t(t+i)*heads+h)*cols+c]:0.f;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int k=0;k<16;++k) {
            #pragma unroll
            for(int u=0;u<4;++u) {
                #pragma unroll
                for(int v=0;v<4;++v)
                    sum[u][v]=fmaf(left[k][i+16*u],right[k][j+16*v],sum[u][v]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int u=0;u<4;++u) {
        int r=row+16*u;
        #pragma unroll
        for(int v=0;v<4;++v) {
            int c=col+16*v;
            if(r<rows && c<cols) y[(size_t(r)*heads+h)*cols+c]=sum[u][v];
        }
    }
}
void generation_linear(const float* x,const float* w,const float* bias,float* y,int rows,int in,int out) {
    if(rows<64 || out<64 || in<64) return linear(x,w,bias,y,rows,in,out);
    block_product<true><<<dim3((out+63)/64,(rows+63)/64),dim3(16,16)>>>(x,w,bias,y,rows,in,out,1);
}
__global__ void gelu_kernel(float* values,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) {
        float x=values[i];
        values[i]=x*(.5f*(1.f+tanhf(.79788456f*x*(1.f+.044715f*x*x))));
    }
}
void gelu_tanh(float* values,int count) {
    gelu_kernel<<<(count+255)/256,256>>>(values,count);
}
// Expand the active image strip on the device. Each block covers channels
// for one pixel and one time/spatial offset. Only 32 MiB of rows are live.
__global__ void spatial_kernel(float* rows,const float* now,const float* older,const float* previous,int start,
                               int width,int height,int channels,int out_width,int time,int kernel,int stride,int pad,
                               bool upsample,bool channels_last) {
    int row=blockIdx.x+start, offset=blockIdx.y;
    int t=offset/(kernel*kernel), r=(row/out_width)*stride-pad+(offset/kernel)%kernel;
    int col=(row%out_width)*stride-pad+offset%kernel;
    if(upsample && col>=0 && r>=0) {col/=2; r/=2;}
    const float* src=(time==1 || t==2)?now:(t==1?previous:older);
    if(col<0 || col>=width || r<0 || r>=height) src=nullptr;
    int offsets=kernel*kernel*time;
    for(int c=threadIdx.x;c<channels;c+=blockDim.x) {
        int slot=channels_last?offset*channels+c:c*offsets+offset;
        rows[size_t(blockIdx.x)*channels*offsets+slot]=src?src[(r*width+col)*channels+c]:0.f;
    }
}
void spatial_rows(float* rows,const float* now,const float* older,const float* previous,int start,int count,
                  int width,int height,int channels,int out_width,int time,int kernel,int stride,int pad,
                  bool upsample,bool channels_last) {
    spatial_kernel<<<dim3(count,time*kernel*kernel),128>>>(rows,now,older,previous,start,width,height,channels,
                                                         out_width,time,kernel,stride,pad,upsample,channels_last);
}

// For each head compute Q*K^T, then P*V. Q and K/V stay interleaved by
// head. Only the query axis is tiled, so softmax sees the complete key set.
template<bool transpose>
__global__ void attention_gemm(const float* a,const float* b,float* y,int rows,int inner,int cols,int heads) {
    __shared__ float left[16][16],right[16][17];
    const int i=threadIdx.y,j=threadIdx.x,h=blockIdx.z;
    const int row=16*blockIdx.y+i,col=16*blockIdx.x+j;
    float sum=0;
    for(int t=0;t<inner;t+=16) {
        left[i][j]=(row<rows && t+j<inner)?a[(size_t(row)*heads+h)*inner+t+j]:0.f;
        if(transpose) {
            int r=16*blockIdx.x+i;
            right[j][i]=(r<cols && t+j<inner)?b[(size_t(r)*heads+h)*inner+t+j]:0.f;
        } else right[i][j]=(t+i<inner && col<cols)?b[(size_t(t+i)*heads+h)*cols+col]:0.f;
        __syncthreads();
        #pragma unroll
        for(int l=0;l<16;++l) sum=fmaf(left[i][l],right[l][j],sum);
        __syncthreads();
    }
    if(row<rows && col<cols) y[(size_t(row)*heads+h)*cols+col]=sum;
}
__global__ void attention_normalize(float* scores,int nk,float scale) {
    float* row=scores+size_t(blockIdx.x)*nk;
    __shared__ float reductions[256];
    int i=threadIdx.x;
    float high=-CUDART_INF_F;
    for(int j=i;j<nk;j+=256) high=fmaxf(high,row[j]*scale);
    reductions[i]=high;
    __syncthreads();
    for(int s=128;s;s>>=1) {
        if(i<s) reductions[i]=fmaxf(reductions[i],reductions[i+s]);
        __syncthreads();
    }
    high=reductions[0];
    __syncthreads();
    float sum=0;
    for(int j=i;j<nk;j+=256) {
        float z=expf(row[j]*scale-high);
        row[j]=z;
        sum+=z;
    }
    reductions[i]=sum;
    __syncthreads();
    for(int s=128;s;s>>=1) {
        if(i<s) reductions[i]+=reductions[i+s];
        __syncthreads();
    }
    for(int j=i;j<nk;j+=256) row[j]/=reductions[0];
}
void attention_scores(const float* q,const float* k,float* scores,int nq,int nk,int heads,int dim) {
    if(nq>=64 && nk>=64)
        block_product<true><<<dim3((nk+63)/64,(nq+63)/64,heads),dim3(16,16)>>>(q,k,nullptr,scores,nq,dim,nk,heads);
    else attention_gemm<true><<<dim3((nk+15)/16,(nq+15)/16,heads),dim3(16,16)>>>(q,k,scores,nq,dim,nk,heads);
}
void normalize_scores(float* scores,int nq,int nk,int heads,float scale) {
    attention_normalize<<<nq*heads,256>>>(scores,nk,scale);
}
void attention_values(const float* scores,const float* v,float* y,int nq,int nk,int heads,int dim) {
    if(nq>=64 && dim>=64)
        block_product<false><<<dim3((dim+63)/64,(nq+63)/64,heads),dim3(16,16)>>>(scores,v,nullptr,y,nq,nk,dim,heads);
    else attention_gemm<false><<<dim3((dim+15)/16,(nq+15)/16,heads),dim3(16,16)>>>(scores,v,y,nq,nk,dim,heads);
}

void full_attention(const float* q,const float* k,const float* v,float* y,float* scores,
                    int nq,int nk,int heads,int dim,float scale) {
    attention_scores(q,k,scores,nq,nk,heads,dim);
    normalize_scores(scores,nq,nk,heads,scale);
    attention_values(scores,v,y,nq,nk,heads,dim);
}

void attention(float* q, float* k, const float* v, float* out,
               const float* qnorm, const float* knorm, const float* inv_freq,
               void* keys, void* values, float* scratch, int heads, int kv_heads,
               int dim, int nrot, int pos, float eps, float scale,
               bool neox, bool gated, bool fp16, float rope_scale,int rope_t,int rope_h,int rope_w) {
    if (kv_heads <= 0 || heads <= 0 || heads % kv_heads || dim <= 0 || pos < 0 ||
        nrot < 0 || nrot > dim || nrot % 2)
        throw std::invalid_argument("Invalid attention dimensions");
    rotate<<<heads + kv_heads, block>>>(q, k, qnorm, knorm, inv_freq, heads, dim,
                                        nrot, rope_t<0?pos:rope_t, rope_h<0?pos:rope_h, rope_w<0?pos:rope_w,
                                        eps, neox, gated, rope_scale);
    if (fp16) cached_attention<__half>(q, k, v, out, keys, values, scratch, heads,
                                       kv_heads, dim, pos, scale, gated);
    else cached_attention<float>(q, k, v, out, keys, values, scratch, heads,
                                 kv_heads, dim, pos, scale, gated);
}

void conv1d(float* qkv, const float* weight, float* history, int channels, int width) {
    if (width <= 0) throw std::invalid_argument("Invalid convolution width");
    causal_conv<<<(channels + block - 1) / block, block>>>(qkv, weight, history, channels, width);
    checked();
}

void gdn(const float* qkv, const float* z, const float* alpha, const float* beta,
         const float* dt, const float* a, const float* norm, float* state, float* out,
         int k_heads, int v_heads, int dim, float eps) {
    if (k_heads <= 0 || v_heads <= 0 || v_heads % k_heads || dim <= 0)
        throw std::invalid_argument("Invalid GatedDeltaNet dimensions");
    delta_rule<<<dim3((dim + warps - 1) / warps, v_heads), 32 * warps>>>(
        qkv, alpha, beta, dt, a, state, out, k_heads, dim, eps);
    normalize<<<v_heads, block>>>(out, norm, out, dim, eps, z);
    checked();
}

} // namespace dr::gpu
