#define INFINITY __int_as_float(0x7f800000)
// Fused training kernels for rustral-model, compiled at run time with NVRTC.
//
// All math is done in f32; tensors are stored as f32, bf16 or f16. bf16/f16 are handled with
// explicit bit conversions so the source does not depend on cuda_bf16.h / cuda_fp16.h being
// available to NVRTC. Row kernels use one warp per row (grid-stride over rows).

typedef unsigned short u16;
typedef long long i64;  // 'long' is 32-bit on Windows hosts
struct bf16s { u16 v; };
struct f16s { u16 v; };

__device__ __forceinline__ float to_f(float x) { return x; }
__device__ __forceinline__ float to_f(bf16s x) { return __uint_as_float(((unsigned int)x.v) << 16); }
__device__ __forceinline__ float to_f(f16s x) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(x.v));
    return f;
}

template <typename T> __device__ __forceinline__ T from_f(float f);
template <> __device__ __forceinline__ float from_f<float>(float f) { return f; }
template <> __device__ __forceinline__ bf16s from_f<bf16s>(float f) {
    unsigned int u = __float_as_uint(f);
    bf16s r;
    if ((u & 0x7fffffffu) > 0x7f800000u) { r.v = 0x7fc0; return r; }
    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
    r.v = (u16)(u >> 16);
    return r;
}
template <> __device__ __forceinline__ f16s from_f<f16s>(float f) {
    f16s r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r.v) : "f"(f));
    return r;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------------------------------------
// RMSNorm over the last dim: y = x / sqrt(mean(x^2) + eps) * w   (w is always f32)
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ void rmsnorm_fwd(const T* x, const float* w, T* y, int rows, int D, float eps) {
    const int lane = threadIdx.x & 31, wpb = blockDim.x >> 5;
    for (i64 r = (i64)blockIdx.x * wpb + (threadIdx.x >> 5); r < rows; r += (i64)gridDim.x * wpb) {
        const T* xr = x + r * D;
        T* yr = y + r * D;
        float ss = 0.f;
        for (int i = lane; i < D; i += 32) { float v = to_f(xr[i]); ss += v * v; }
        ss = warp_sum(ss);
        const float rstd = 1.0f / sqrtf(ss / (float)D + eps);
        for (int i = lane; i < D; i += 32) yr[i] = from_f<T>(to_f(xr[i]) * rstd * w[i]);
    }
}

// dx = rstd * g * w - x * rstd^3 * sum(g * w * x) / D ;  dw += g * x * rstd (block-local
// shared-memory reduction, then one global atomicAdd per column per block). dw must be zeroed.
template <typename T>
__device__ void rmsnorm_bwd(const T* x, const float* w, const T* g, T* dx, float* dw, int rows,
                            int D, float eps) {
    extern __shared__ float sdw[];
    for (int i = threadIdx.x; i < D; i += blockDim.x) sdw[i] = 0.f;
    __syncthreads();
    const int lane = threadIdx.x & 31, wpb = blockDim.x >> 5;
    for (i64 r = (i64)blockIdx.x * wpb + (threadIdx.x >> 5); r < rows; r += (i64)gridDim.x * wpb) {
        const T* xr = x + r * D;
        const T* gr = g + r * D;
        T* dxr = dx + r * D;
        float ss = 0.f, dot = 0.f;
        for (int i = lane; i < D; i += 32) {
            float xv = to_f(xr[i]);
            ss += xv * xv;
            dot += to_f(gr[i]) * w[i] * xv;
        }
        ss = warp_sum(ss);
        dot = warp_sum(dot);
        const float rstd = 1.0f / sqrtf(ss / (float)D + eps);
        const float coef = dot * rstd * rstd * rstd / (float)D;
        for (int i = lane; i < D; i += 32) {
            float xv = to_f(xr[i]), gv = to_f(gr[i]);
            dxr[i] = from_f<T>(rstd * gv * w[i] - xv * coef);
            atomicAdd(&sdw[i], gv * xv * rstd);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) atomicAdd(&dw[i], sdw[i]);
}

// ---------------------------------------------------------------------------------------------
// Fused per-head RMSNorm + rotate-half RoPE.
// x: [B, T, H, D] -> y: [B, H, T, D] (transpose fused). cos/sin: [T, D] f32 (halves duplicated).
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ void qknorm_rope_fwd(const T* x, const float* w, const float* cs, const float* sn, T* y,
                                int B, int Tn, int H, int D, float eps) {
    const int lane = threadIdx.x & 31, wpb = blockDim.x >> 5, half = D / 2;
    const i64 rows = (i64)B * Tn * H;
    for (i64 r = (i64)blockIdx.x * wpb + (threadIdx.x >> 5); r < rows; r += (i64)gridDim.x * wpb) {
        const int h = (int)(r % H);
        const i64 bt = r / H;
        const int t = (int)(bt % Tn);
        const i64 b = bt / Tn;
        const T* xr = x + r * D;
        T* yr = y + ((b * H + h) * Tn + t) * D;
        const float* c = cs + (i64)t * D;
        const float* s = sn + (i64)t * D;
        float ss = 0.f;
        for (int i = lane; i < D; i += 32) { float v = to_f(xr[i]); ss += v * v; }
        ss = warp_sum(ss);
        const float rstd = 1.0f / sqrtf(ss / (float)D + eps);
        for (int i = lane; i < D; i += 32) {
            const int j = i < half ? i + half : i - half;
            const float n = to_f(from_f<T>(to_f(xr[i]) * rstd * w[i]));
            const float nj = to_f(from_f<T>(to_f(xr[j]) * rstd * w[j]));
            const float rot = i < half ? -nj : nj;
            yr[i] = from_f<T>(n * c[i] + rot * s[i]);
        }
    }
}

// g: [B, H, T, D] upstream gradient; dx: [B, T, H, D]; dw: [D] f32 (zeroed).
template <typename T>
__device__ void qknorm_rope_bwd(const T* x, const float* w, const float* cs, const float* sn,
                                const T* g, T* dx, float* dw, int B, int Tn, int H, int D,
                                float eps) {
    extern __shared__ float sdw[];
    for (int i = threadIdx.x; i < D; i += blockDim.x) sdw[i] = 0.f;
    __syncthreads();
    const int lane = threadIdx.x & 31, wpb = blockDim.x >> 5, half = D / 2;
    const i64 rows = (i64)B * Tn * H;
    for (i64 r = (i64)blockIdx.x * wpb + (threadIdx.x >> 5); r < rows; r += (i64)gridDim.x * wpb) {
        const int h = (int)(r % H);
        const i64 bt = r / H;
        const int t = (int)(bt % Tn);
        const i64 b = bt / Tn;
        const T* xr = x + r * D;
        T* dxr = dx + r * D;
        const T* gr = g + ((b * H + h) * Tn + t) * D;
        const float* c = cs + (i64)t * D;
        const float* s = sn + (i64)t * D;
        float ss = 0.f, dot = 0.f;
        for (int i = lane; i < D; i += 32) {
            const float dn = to_f(from_f<T>(to_f(gr[i]) * c[i] +
                             (i < half ? to_f(gr[i + half]) * s[i + half]
                                       : -to_f(gr[i - half]) * s[i - half])));
            const float xv = to_f(xr[i]);
            ss += xv * xv;
            dot += dn * w[i] * xv;
        }
        ss = warp_sum(ss);
        dot = warp_sum(dot);
        const float rstd = 1.0f / sqrtf(ss / (float)D + eps);
        const float coef = dot * rstd * rstd * rstd / (float)D;
        for (int i = lane; i < D; i += 32) {
            const float dn = to_f(from_f<T>(to_f(gr[i]) * c[i] +
                             (i < half ? to_f(gr[i + half]) * s[i + half]
                                       : -to_f(gr[i - half]) * s[i - half])));
            const float xv = to_f(xr[i]);
            dxr[i] = from_f<T>(rstd * dn * w[i] - xv * coef);
            atomicAdd(&sdw[i], dn * xv * rstd);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) atomicAdd(&dw[i], sdw[i]);
}

// ---------------------------------------------------------------------------------------------
// SwiGLU: y = silu(g) * u
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ void swiglu_fwd(const T* g, const T* u, T* y, i64 n) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        const float a = to_f(g[i]);
        const float sg = 1.0f / (1.0f + expf(-a));
        y[i] = from_f<T>(to_f(from_f<T>(a * sg)) * to_f(u[i]));
    }
}

template <typename T>
__device__ void swiglu_bwd(const T* g, const T* u, const T* dy, T* dg, T* du, i64 n) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        const float a = to_f(g[i]);
        const float sg = 1.0f / (1.0f + expf(-a));
        const float d = to_f(dy[i]);
        du[i] = from_f<T>(d * to_f(from_f<T>(a * sg)));
        dg[i] = from_f<T>(to_f(from_f<T>(d * to_f(u[i]))) * sg * (1.0f + a * (1.0f - sg)));
    }
}

// ---------------------------------------------------------------------------------------------
// Shifted causal-LM cross-entropy over logits [B, T, V] and labels [B, T] (i64, -100 = ignore).
// Row r = b * (T - 1) + t uses logits[b, t, :] and label labels[b, t + 1].
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ void xent_fwd(const T* logits, const long long* labels, float* loss, float* lse_out,
                         int B, int Tn, int V) {
    const int lane = threadIdx.x & 31, wpb = blockDim.x >> 5;
    const i64 rows = (i64)B * (Tn - 1);
    for (i64 r = (i64)blockIdx.x * wpb + (threadIdx.x >> 5); r < rows; r += (i64)gridDim.x * wpb) {
        const i64 b = r / (Tn - 1), t = r % (Tn - 1);
        const T* lr = logits + (b * Tn + t) * V;
        const long long lab = labels[b * Tn + t + 1];
        float m = -INFINITY, s = 0.f;
        for (int i = lane; i < V; i += 32) {
            const float v = to_f(lr[i]);
            if (v > m) { s = s * expf(m - v) + 1.0f; m = v; } else { s += expf(v - m); }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
            const float s2 = __shfl_xor_sync(0xffffffffu, s, o);
            const float mm = fmaxf(m, m2);
            if (mm != -INFINITY) {
                s = (m == -INFINITY ? 0.f : s * expf(m - mm)) + (m2 == -INFINITY ? 0.f : s2 * expf(m2 - mm));
                m = mm;
            }
        }
        if (lane == 0) {
            const float lse = m + logf(s);
            lse_out[r] = lse;
            loss[r] = (lab < 0) ? 0.f : lse - to_f(lr[lab]);
        }
    }
}

// dlogits[b, t, i] = gr[r] * (softmax_i - onehot_i) for valid rows, 0 for ignored rows and t = T-1.
template <typename T>
__device__ void xent_bwd(const T* logits, const long long* labels, const float* lse, const float* gr,
                         T* dlogits, int B, int Tn, int V) {
    const int lane = threadIdx.x & 31, wpb = blockDim.x >> 5;
    const i64 rows = (i64)B * Tn;
    for (i64 q = (i64)blockIdx.x * wpb + (threadIdx.x >> 5); q < rows; q += (i64)gridDim.x * wpb) {
        const i64 b = q / Tn, t = q % Tn;
        T* dr = dlogits + q * V;
        long long lab = -1;
        float g = 0.f, l = 0.f;
        if (t < Tn - 1) {
            const i64 r = b * (Tn - 1) + t;
            lab = labels[b * Tn + t + 1];
            g = gr[r];
            l = lse[r];
        }
        if (lab < 0) {
            for (int i = lane; i < V; i += 32) dr[i] = from_f<T>(0.f);
            continue;
        }
        const T* lr = logits + q * V;
        for (int i = lane; i < V; i += 32) {
            const float p = expf(to_f(lr[i]) - l);
            dr[i] = from_f<T>(g * (p - (i == lab ? 1.0f : 0.0f)));
        }
    }
}

#define FUSED_KERNELS(T, S)                                                                         \
    extern "C" __global__ void rmsnorm_fwd_##S(const T* x, const float* w, T* y, int rows, int D,   \
                                               float eps) {                                         \
        rmsnorm_fwd<T>(x, w, y, rows, D, eps);                                                      \
    }                                                                                               \
    extern "C" __global__ void rmsnorm_bwd_##S(const T* x, const float* w, const T* g, T* dx,       \
                                               float* dw, int rows, int D, float eps) {             \
        rmsnorm_bwd<T>(x, w, g, dx, dw, rows, D, eps);                                              \
    }                                                                                               \
    extern "C" __global__ void qknorm_rope_fwd_##S(const T* x, const float* w, const float* cs,     \
                                                   const float* sn, T* y, int B, int Tn, int H,     \
                                                   int D, float eps) {                              \
        qknorm_rope_fwd<T>(x, w, cs, sn, y, B, Tn, H, D, eps);                                      \
    }                                                                                               \
    extern "C" __global__ void qknorm_rope_bwd_##S(const T* x, const float* w, const float* cs,     \
                                                   const float* sn, const T* g, T* dx, float* dw,   \
                                                   int B, int Tn, int H, int D, float eps) {        \
        qknorm_rope_bwd<T>(x, w, cs, sn, g, dx, dw, B, Tn, H, D, eps);                              \
    }                                                                                               \
    extern "C" __global__ void swiglu_fwd_##S(const T* g, const T* u, T* y, i64 n) {               \
        swiglu_fwd<T>(g, u, y, n);                                                                  \
    }                                                                                               \
    extern "C" __global__ void swiglu_bwd_##S(const T* g, const T* u, const T* dy, T* dg, T* du,    \
                                              i64 n) {                                             \
        swiglu_bwd<T>(g, u, dy, dg, du, n);                                                         \
    }                                                                                               \
    extern "C" __global__ void xent_fwd_##S(const T* logits, const long long* labels, float* loss,  \
                                            float* lse, int B, int Tn, int V) {                     \
        xent_fwd<T>(logits, labels, loss, lse, B, Tn, V);                                           \
    }                                                                                               \
    extern "C" __global__ void xent_bwd_##S(const T* logits, const long long* labels,               \
                                            const float* lse, const float* gr, T* dlogits, int B,   \
                                            int Tn, int V) {                                        \
        xent_bwd<T>(logits, labels, lse, gr, dlogits, B, Tn, V);                                    \
    }

FUSED_KERNELS(float, f32)
FUSED_KERNELS(bf16s, bf16)
FUSED_KERNELS(f16s, f16)



