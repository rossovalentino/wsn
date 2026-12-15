"""Channels-last causal depthwise conv1d (kernel size 4) with optional fused SiLU."""

import torch

from . import runtime as nr

_CONV4_SRC = r"""
#define T_TILE_FWD 32
#define T_TILE_BWD 64

__device__ __forceinline__ float bf16_to_f32(unsigned short x) {
    return __uint_as_float(((unsigned int)x) << 16);
}
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}
__device__ __forceinline__ float silu_grad_f32(float x) {
    float s = 1.0f / (1.0f + __expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

template <typename T>
__device__ __forceinline__ float ld_val(const T* p);
template <> __device__ __forceinline__ float ld_val<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float ld_val<unsigned short>(const unsigned short* p) { return bf16_to_f32(*p); }

template <typename T>
__device__ __forceinline__ void st_val(T* p, float v);
template <> __device__ __forceinline__ void st_val<float>(float* p, float v) { *p = v; }
template <> __device__ __forceinline__ void st_val<unsigned short>(unsigned short* p, float v) { *p = f32_to_bf16(v); }

template <typename T, int APPLY_SILU>
__device__ void conv4_fwd_impl(
    const T* __restrict__ x,
    const float* __restrict__ w,
    T* __restrict__ y,
    int B, int L, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int t0 = blockIdx.y * T_TILE_FWD;
    int b = blockIdx.z;
    int t_end = t0 + T_TILE_FWD;
    if (t_end > L) t_end = L;

    const float* wc = w + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    long long base = (long long)b * L * C + c;

    float x_m3 = (t0 >= 3) ? ld_val<T>(x + base + (long long)(t0 - 3) * C) : 0.0f;
    float x_m2 = (t0 >= 2) ? ld_val<T>(x + base + (long long)(t0 - 2) * C) : 0.0f;
    float x_m1 = (t0 >= 1) ? ld_val<T>(x + base + (long long)(t0 - 1) * C) : 0.0f;

    for (int t = t0; t < t_end; ++t) {
        float x_cur = ld_val<T>(x + base + (long long)t * C);
        float acc = fmaf(w3, x_cur, fmaf(w2, x_m1, fmaf(w1, x_m2, w0 * x_m3)));
        if (APPLY_SILU) acc = silu_f32(acc);
        st_val<T>(y + base + (long long)t * C, acc);
        x_m3 = x_m2;
        x_m2 = x_m1;
        x_m1 = x_cur;
    }
}

template <typename T, int APPLY_SILU>
__device__ void conv4_bwd_fused_impl(
    const T* __restrict__ x,
    const float* __restrict__ w,
    const T* __restrict__ dy,
    T* __restrict__ dx,
    float* __restrict__ dw,
    int B, int L, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int t0 = blockIdx.y * T_TILE_BWD;
    int b = blockIdx.z;
    int t_end = t0 + T_TILE_BWD;
    if (t_end > L) t_end = L;
    int s_lim = t_end + 3;
    if (s_lim > L) s_lim = L;

    const float* wc = w + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    long long base = (long long)b * L * C + c;

    float x_m3 = (t0 >= 3) ? ld_val<T>(x + base + (long long)(t0 - 3) * C) : 0.0f;
    float x_m2 = (t0 >= 2) ? ld_val<T>(x + base + (long long)(t0 - 2) * C) : 0.0f;
    float x_m1 = (t0 >= 1) ? ld_val<T>(x + base + (long long)(t0 - 1) * C) : 0.0f;

    float g_m3 = 0.0f, g_m2 = 0.0f, g_m1 = 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (int s = t0; s < s_lim; ++s) {
        float x_cur = ld_val<T>(x + base + (long long)s * C);
        float gs = ld_val<T>(dy + base + (long long)s * C);
        if (APPLY_SILU) {
            float pre = fmaf(w3, x_cur, fmaf(w2, x_m1, fmaf(w1, x_m2, w0 * x_m3)));
            gs *= silu_grad_f32(pre);
        }
        if (s < t_end) {
            s3 = fmaf(gs, x_cur, s3);
            s2 = fmaf(gs, x_m1, s2);
            s1 = fmaf(gs, x_m2, s1);
            s0 = fmaf(gs, x_m3, s0);
        }
        int emit = s - 3;
        if (emit >= t0) {
            float dxv = fmaf(w3, g_m3, fmaf(w2, g_m2, fmaf(w1, g_m1, w0 * gs)));
            st_val<T>(dx + base + (long long)emit * C, dxv);
        }
        x_m3 = x_m2;
        x_m2 = x_m1;
        x_m1 = x_cur;
        g_m3 = g_m2;
        g_m2 = g_m1;
        g_m1 = gs;
    }

    for (int s = s_lim; s < t_end + 3; ++s) {
        int emit = s - 3;
        if (emit >= t0) {
            float dxv = fmaf(w3, g_m3, fmaf(w2, g_m2, w1 * g_m1));
            st_val<T>(dx + base + (long long)emit * C, dxv);
        }
        g_m3 = g_m2;
        g_m2 = g_m1;
        g_m1 = 0.0f;
    }

    atomicAdd(dw + c * 4 + 0, s0);
    atomicAdd(dw + c * 4 + 1, s1);
    atomicAdd(dw + c * 4 + 2, s2);
    atomicAdd(dw + c * 4 + 3, s3);
}

extern "C" {
__global__ void conv4_fwd_f32(const float* x, const float* w, float* y, int B, int L, int C) {
    conv4_fwd_impl<float, 0>(x, w, y, B, L, C);
}
__global__ void conv4_fwd_bf16(const unsigned short* x, const float* w, unsigned short* y, int B, int L, int C) {
    conv4_fwd_impl<unsigned short, 0>(x, w, y, B, L, C);
}
__global__ void conv4_silu_fwd_f32(const float* x, const float* w, float* y, int B, int L, int C) {
    conv4_fwd_impl<float, 1>(x, w, y, B, L, C);
}
__global__ void conv4_silu_fwd_bf16(const unsigned short* x, const float* w, unsigned short* y, int B, int L, int C) {
    conv4_fwd_impl<unsigned short, 1>(x, w, y, B, L, C);
}
__global__ void conv4_bwd_fused_f32(const float* x, const float* w, const float* dy, float* dx, float* dw, int B, int L, int C) {
    conv4_bwd_fused_impl<float, 0>(x, w, dy, dx, dw, B, L, C);
}
__global__ void conv4_bwd_fused_bf16(const unsigned short* x, const float* w, const unsigned short* dy, unsigned short* dx, float* dw, int B, int L, int C) {
    conv4_bwd_fused_impl<unsigned short, 0>(x, w, dy, dx, dw, B, L, C);
}
__global__ void conv4_silu_bwd_fused_f32(const float* x, const float* w, const float* dy, float* dx, float* dw, int B, int L, int C) {
    conv4_bwd_fused_impl<float, 1>(x, w, dy, dx, dw, B, L, C);
}
__global__ void conv4_silu_bwd_fused_bf16(const unsigned short* x, const float* w, const unsigned short* dy, unsigned short* dx, float* dw, int B, int L, int C) {
    conv4_bwd_fused_impl<unsigned short, 1>(x, w, dy, dx, dw, B, L, C);
}
}
"""


class _CausalConv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, silu: bool):
        is_bf16 = x.dtype == torch.bfloat16
        io_dt = torch.bfloat16 if is_bf16 else torch.float32
        x_c = x.to(io_dt).contiguous()
        w = weight.view(-1, 4).float().contiguous()
        b, seq_len, c = x_c.shape
        y = torch.empty_like(x_c)
        mod = nr.compile_cuda(_CONV4_SRC, "conv4.cu")
        kname = ("conv4_silu_fwd_" if silu else "conv4_fwd_") + ("bf16" if is_bf16 else "f32")
        grid = ((c + 127) // 128, (seq_len + 31) // 32, b)
        mod.launch(kname, grid, 128, [x_c, w, y, b, seq_len, c])
        ctx.save_for_backward(x_c, w)
        ctx.silu = silu
        ctx.x_dtype = x.dtype
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x_c, w = ctx.saved_tensors
        dy_c = dy.to(x_c.dtype).contiguous()
        b, seq_len, c = x_c.shape
        dx = torch.empty_like(x_c)
        dw = torch.zeros((c, 4), device=x_c.device, dtype=torch.float32)
        mod = nr.compile_cuda(_CONV4_SRC, "conv4.cu")
        suf = "bf16" if x_c.dtype == torch.bfloat16 else "f32"
        kname = ("conv4_silu_bwd_fused_" if ctx.silu else "conv4_bwd_fused_") + suf
        grid = ((c + 127) // 128, (seq_len + 63) // 64, b)
        mod.launch(kname, grid, 128, [x_c, w, dy_c, dx, dw, b, seq_len, c])
        return dx.to(ctx.x_dtype), dw.view(ctx.w_shape).to(ctx.w_dtype), None


def causal_conv4(x: torch.Tensor, weight: torch.Tensor, silu: bool = False) -> torch.Tensor:
    return _CausalConv4Fn.apply(x, weight, silu)
