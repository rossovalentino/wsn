"""Block-tiled Coupled^4 FlashLedger CUDA kernels (BF16 Tensor-Core and FP32 fallback)."""

import math

import torch
import torch.nn.functional as F

from . import runtime as nr


def _bf16_tc_src(DH: int, DV: int, DW: int) -> str:
    assert DH % 16 == 0 and DV % 8 == 0 and DW % 16 == 0
    DV_K16 = ((DV + 15) // 16) * 16
    return (
        f"#define DH {DH}\n"
        f"#define DV {DV}\n"
        f"#define DV_K16 {DV_K16}\n"
        f"#define DW {DW}\n"
        f"#define DH16 {DH // 16}\n"
        f"#define DH8 {DH // 8}\n"
        f"#define DV8 {DV // 8}\n"
        f"#define DV16 {DV_K16 // 16}\n"
        f"#define DW16 {DW // 16}\n"
        f"#define DW8 {DW // 8}\n"
        f"#define BQ 64\n"
        f"#define BK_FWD 64\n"
        f"#define BK_BWD 32\n"
        + r"""
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ unsigned pack_bf16(unsigned short lo, unsigned short hi) {
    return ((unsigned)lo) | (((unsigned)hi) << 16);
}
__device__ __forceinline__ unsigned pack_f32_to_bf16x2(float lo, float hi) {
    return pack_bf16(f32_to_bf16(lo), f32_to_bf16(hi));
}
__device__ __forceinline__ float fast_log1m(float u) {
    return (u < 1e-3f) ? (-u * (1.0f + 0.5f * u)) : __logf(1.0f - u);
}
__device__ __forceinline__ float warp4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}
__device__ __forceinline__ float warp4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}
__device__ __forceinline__ void mma_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}
__device__ __forceinline__ float eval_ld(float dot, float alpha, bool valid) {
    if (!valid || dot <= 0.0f) return 0.0f;
    float s = (dot < 1.0f) ? dot : 1.0f;
    float s2 = s * s;
    float u = alpha * (s2 * s2);
    const float hi = 1.0f - 1e-6f;
    if (u > hi) u = hi;
    return fast_log1m(u);
}

extern "C" __global__ void fl_block_decay_kernel(
    const unsigned short* __restrict__ w,
    const float* __restrict__ alpha,
    float* __restrict__ block_sum,
    int L, int Nq
) {
    int r = blockIdx.x, c = blockIdx.y;
    if (c > r) return;
    int bh = blockIdx.z;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int i0 = r * BQ, bq = (i0 + BQ <= L) ? BQ : (L - i0);
    int j0 = c * BK_FWD, bk = (j0 + BK_FWD <= L) ? BK_FWD : (L - j0);

    __shared__ __align__(4) unsigned short s_wq[BQ][DW + 2];
    __shared__ __align__(4) unsigned short s_wk[BK_FWD][DW + 2];
    __shared__ float s_alpha[BQ];
    __shared__ float s_ld[BQ][BK_FWD + 1];

    const int dw8 = DW / 8;
    for (int idx = tid; idx < BQ * dw8; idx += 128) {
        int rr = idx / dw8, d8 = (idx % dw8) * 8, gi = i0 + rr;
        uint4 v4 = (gi < L) ? *reinterpret_cast<const uint4*>(w + (bh * L + gi) * DW + d8) : make_uint4(0, 0, 0, 0);
        unsigned int* dst = reinterpret_cast<unsigned int*>(&s_wq[rr][d8]);
        dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
    }
    for (int idx = tid; idx < BK_FWD * dw8; idx += 128) {
        int cc = idx / dw8, d8 = (idx % dw8) * 8, gj = j0 + cc;
        uint4 v4 = (gj < L) ? *reinterpret_cast<const uint4*>(w + (bh * L + gj) * DW + d8) : make_uint4(0, 0, 0, 0);
        unsigned int* dst = reinterpret_cast<unsigned int*>(&s_wk[cc][d8]);
        dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
    }
    if (tid < BQ) {
        int gi = i0 + tid;
        s_alpha[tid] = (gi < L) ? alpha[bh * L + gi] : 0.0f;
    }
    __syncthreads();

    int row_a = warp * 16 + g, row_b = row_a + 8;
    int gi_a = i0 + row_a, gi_b = i0 + row_b;
    float al_a = s_alpha[row_a], al_b = s_alpha[row_b];
    unsigned wa[DW16][4];
    #pragma unroll
    for (int k = 0; k < DW16; ++k) {
        int k0 = k * 16;
        wa[k][0] = pack_bf16(s_wq[row_a][k0 + 2 * t],     s_wq[row_a][k0 + 2 * t + 1]);
        wa[k][1] = pack_bf16(s_wq[row_b][k0 + 2 * t],     s_wq[row_b][k0 + 2 * t + 1]);
        wa[k][2] = pack_bf16(s_wq[row_a][k0 + 2 * t + 8], s_wq[row_a][k0 + 2 * t + 9]);
        wa[k][3] = pack_bf16(s_wq[row_b][k0 + 2 * t + 8], s_wq[row_b][k0 + 2 * t + 9]);
    }
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int c0 = nt * 8;
        #pragma unroll
        for (int k = 0; k < DW16; ++k) {
            int k0 = k * 16;
            unsigned b0 = pack_bf16(s_wk[c0 + g][k0 + 2 * t],     s_wk[c0 + g][k0 + 2 * t + 1]);
            unsigned b1 = pack_bf16(s_wk[c0 + g][k0 + 2 * t + 8], s_wk[c0 + g][k0 + 2 * t + 9]);
            mma_bf16(d0, d1, d2, d3, wa[k][0], wa[k][1], wa[k][2], wa[k][3], b0, b1, d0, d1, d2, d3);
        }
        int col0 = c0 + 2 * t, col1 = col0 + 1;
        int gj0 = j0 + col0, gj1 = j0 + col1;
        s_ld[row_a][col0] = eval_ld(d0, al_a, gi_a < L && gj0 < L && gi_a > gj0);
        s_ld[row_a][col1] = eval_ld(d1, al_a, gi_a < L && gj1 < L && gi_a > gj1);
        s_ld[row_b][col0] = eval_ld(d2, al_b, gi_b < L && gj0 < L && gi_b > gj0);
        s_ld[row_b][col1] = eval_ld(d3, al_b, gi_b < L && gj1 < L && gi_b > gj1);
    }
    __syncthreads();
    if (tid < bk) {
        float acc = 0.0f;
        for (int s = 0; s < bq; ++s) acc += s_ld[s][tid];
        block_sum[(bh * Nq + r) * L + (j0 + tid)] = acc;
    }
}

extern "C" __global__ void fl_fwd_kernel(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const unsigned short* __restrict__ w,
    const float* __restrict__ alpha,
    const float* __restrict__ log_sig,
    const float* __restrict__ block_cum,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    int L, int Nq, float scale, int save_lse
) {
    int r = blockIdx.x, bh = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int i0 = r * BQ, bq = (i0 + BQ <= L) ? BQ : (L - i0);
    int row_a = warp * 16 + g, row_b = row_a + 8;
    int gi_a = i0 + row_a, gi_b = i0 + row_b;

    unsigned q_frag[DH16][4];
    unsigned wq_frag[DW16][4];
    float o_frag[DV8][4];
    #pragma unroll
    for (int n = 0; n < DV8; ++n) o_frag[n][0] = o_frag[n][1] = o_frag[n][2] = o_frag[n][3] = 0.0f;

    const unsigned short* qa_p = q + (bh * L + (gi_a < L ? gi_a : 0)) * DH;
    const unsigned short* qb_p = q + (bh * L + (gi_b < L ? gi_b : 0)) * DH;
    #pragma unroll
    for (int kk = 0; kk < DH16; ++kk) {
        int k0 = kk * 16;
        if (gi_a < L) {
            q_frag[kk][0] = pack_bf16(qa_p[k0 + 2 * t],     qa_p[k0 + 2 * t + 1]);
            q_frag[kk][2] = pack_bf16(qa_p[k0 + 2 * t + 8], qa_p[k0 + 2 * t + 9]);
        } else { q_frag[kk][0] = q_frag[kk][2] = 0u; }
        if (gi_b < L) {
            q_frag[kk][1] = pack_bf16(qb_p[k0 + 2 * t],     qb_p[k0 + 2 * t + 1]);
            q_frag[kk][3] = pack_bf16(qb_p[k0 + 2 * t + 8], qb_p[k0 + 2 * t + 9]);
        } else { q_frag[kk][1] = q_frag[kk][3] = 0u; }
    }
    const unsigned short* wa_p = w + (bh * L + (gi_a < L ? gi_a : 0)) * DW;
    const unsigned short* wb_p = w + (bh * L + (gi_b < L ? gi_b : 0)) * DW;
    #pragma unroll
    for (int kk = 0; kk < DW16; ++kk) {
        int k0 = kk * 16;
        if (gi_a < L) {
            wq_frag[kk][0] = pack_bf16(wa_p[k0 + 2 * t],     wa_p[k0 + 2 * t + 1]);
            wq_frag[kk][2] = pack_bf16(wa_p[k0 + 2 * t + 8], wa_p[k0 + 2 * t + 9]);
        } else { wq_frag[kk][0] = wq_frag[kk][2] = 0u; }
        if (gi_b < L) {
            wq_frag[kk][1] = pack_bf16(wb_p[k0 + 2 * t],     wb_p[k0 + 2 * t + 1]);
            wq_frag[kk][3] = pack_bf16(wb_p[k0 + 2 * t + 8], wb_p[k0 + 2 * t + 9]);
        } else { wq_frag[kk][1] = wq_frag[kk][3] = 0u; }
    }
    float al_a = (gi_a < L) ? alpha[bh * L + gi_a] : 0.0f;
    float al_b = (gi_b < L) ? alpha[bh * L + gi_b] : 0.0f;

    __shared__ __align__(4) unsigned short s_k[BK_FWD][DH + 2];
    __shared__ unsigned short s_vt[DV][BK_FWD + 2];
    __shared__ __align__(4) unsigned short s_wk[BK_FWD][DW + 2];
    __shared__ float s_bias[BQ][BK_FWD + 1];
    __shared__ float s_base[BK_FWD];
    __shared__ float s_seg_f[BK_FWD];
    __shared__ float s_wmax[2];
    __shared__ int s_skip_fwd;

    float m_a = -1e38f, l_a = 0.0f, m_b = -1e38f, l_b = 0.0f;
    const int dh8 = DH / 8, dv8 = DV / 8, dw8 = DW / 8;

    for (int c = 0; c <= r; ++c) {
        int j0 = c * BK_FWD, bk = (j0 + BK_FWD <= L) ? BK_FWD : (L - j0);
        if (tid < BK_FWD) {
            int gj = j0 + tid;
            float bv = (gj < L) ? (block_cum[(bh * Nq + r) * L + gj] + log_sig[bh * L + gj]) : -1e38f;
            s_base[tid] = bv;
            if (c < r) {
                float mx = bv;
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                if ((tid & 31) == 0) s_wmax[tid >> 5] = mx;
            }
        }
        if (c < r) {
            __syncthreads();
            if (tid == 0) s_skip_fwd = (fmaxf(s_wmax[0], s_wmax[1]) < -50.0f) ? 1 : 0;
            __syncthreads();
            if (s_skip_fwd) continue;
        }
        for (int idx = tid; idx < BK_FWD * dh8; idx += 128) {
            int cc = idx / dh8, d8 = (idx % dh8) * 8, gj = j0 + cc;
            uint4 v4 = (gj < L) ? *reinterpret_cast<const uint4*>(k + (bh * L + gj) * DH + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_k[cc][d8]);
            dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
        }
        for (int idx = tid; idx < BK_FWD * dv8; idx += 128) {
            int cc = idx / dv8, d8 = (idx % dv8) * 8, gj = j0 + cc;
            uint4 v4 = (gj < L) ? *reinterpret_cast<const uint4*>(v + (bh * L + gj) * DV + d8) : make_uint4(0, 0, 0, 0);
            s_vt[d8 + 0][cc] = (unsigned short)(v4.x & 0xFFFFu); s_vt[d8 + 1][cc] = (unsigned short)(v4.x >> 16);
            s_vt[d8 + 2][cc] = (unsigned short)(v4.y & 0xFFFFu); s_vt[d8 + 3][cc] = (unsigned short)(v4.y >> 16);
            s_vt[d8 + 4][cc] = (unsigned short)(v4.z & 0xFFFFu); s_vt[d8 + 5][cc] = (unsigned short)(v4.z >> 16);
            s_vt[d8 + 6][cc] = (unsigned short)(v4.w & 0xFFFFu); s_vt[d8 + 7][cc] = (unsigned short)(v4.w >> 16);
        }
        for (int idx = tid; idx < BK_FWD * dw8; idx += 128) {
            int cc = idx / dw8, d8 = (idx % dw8) * 8, gj = j0 + cc;
            uint4 v4 = (gj < L) ? *reinterpret_cast<const uint4*>(w + (bh * L + gj) * DW + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_wk[cc][d8]);
            dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
        }
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int c0 = nt * 8;
            #pragma unroll
            for (int kk = 0; kk < DW16; ++kk) {
                int k0 = kk * 16;
                unsigned b0 = pack_bf16(s_wk[c0 + g][k0 + 2 * t],     s_wk[c0 + g][k0 + 2 * t + 1]);
                unsigned b1 = pack_bf16(s_wk[c0 + g][k0 + 2 * t + 8], s_wk[c0 + g][k0 + 2 * t + 9]);
                mma_bf16(d0, d1, d2, d3, wq_frag[kk][0], wq_frag[kk][1], wq_frag[kk][2], wq_frag[kk][3], b0, b1, d0, d1, d2, d3);
            }
            int col0 = c0 + 2 * t, col1 = col0 + 1;
            int gj0 = j0 + col0, gj1 = j0 + col1;
            s_bias[row_a][col0] = eval_ld(d0, al_a, gi_a < L && gj0 < L && gi_a > gj0);
            s_bias[row_a][col1] = eval_ld(d1, al_a, gi_a < L && gj1 < L && gi_a > gj1);
            s_bias[row_b][col0] = eval_ld(d2, al_b, gi_b < L && gj0 < L && gi_b > gj0);
            s_bias[row_b][col1] = eval_ld(d3, al_b, gi_b < L && gj1 < L && gi_b > gj1);
        }
        __syncthreads();

        // 2-half parallel vertical prefix sum (all 128 threads active, 32 rows per thread).
        {
            int col = tid & 63, half = tid >> 6;
            if (col < bk && half == 0) {
                int s1 = (32 < bq) ? 32 : bq;
                float psum = 0.0f;
                for (int s = 0; s < s1; ++s) psum += s_bias[s][col];
                s_seg_f[col] = psum;
            }
        }
        __syncthreads();
        {
            int col = tid & 63, half = tid >> 6;
            if (col < bk) {
                int s0 = half * 32;
                int s1 = (s0 + 32 < bq) ? (s0 + 32) : bq;
                float run = s_base[col] + (half ? s_seg_f[col] : 0.0f);
                for (int s = s0; s < s1; ++s) { run += s_bias[s][col]; s_bias[s][col] = run; }
            }
        }
        __syncthreads();

        float sc[8][4];
        float tm_a = -1e38f, tm_b = -1e38f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int c0 = nt * 8;
            #pragma unroll
            for (int kk = 0; kk < DH16; ++kk) {
                int k0 = kk * 16;
                unsigned b0 = pack_bf16(s_k[c0 + g][k0 + 2 * t],     s_k[c0 + g][k0 + 2 * t + 1]);
                unsigned b1 = pack_bf16(s_k[c0 + g][k0 + 2 * t + 8], s_k[c0 + g][k0 + 2 * t + 9]);
                mma_bf16(d0, d1, d2, d3, q_frag[kk][0], q_frag[kk][1], q_frag[kk][2], q_frag[kk][3], b0, b1, d0, d1, d2, d3);
            }
            int col0 = c0 + 2 * t, col1 = col0 + 1;
            int gj0 = j0 + col0, gj1 = j0 + col1;
            sc[nt][0] = (gi_a < L && gj0 < L && gj0 <= gi_a) ? fmaf(d0, scale, s_bias[row_a][col0]) : -1e38f;
            sc[nt][1] = (gi_a < L && gj1 < L && gj1 <= gi_a) ? fmaf(d1, scale, s_bias[row_a][col1]) : -1e38f;
            sc[nt][2] = (gi_b < L && gj0 < L && gj0 <= gi_b) ? fmaf(d2, scale, s_bias[row_b][col0]) : -1e38f;
            sc[nt][3] = (gi_b < L && gj1 < L && gj1 <= gi_b) ? fmaf(d3, scale, s_bias[row_b][col1]) : -1e38f;
            tm_a = fmaxf(tm_a, fmaxf(sc[nt][0], sc[nt][1]));
            tm_b = fmaxf(tm_b, fmaxf(sc[nt][2], sc[nt][3]));
        }
        tm_a = warp4_max(tm_a); tm_b = warp4_max(tm_b);
        bool has_a = (tm_a > -1e30f), has_b = (tm_b > -1e30f);
        float mn_a = has_a ? ((m_a < -1e30f) ? tm_a : fmaxf(m_a, tm_a)) : m_a;
        float mn_b = has_b ? ((m_b < -1e30f) ? tm_b : fmaxf(m_b, tm_b)) : m_b;
        float eo_a = (m_a < -1e30f) ? 0.0f : (has_a ? __expf(m_a - mn_a) : 1.0f);
        float eo_b = (m_b < -1e30f) ? 0.0f : (has_b ? __expf(m_b - mn_b) : 1.0f);
        l_a *= eo_a; l_b *= eo_b;
        #pragma unroll
        for (int n = 0; n < DV8; ++n) { o_frag[n][0] *= eo_a; o_frag[n][1] *= eo_a; o_frag[n][2] *= eo_b; o_frag[n][3] *= eo_b; }

        float psum_a = 0.0f, psum_b = 0.0f;
        unsigned p_frag[4][4];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int n0 = kk * 2, n1 = n0 + 1;
            float p00 = (sc[n0][0] > -1e30f) ? __expf(sc[n0][0] - mn_a) : 0.0f;
            float p01 = (sc[n0][1] > -1e30f) ? __expf(sc[n0][1] - mn_a) : 0.0f;
            float p02 = (sc[n0][2] > -1e30f) ? __expf(sc[n0][2] - mn_b) : 0.0f;
            float p03 = (sc[n0][3] > -1e30f) ? __expf(sc[n0][3] - mn_b) : 0.0f;
            float p10 = (sc[n1][0] > -1e30f) ? __expf(sc[n1][0] - mn_a) : 0.0f;
            float p11 = (sc[n1][1] > -1e30f) ? __expf(sc[n1][1] - mn_a) : 0.0f;
            float p12 = (sc[n1][2] > -1e30f) ? __expf(sc[n1][2] - mn_b) : 0.0f;
            float p13 = (sc[n1][3] > -1e30f) ? __expf(sc[n1][3] - mn_b) : 0.0f;
            psum_a += p00 + p01 + p10 + p11;
            psum_b += p02 + p03 + p12 + p13;
            p_frag[kk][0] = pack_f32_to_bf16x2(p00, p01); p_frag[kk][1] = pack_f32_to_bf16x2(p02, p03);
            p_frag[kk][2] = pack_f32_to_bf16x2(p10, p11); p_frag[kk][3] = pack_f32_to_bf16x2(p12, p13);
        }
        l_a += warp4_sum(psum_a); l_b += warp4_sum(psum_b);
        m_a = mn_a; m_b = mn_b;

        #pragma unroll
        for (int n = 0; n < DV8; ++n) {
            int d0 = n * 8 + g;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int k0 = kk * 16;
                unsigned b0 = pack_bf16(s_vt[d0][k0 + 2 * t],     s_vt[d0][k0 + 2 * t + 1]);
                unsigned b1 = pack_bf16(s_vt[d0][k0 + 2 * t + 8], s_vt[d0][k0 + 2 * t + 9]);
                mma_bf16(o_frag[n][0], o_frag[n][1], o_frag[n][2], o_frag[n][3],
                         p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                         b0, b1, o_frag[n][0], o_frag[n][1], o_frag[n][2], o_frag[n][3]);
            }
        }
        __syncthreads();
    }
    if (gi_a < L) {
        float inv_a = 1.0f / l_a;
        unsigned short* oa_p = O + (bh * L + gi_a) * DV;
        #pragma unroll
        for (int n = 0; n < DV8; ++n) {
            oa_p[n * 8 + 2 * t]     = f32_to_bf16(o_frag[n][0] * inv_a);
            oa_p[n * 8 + 2 * t + 1] = f32_to_bf16(o_frag[n][1] * inv_a);
        }
        if (save_lse && t == 0) LSE[bh * L + gi_a] = m_a + __logf(l_a);
    }
    if (gi_b < L) {
        float inv_b = 1.0f / l_b;
        unsigned short* ob_p = O + (bh * L + gi_b) * DV;
        #pragma unroll
        for (int n = 0; n < DV8; ++n) {
            ob_p[n * 8 + 2 * t]     = f32_to_bf16(o_frag[n][2] * inv_b);
            ob_p[n * 8 + 2 * t + 1] = f32_to_bf16(o_frag[n][3] * inv_b);
        }
        if (save_lse && t == 0) LSE[bh * L + gi_b] = m_b + __logf(l_b);
    }
}

extern "C" __global__ void fl_bwd_fused_kernel(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const unsigned short* __restrict__ w,
    const float* __restrict__ alpha,
    const float* __restrict__ log_sig,
    const float* __restrict__ block_cum,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dw,
    float* __restrict__ dlogits,
    int L, int Nq, float scale
) {
    int bh = blockIdx.x, c = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int j0 = c * BK_BWD, bk = (j0 + BK_BWD <= L) ? BK_BWD : (L - j0);

    __shared__ __align__(4) unsigned short s_k[BK_BWD][DH + 2];
    __shared__ __align__(4) unsigned short s_v[BK_BWD][DV_K16];
    __shared__ __align__(4) unsigned short s_wk[BK_BWD][DW + 2];
    __shared__ float s_lsj[BK_BWD];
    __shared__ float s_rev_dB[BK_BWD];
    __shared__ float s_seg[4][BK_BWD];
    __shared__ int s_skip_bwd;

    __shared__ __align__(4) unsigned short s_wq[BQ][DW + 2];
    __shared__ float s_sr[BQ][BK_BWD + 1];
    __shared__ float s_dA[BQ][BK_BWD + 1];
    __shared__ unsigned short s_pt[BK_BWD][BQ + 2];
    __shared__ __align__(4) unsigned short s_buf[BQ][(DV_K16 > DH ? DV_K16 : DH) + 2];
    __shared__ float s_alpha[BQ];
    __shared__ float s_lse[BQ];
    __shared__ float s_D[BQ];

    const int dh8 = DH / 8, dv8 = DV / 8, dw8 = DW / 8;
    for (int idx = tid; idx < BK_BWD * dh8; idx += 128) {
        int cc = idx / dh8, d8 = (idx % dh8) * 8, gj = j0 + cc;
        uint4 v4 = (gj < L) ? *reinterpret_cast<const uint4*>(k + (bh * L + gj) * DH + d8) : make_uint4(0, 0, 0, 0);
        unsigned int* dst = reinterpret_cast<unsigned int*>(&s_k[cc][d8]);
        dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
    }
    for (int idx = tid; idx < BK_BWD * dv8; idx += 128) {
        int cc = idx / dv8, d8 = (idx % dv8) * 8, gj = j0 + cc;
        uint4 v4 = (gj < L) ? *reinterpret_cast<const uint4*>(v + (bh * L + gj) * DV + d8) : make_uint4(0, 0, 0, 0);
        unsigned int* dst = reinterpret_cast<unsigned int*>(&s_v[cc][d8]);
        dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
    }
    if (DV < DV_K16 && tid < BK_BWD) {
        unsigned int* dst = reinterpret_cast<unsigned int*>(&s_v[tid][DV]);
        dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
    }
    for (int idx = tid; idx < BK_BWD * dw8; idx += 128) {
        int cc = idx / dw8, d8 = (idx % dw8) * 8, gj = j0 + cc;
        uint4 v4 = (gj < L) ? *reinterpret_cast<const uint4*>(w + (bh * L + gj) * DW + d8) : make_uint4(0, 0, 0, 0);
        unsigned int* dst = reinterpret_cast<unsigned int*>(&s_wk[cc][d8]);
        dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
    }
    if (tid < BK_BWD) {
        int gj = j0 + tid;
        s_lsj[tid] = (gj < L) ? log_sig[bh * L + gj] : 0.0f;
        s_rev_dB[tid] = 0.0f;
    }
    __syncthreads();

    int w_key = warp & 1, w_half = warp >> 1, key_base = w_key * 16;
    float dv_acc[(DV8 + 1) / 2][4], dk_acc[(DH8 + 1) / 2][4], dwk_acc[(DW8 + 1) / 2][4];
    #pragma unroll
    for (int i = 0; i < (DV8 + 1) / 2; ++i) dv_acc[i][0] = dv_acc[i][1] = dv_acc[i][2] = dv_acc[i][3] = 0.0f;
    #pragma unroll
    for (int i = 0; i < (DH8 + 1) / 2; ++i) dk_acc[i][0] = dk_acc[i][1] = dk_acc[i][2] = dk_acc[i][3] = 0.0f;
    #pragma unroll
    for (int i = 0; i < (DW8 + 1) / 2; ++i) dwk_acc[i][0] = dwk_acc[i][1] = dwk_acc[i][2] = dwk_acc[i][3] = 0.0f;

    int row_a = warp * 16 + g, row_b = row_a + 8;
    const float hi = 1.0f - 1e-6f;

    // Reverse sweep over query blocks maintains running survival adjoint s_rev_dB.
    for (int r = Nq - 1; r >= c / 2; --r) {
        int i0 = r * BQ, bq = (i0 + BQ <= L) ? BQ : (L - i0);
        int gi_a = i0 + row_a, gi_b = i0 + row_b;

        if (r > c / 2) {
            if (tid < 32) {
                float sv = (tid < bk) ? (block_cum[(bh * Nq + r) * L + (j0 + tid)] + s_lsj[tid]) : -1e38f;
                float rb = (tid < bk) ? fabsf(s_rev_dB[tid]) : 0.0f;
                sv = fmaxf(sv, __shfl_xor_sync(0xffffffffu, sv, 16));
                sv = fmaxf(sv, __shfl_xor_sync(0xffffffffu, sv, 8));
                sv = fmaxf(sv, __shfl_xor_sync(0xffffffffu, sv, 4));
                sv = fmaxf(sv, __shfl_xor_sync(0xffffffffu, sv, 2));
                sv = fmaxf(sv, __shfl_xor_sync(0xffffffffu, sv, 1));
                rb = fmaxf(rb, __shfl_xor_sync(0xffffffffu, rb, 16));
                rb = fmaxf(rb, __shfl_xor_sync(0xffffffffu, rb, 8));
                rb = fmaxf(rb, __shfl_xor_sync(0xffffffffu, rb, 4));
                rb = fmaxf(rb, __shfl_xor_sync(0xffffffffu, rb, 2));
                rb = fmaxf(rb, __shfl_xor_sync(0xffffffffu, rb, 1));
                if (tid == 0) s_skip_bwd = (sv < -50.0f && rb == 0.0f) ? 1 : 0;
            }
            __syncthreads();
            if (s_skip_bwd) continue;
        }

        for (int idx = tid; idx < BQ * dw8; idx += 128) {
            int rr = idx / dw8, d8 = (idx % dw8) * 8, gi = i0 + rr;
            uint4 v4 = (gi < L) ? *reinterpret_cast<const uint4*>(w + (bh * L + gi) * DW + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_wq[rr][d8]);
            dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
        }
        for (int idx = tid; idx < BQ * dh8; idx += 128) {
            int rr = idx / dh8, d8 = (idx % dh8) * 8, gi = i0 + rr;
            uint4 v4 = (gi < L) ? *reinterpret_cast<const uint4*>(q + (bh * L + gi) * DH + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_buf[rr][d8]);
            dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
        }
        if (tid < BQ) {
            int gi = i0 + tid;
            s_alpha[tid] = (gi < L) ? alpha[bh * L + gi] : 0.0f;
            s_lse[tid]   = (gi < L) ? LSE[bh * L + gi]   : 0.0f;
            s_D[tid]     = (gi < L) ? D_vec[bh * L + gi] : 0.0f;
        }
        __syncthreads();

        float al_a = s_alpha[row_a], al_b = s_alpha[row_b];
        float lse_a = s_lse[row_a], lse_b = s_lse[row_b];
        float D_a = s_D[row_a], D_b = s_D[row_b];

        unsigned wq_f[DW16][4];
        #pragma unroll
        for (int kk = 0; kk < DW16; ++kk) {
            int k0 = kk * 16;
            wq_f[kk][0] = pack_bf16(s_wq[row_a][k0 + 2 * t],     s_wq[row_a][k0 + 2 * t + 1]);
            wq_f[kk][1] = pack_bf16(s_wq[row_b][k0 + 2 * t],     s_wq[row_b][k0 + 2 * t + 1]);
            wq_f[kk][2] = pack_bf16(s_wq[row_a][k0 + 2 * t + 8], s_wq[row_a][k0 + 2 * t + 9]);
            wq_f[kk][3] = pack_bf16(s_wq[row_b][k0 + 2 * t + 8], s_wq[row_b][k0 + 2 * t + 9]);
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int c0 = nt * 8;
            #pragma unroll
            for (int kk = 0; kk < DW16; ++kk) {
                int k0 = kk * 16;
                unsigned b0 = pack_bf16(s_wk[c0 + g][k0 + 2 * t],     s_wk[c0 + g][k0 + 2 * t + 1]);
                unsigned b1 = pack_bf16(s_wk[c0 + g][k0 + 2 * t + 8], s_wk[c0 + g][k0 + 2 * t + 9]);
                mma_bf16(d0, d1, d2, d3, wq_f[kk][0], wq_f[kk][1], wq_f[kk][2], wq_f[kk][3], b0, b1, d0, d1, d2, d3);
            }
            int col0 = c0 + 2 * t, col1 = col0 + 1;
            int gj0 = j0 + col0, gj1 = j0 + col1;
            s_sr[row_a][col0] = d0; s_sr[row_a][col1] = d1;
            s_sr[row_b][col0] = d2; s_sr[row_b][col1] = d3;
            s_dA[row_a][col0] = eval_ld(d0, al_a, gi_a < L && gj0 < L && gi_a > gj0);
            s_dA[row_a][col1] = eval_ld(d1, al_a, gi_a < L && gj1 < L && gi_a > gj1);
            s_dA[row_b][col0] = eval_ld(d2, al_b, gi_b < L && gj0 < L && gi_b > gj0);
            s_dA[row_b][col1] = eval_ld(d3, al_b, gi_b < L && gj1 < L && gi_b > gj1);
        }
        __syncthreads();

        // 4-warp parallel vertical prefix sum over s_dA (all 128 threads active, 16 rows/thread).
        {
            int col = tid & 31, seg = tid >> 5, s0 = seg * 16;
            int s1 = (s0 + 16 < bq) ? (s0 + 16) : bq;
            float psum = 0.0f;
            if (col < bk) {
                for (int s = s0; s < s1; ++s) psum += s_dA[s][col];
            }
            s_seg[seg][col] = psum;
        }
        __syncthreads();
        {
            int col = tid & 31, seg = tid >> 5, s0 = seg * 16;
            int s1 = (s0 + 16 < bq) ? (s0 + 16) : bq;
            if (col < bk) {
                int gj = j0 + col;
                float run = block_cum[(bh * Nq + r) * L + gj] + s_lsj[col];
                if (seg > 0) run += s_seg[0][col];
                if (seg > 1) run += s_seg[1][col];
                if (seg > 2) run += s_seg[2][col];
                for (int s = s0; s < s1; ++s) { run += s_dA[s][col]; s_dA[s][col] = run; }
            }
        }
        __syncthreads();

        unsigned q_f[DH16][4];
        #pragma unroll
        for (int kk = 0; kk < DH16; ++kk) {
            int k0 = kk * 16;
            q_f[kk][0] = pack_bf16(s_buf[row_a][k0 + 2 * t],     s_buf[row_a][k0 + 2 * t + 1]);
            q_f[kk][1] = pack_bf16(s_buf[row_b][k0 + 2 * t],     s_buf[row_b][k0 + 2 * t + 1]);
            q_f[kk][2] = pack_bf16(s_buf[row_a][k0 + 2 * t + 8], s_buf[row_a][k0 + 2 * t + 9]);
            q_f[kk][3] = pack_bf16(s_buf[row_b][k0 + 2 * t + 8], s_buf[row_b][k0 + 2 * t + 9]);
        }
        float p_reg[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
            int c0 = nt * 8;
            #pragma unroll
            for (int kk = 0; kk < DH16; ++kk) {
                int k0 = kk * 16;
                unsigned b0 = pack_bf16(s_k[c0 + g][k0 + 2 * t],     s_k[c0 + g][k0 + 2 * t + 1]);
                unsigned b1 = pack_bf16(s_k[c0 + g][k0 + 2 * t + 8], s_k[c0 + g][k0 + 2 * t + 9]);
                mma_bf16(qk0, qk1, qk2, qk3, q_f[kk][0], q_f[kk][1], q_f[kk][2], q_f[kk][3], b0, b1, qk0, qk1, qk2, qk3);
            }
            int col0 = c0 + 2 * t, col1 = col0 + 1;
            int gj0 = j0 + col0, gj1 = j0 + col1;
            float p0 = (gi_a < L && gj0 < L && gj0 <= gi_a) ? __expf(fmaf(qk0, scale, s_dA[row_a][col0]) - lse_a) : 0.0f;
            float p1 = (gi_a < L && gj1 < L && gj1 <= gi_a) ? __expf(fmaf(qk1, scale, s_dA[row_a][col1]) - lse_a) : 0.0f;
            float p2 = (gi_b < L && gj0 < L && gj0 <= gi_b) ? __expf(fmaf(qk2, scale, s_dA[row_b][col0]) - lse_b) : 0.0f;
            float p3 = (gi_b < L && gj1 < L && gj1 <= gi_b) ? __expf(fmaf(qk3, scale, s_dA[row_b][col1]) - lse_b) : 0.0f;
            p_reg[nt][0] = p0; p_reg[nt][1] = p1; p_reg[nt][2] = p2; p_reg[nt][3] = p3;
            s_pt[col0][row_a] = f32_to_bf16(p0); s_pt[col1][row_a] = f32_to_bf16(p1);
            s_pt[col0][row_b] = f32_to_bf16(p2); s_pt[col1][row_b] = f32_to_bf16(p3);
        }
        __syncthreads();

        for (int idx = tid; idx < BQ * dv8; idx += 128) {
            int rr = idx / dv8, d8 = (idx % dv8) * 8, gi = i0 + rr;
            uint4 v4 = (gi < L) ? *reinterpret_cast<const uint4*>(dO + (bh * L + gi) * DV + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_buf[rr][d8]);
            dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
        }
        if (DV < DV_K16 && tid < BQ) {
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_buf[tid][DV]);
            dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
        }
        __syncthreads();

        #pragma unroll
        for (int idx_n = 0; idx_n < (DV8 + 1) / 2; ++idx_n) {
            int n = idx_n * 2 + w_half;
            if (n < DV8) {
                int d_col = n * 8 + g;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k0 = kk * 16;
                    unsigned a0 = pack_bf16(s_pt[key_base + g][k0 + 2 * t],         s_pt[key_base + g][k0 + 2 * t + 1]);
                    unsigned a1 = pack_bf16(s_pt[key_base + g + 8][k0 + 2 * t],     s_pt[key_base + g + 8][k0 + 2 * t + 1]);
                    unsigned a2 = pack_bf16(s_pt[key_base + g][k0 + 2 * t + 8],     s_pt[key_base + g][k0 + 2 * t + 9]);
                    unsigned a3 = pack_bf16(s_pt[key_base + g + 8][k0 + 2 * t + 8], s_pt[key_base + g + 8][k0 + 2 * t + 9]);
                    unsigned b0 = pack_bf16(s_buf[k0 + 2 * t][d_col],     s_buf[k0 + 2 * t + 1][d_col]);
                    unsigned b1 = pack_bf16(s_buf[k0 + 2 * t + 8][d_col], s_buf[k0 + 2 * t + 9][d_col]);
                    mma_bf16(dv_acc[idx_n][0], dv_acc[idx_n][1], dv_acc[idx_n][2], dv_acc[idx_n][3],
                             a0, a1, a2, a3, b0, b1, dv_acc[idx_n][0], dv_acc[idx_n][1], dv_acc[idx_n][2], dv_acc[idx_n][3]);
                }
            }
        }
        unsigned do_f[DV16][4];
        #pragma unroll
        for (int kk = 0; kk < DV16; ++kk) {
            int k0 = kk * 16;
            do_f[kk][0] = pack_bf16(s_buf[row_a][k0 + 2 * t],     s_buf[row_a][k0 + 2 * t + 1]);
            do_f[kk][1] = pack_bf16(s_buf[row_b][k0 + 2 * t],     s_buf[row_b][k0 + 2 * t + 1]);
            do_f[kk][2] = pack_bf16(s_buf[row_a][k0 + 2 * t + 8], s_buf[row_a][k0 + 2 * t + 9]);
            do_f[kk][3] = pack_bf16(s_buf[row_b][k0 + 2 * t + 8], s_buf[row_b][k0 + 2 * t + 9]);
        }
        __syncthreads();

        float dA_s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;
            int c0 = nt * 8;
            #pragma unroll
            for (int kk = 0; kk < DV16; ++kk) {
                int k0 = kk * 16;
                unsigned b0 = pack_bf16(s_v[c0 + g][k0 + 2 * t],     s_v[c0 + g][k0 + 2 * t + 1]);
                unsigned b1 = pack_bf16(s_v[c0 + g][k0 + 2 * t + 8], s_v[c0 + g][k0 + 2 * t + 9]);
                mma_bf16(ov0, ov1, ov2, ov3, do_f[kk][0], do_f[kk][1], do_f[kk][2], do_f[kk][3], b0, b1, ov0, ov1, ov2, ov3);
            }
            int col0 = c0 + 2 * t, col1 = col0 + 1;
            float da0 = p_reg[nt][0] * (ov0 - D_a), da1 = p_reg[nt][1] * (ov1 - D_a);
            float da2 = p_reg[nt][2] * (ov2 - D_b), da3 = p_reg[nt][3] * (ov3 - D_b);
            s_dA[row_a][col0] = da0; s_dA[row_a][col1] = da1; s_dA[row_b][col0] = da2; s_dA[row_b][col1] = da3;
            dA_s[nt][0] = da0 * scale; dA_s[nt][1] = da1 * scale; dA_s[nt][2] = da2 * scale; dA_s[nt][3] = da3 * scale;
            s_pt[col0][row_a] = f32_to_bf16(dA_s[nt][0]); s_pt[col1][row_a] = f32_to_bf16(dA_s[nt][1]);
            s_pt[col0][row_b] = f32_to_bf16(dA_s[nt][2]); s_pt[col1][row_b] = f32_to_bf16(dA_s[nt][3]);
        }

        unsigned da_frag[2][4];
        da_frag[0][0] = pack_f32_to_bf16x2(dA_s[0][0], dA_s[0][1]); da_frag[0][1] = pack_f32_to_bf16x2(dA_s[0][2], dA_s[0][3]);
        da_frag[0][2] = pack_f32_to_bf16x2(dA_s[1][0], dA_s[1][1]); da_frag[0][3] = pack_f32_to_bf16x2(dA_s[1][2], dA_s[1][3]);
        da_frag[1][0] = pack_f32_to_bf16x2(dA_s[2][0], dA_s[2][1]); da_frag[1][1] = pack_f32_to_bf16x2(dA_s[2][2], dA_s[2][3]);
        da_frag[1][2] = pack_f32_to_bf16x2(dA_s[3][0], dA_s[3][1]); da_frag[1][3] = pack_f32_to_bf16x2(dA_s[3][2], dA_s[3][3]);
        #pragma unroll
        for (int n = 0; n < DH8; ++n) {
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            int d_col = n * 8 + g;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                int k0 = kk * 16;
                unsigned b0 = pack_bf16(s_k[k0 + 2 * t][d_col],     s_k[k0 + 2 * t + 1][d_col]);
                unsigned b1 = pack_bf16(s_k[k0 + 2 * t + 8][d_col], s_k[k0 + 2 * t + 9][d_col]);
                mma_bf16(q0, q1, q2, q3, da_frag[kk][0], da_frag[kk][1], da_frag[kk][2], da_frag[kk][3], b0, b1, q0, q1, q2, q3);
            }
            if (gi_a < L) {
                float* dqp = dq + (bh * L + gi_a) * DH;
                if (q0 != 0.0f) atomicAdd(dqp + n * 8 + 2 * t,     q0);
                if (q1 != 0.0f) atomicAdd(dqp + n * 8 + 2 * t + 1, q1);
            }
            if (gi_b < L) {
                float* dqp = dq + (bh * L + gi_b) * DH;
                if (q2 != 0.0f) atomicAdd(dqp + n * 8 + 2 * t,     q2);
                if (q3 != 0.0f) atomicAdd(dqp + n * 8 + 2 * t + 1, q3);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < BQ * dh8; idx += 128) {
            int rr = idx / dh8, d8 = (idx % dh8) * 8, gi = i0 + rr;
            uint4 v4 = (gi < L) ? *reinterpret_cast<const uint4*>(q + (bh * L + gi) * DH + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_buf[rr][d8]);
            dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
        }
        // 4-warp parallel reverse adjoint scan + Coupled^4 derivative (all 128 threads active).
        {
            int col = tid & 31, seg = tid >> 5, s0 = seg * 16;
            int s1 = (s0 + 16 < bq) ? (s0 + 16) : bq;
            float psum = 0.0f;
            if (col < bk) {
                for (int s = s0; s < s1; ++s) psum += s_dA[s][col];
            }
            s_seg[seg][col] = psum;
        }
        __syncthreads();
        {
            int col = tid & 31, seg = tid >> 5, s0 = seg * 16;
            int s1 = (s0 + 16 < bq) ? (s0 + 16) : bq;
            if (col < bk) {
                int gj = j0 + col;
                float rev_dB = s_rev_dB[col];
                if (seg < 3) rev_dB += s_seg[3][col];
                if (seg < 2) rev_dB += s_seg[2][col];
                if (seg < 1) rev_dB += s_seg[1][col];
                for (int s = s1 - 1; s >= s0; --s) {
                    int gi = i0 + s;
                    rev_dB += s_dA[s][col];
                    float d_sr = 0.0f, d_al = 0.0f;
                    if (gi > gj) {
                        float sr = s_sr[s][col];
                        if (sr > 0.0f) {
                            float sc = (sr < 1.0f) ? sr : 1.0f;
                            float s2 = sc * sc, s3 = s2 * sc, s4 = s2 * s2;
                            float at = s_alpha[s], u_raw = at * s4;
                            if (u_raw <= hi) {
                                float du = __fdividef(-rev_dB, 1.0f - u_raw);
                                d_al = du * s4;
                                if (sr <= 1.0f) d_sr = du * at * (4.0f * s3);
                            }
                        }
                    }
                    s_dA[s][col] = d_sr;
                    s_sr[s][col] = d_al;
                }
                for (int s = (s1 > s0 ? s1 : s0); s < s0 + 16; ++s) {
                    s_dA[s][col] = 0.0f;
                    s_sr[s][col] = 0.0f;
                }
            } else {
                for (int s = s0; s < s0 + 16; ++s) {
                    s_dA[s][col] = 0.0f;
                    s_sr[s][col] = 0.0f;
                }
            }
        }
        __syncthreads();
        if (tid < bk) {
            s_rev_dB[tid] += s_seg[0][tid] + s_seg[1][tid] + s_seg[2][tid] + s_seg[3][tid];
        }

        #pragma unroll
        for (int idx_n = 0; idx_n < (DH8 + 1) / 2; ++idx_n) {
            int n = idx_n * 2 + w_half;
            if (n < DH8) {
                int d_col = n * 8 + g;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k0 = kk * 16;
                    unsigned a0 = pack_bf16(s_pt[key_base + g][k0 + 2 * t],         s_pt[key_base + g][k0 + 2 * t + 1]);
                    unsigned a1 = pack_bf16(s_pt[key_base + g + 8][k0 + 2 * t],     s_pt[key_base + g + 8][k0 + 2 * t + 1]);
                    unsigned a2 = pack_bf16(s_pt[key_base + g][k0 + 2 * t + 8],     s_pt[key_base + g][k0 + 2 * t + 9]);
                    unsigned a3 = pack_bf16(s_pt[key_base + g + 8][k0 + 2 * t + 8], s_pt[key_base + g + 8][k0 + 2 * t + 9]);
                    unsigned b0 = pack_bf16(s_buf[k0 + 2 * t][d_col],     s_buf[k0 + 2 * t + 1][d_col]);
                    unsigned b1 = pack_bf16(s_buf[k0 + 2 * t + 8][d_col], s_buf[k0 + 2 * t + 9][d_col]);
                    mma_bf16(dk_acc[idx_n][0], dk_acc[idx_n][1], dk_acc[idx_n][2], dk_acc[idx_n][3],
                             a0, a1, a2, a3, b0, b1, dk_acc[idx_n][0], dk_acc[idx_n][1], dk_acc[idx_n][2], dk_acc[idx_n][3]);
                }
            }
        }
        #pragma unroll
        for (int idx_n = 0; idx_n < (DW8 + 1) / 2; ++idx_n) {
            int n = idx_n * 2 + w_half;
            if (n < DW8) {
                int d_col = n * 8 + g;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k0 = kk * 16;
                    unsigned a0 = pack_f32_to_bf16x2(s_dA[k0 + 2 * t][key_base + g],         s_dA[k0 + 2 * t + 1][key_base + g]);
                    unsigned a1 = pack_f32_to_bf16x2(s_dA[k0 + 2 * t][key_base + g + 8],     s_dA[k0 + 2 * t + 1][key_base + g + 8]);
                    unsigned a2 = pack_f32_to_bf16x2(s_dA[k0 + 2 * t + 8][key_base + g],     s_dA[k0 + 2 * t + 9][key_base + g]);
                    unsigned a3 = pack_f32_to_bf16x2(s_dA[k0 + 2 * t + 8][key_base + g + 8], s_dA[k0 + 2 * t + 9][key_base + g + 8]);
                    unsigned b0 = pack_bf16(s_wq[k0 + 2 * t][d_col],     s_wq[k0 + 2 * t + 1][d_col]);
                    unsigned b1 = pack_bf16(s_wq[k0 + 2 * t + 8][d_col], s_wq[k0 + 2 * t + 9][d_col]);
                    mma_bf16(dwk_acc[idx_n][0], dwk_acc[idx_n][1], dwk_acc[idx_n][2], dwk_acc[idx_n][3],
                             a0, a1, a2, a3, b0, b1, dwk_acc[idx_n][0], dwk_acc[idx_n][1], dwk_acc[idx_n][2], dwk_acc[idx_n][3]);
                }
            }
        }
        unsigned dsr_f[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k0 = kk * 16;
            dsr_f[kk][0] = pack_f32_to_bf16x2(s_dA[row_a][k0 + 2 * t],     s_dA[row_a][k0 + 2 * t + 1]);
            dsr_f[kk][1] = pack_f32_to_bf16x2(s_dA[row_b][k0 + 2 * t],     s_dA[row_b][k0 + 2 * t + 1]);
            dsr_f[kk][2] = pack_f32_to_bf16x2(s_dA[row_a][k0 + 2 * t + 8], s_dA[row_a][k0 + 2 * t + 9]);
            dsr_f[kk][3] = pack_f32_to_bf16x2(s_dA[row_b][k0 + 2 * t + 8], s_dA[row_b][k0 + 2 * t + 9]);
        }
        #pragma unroll
        for (int n = 0; n < DW8; ++n) {
            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            int d_col = n * 8 + g;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                int k0 = kk * 16;
                unsigned b0 = pack_bf16(s_wk[k0 + 2 * t][d_col],     s_wk[k0 + 2 * t + 1][d_col]);
                unsigned b1 = pack_bf16(s_wk[k0 + 2 * t + 8][d_col], s_wk[k0 + 2 * t + 9][d_col]);
                mma_bf16(w0, w1, w2, w3, dsr_f[kk][0], dsr_f[kk][1], dsr_f[kk][2], dsr_f[kk][3], b0, b1, w0, w1, w2, w3);
            }
            if (gi_a < L) {
                float* dwp = dw + (bh * L + gi_a) * DW;
                if (w0 != 0.0f) atomicAdd(dwp + n * 8 + 2 * t,     w0);
                if (w1 != 0.0f) atomicAdd(dwp + n * 8 + 2 * t + 1, w1);
            }
            if (gi_b < L) {
                float* dwp = dw + (bh * L + gi_b) * DW;
                if (w2 != 0.0f) atomicAdd(dwp + n * 8 + 2 * t,     w2);
                if (w3 != 0.0f) atomicAdd(dwp + n * 8 + 2 * t + 1, w3);
            }
        }
        int q_row = tid >> 1, q_half = tid & 1;
        float da_part = 0.0f;
        if (q_row < bq) {
            int c_s = q_half * 16;
            #pragma unroll
            for (int u = 0; u < 16; ++u) { int cc = c_s + u; if (cc < bk) da_part += s_sr[q_row][cc]; }
        }
        da_part += __shfl_xor_sync(0xffffffffu, da_part, 1);
        if (q_row < bq && q_half == 0 && da_part != 0.0f) {
            float ai = s_alpha[q_row];
            atomicAdd(dlogits + bh * L + (i0 + q_row), da_part * ai * (1.0f - ai));
        }
        __syncthreads();
    }

    if (tid < bk) {
        int gj = j0 + tid;
        float aj = alpha[bh * L + gj];
        atomicAdd(dlogits + bh * L + gj, s_rev_dB[tid] * (1.0f - aj));
    }
    int gj_a = j0 + key_base + g, gj_b = j0 + key_base + g + 8;
    #pragma unroll
    for (int idx_n = 0; idx_n < (DV8 + 1) / 2; ++idx_n) {
        int n = idx_n * 2 + w_half;
        if (n < DV8) {
            if (gj_a < L) { float* p = dv + (bh * L + gj_a) * DV; p[n * 8 + 2 * t] = dv_acc[idx_n][0]; p[n * 8 + 2 * t + 1] = dv_acc[idx_n][1]; }
            if (gj_b < L) { float* p = dv + (bh * L + gj_b) * DV; p[n * 8 + 2 * t] = dv_acc[idx_n][2]; p[n * 8 + 2 * t + 1] = dv_acc[idx_n][3]; }
        }
    }
    #pragma unroll
    for (int idx_n = 0; idx_n < (DH8 + 1) / 2; ++idx_n) {
        int n = idx_n * 2 + w_half;
        if (n < DH8) {
            if (gj_a < L) { float* p = dk + (bh * L + gj_a) * DH; p[n * 8 + 2 * t] = dk_acc[idx_n][0]; p[n * 8 + 2 * t + 1] = dk_acc[idx_n][1]; }
            if (gj_b < L) { float* p = dk + (bh * L + gj_b) * DH; p[n * 8 + 2 * t] = dk_acc[idx_n][2]; p[n * 8 + 2 * t + 1] = dk_acc[idx_n][3]; }
        }
    }
    #pragma unroll
    for (int idx_n = 0; idx_n < (DW8 + 1) / 2; ++idx_n) {
        int n = idx_n * 2 + w_half;
        if (n < DW8) {
            if (gj_a < L) { float* p = dw + (bh * L + gj_a) * DW; atomicAdd(p + n * 8 + 2 * t, dwk_acc[idx_n][0]); atomicAdd(p + n * 8 + 2 * t + 1, dwk_acc[idx_n][1]); }
            if (gj_b < L) { float* p = dw + (bh * L + gj_b) * DW; atomicAdd(p + n * 8 + 2 * t, dwk_acc[idx_n][2]); atomicAdd(p + n * 8 + 2 * t + 1, dwk_acc[idx_n][3]); }
        }
    }
}
"""
    )


def _fp32_fallback_src(DH: int, DV: int, DW: int) -> str:
    assert DH % 4 == 0 and DV % 4 == 0 and DW % 4 == 0
    return (
        f"#define DH {DH}\n#define DV {DV}\n#define DW {DW}\n"
        f"#define DH4 {DH // 4}\n#define DV4 {DV // 4}\n#define DW4 {DW // 4}\n"
        f"#define BQ 32\n#define BK 32\n"
        + r"""
__device__ __forceinline__ float warp4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}
__device__ __forceinline__ float fast_log1m(float u) {
    return (u < 1e-3f) ? (-u * (1.0f + 0.5f * u)) : __logf(1.0f - u);
}

extern "C" __global__ void fl_f32_block_decay_kernel(
    const float* __restrict__ w,
    const float* __restrict__ alpha,
    float* __restrict__ block_sum,
    int L, int Nq
) {
    int r = blockIdx.x, c = blockIdx.y;
    if (c > r) return;
    int bh = blockIdx.z, tid = threadIdx.x;
    int i0 = r * BQ, bq = (i0 + BQ <= L) ? BQ : (L - i0);
    int j = c * BK + tid;

    __shared__ float s_wq[BQ][DW];
    __shared__ float s_alpha[BQ];
    int base_w = bh * L * DW;
    if (tid < bq) {
        const float* wp = w + base_w + (i0 + tid) * DW;
        #pragma unroll
        for (int d = 0; d < DW; ++d) s_wq[tid][d] = wp[d];
        s_alpha[tid] = alpha[bh * L + i0 + tid];
    }
    __syncwarp();
    if (j >= L) return;

    float wk_reg[DW];
    const float* wkp = w + base_w + j * DW;
    #pragma unroll
    for (int d = 0; d < DW; ++d) wk_reg[d] = wkp[d];

    int t_start = (c == r) ? (tid + 1) : 0;
    float acc = 0.0f;
    const float clamp_hi = 1.0f - 1e-6f;
    for (int t = t_start; t < bq; ++t) {
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < DW; ++d) dot = fmaf(s_wq[t][d], wk_reg[d], dot);
        if (dot > 0.0f) {
            float s = (dot < 1.0f) ? dot : 1.0f;
            float s2 = s * s;
            float u = s_alpha[t] * (s2 * s2);
            if (u > clamp_hi) u = clamp_hi;
            acc += fast_log1m(u);
        }
    }
    block_sum[(bh * Nq + r) * L + j] = acc;
}

extern "C" __global__ void fl_f32_fwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ alpha,
    const float* __restrict__ log_sig,
    const float* __restrict__ block_cum,
    float* __restrict__ O,
    float* __restrict__ LSE,
    int L, int Nq, float scale, int save_lse
) {
    int r = blockIdx.x, bh = blockIdx.y;
    int tid = threadIdx.x, lane = tid & 3, row = tid >> 2;
    int i0 = r * BQ, bq = (i0 + BQ <= L) ? BQ : (L - i0);
    int i = i0 + row;
    bool valid_i = (i < L);

    float q_reg[DH4], w_reg[DW4], o_reg[DV4];
    #pragma unroll
    for (int m = 0; m < DV4; ++m) o_reg[m] = 0.0f;
    if (valid_i) {
        const float* qp = q + (bh * L + i) * DH;
        const float* wp = w + (bh * L + i) * DW;
        #pragma unroll
        for (int m = 0; m < DH4; ++m) q_reg[m] = qp[lane + 4 * m];
        #pragma unroll
        for (int m = 0; m < DW4; ++m) w_reg[m] = wp[lane + 4 * m];
    } else {
        #pragma unroll
        for (int m = 0; m < DH4; ++m) q_reg[m] = 0.0f;
        #pragma unroll
        for (int m = 0; m < DW4; ++m) w_reg[m] = 0.0f;
    }
    float alpha_i = valid_i ? alpha[bh * L + i] : 0.0f;

    __shared__ float s_k[BK][DH], s_v[BK][DV], s_w[BK][DW];
    __shared__ float s_bias[BQ][BK + 1], s_base[BK];
    float m_val = -1e38f, l_val = 0.0f;
    const float clamp_hi = 1.0f - 1e-6f;

    for (int c = 0; c <= r; ++c) {
        int j0 = c * BK, bk = (j0 + BK <= L) ? BK : (L - j0);
        if (row < bk) {
            int j = j0 + row;
            const float* kp = k + (bh * L + j) * DH;
            const float* vp = v + (bh * L + j) * DV;
            const float* wp = w + (bh * L + j) * DW;
            #pragma unroll
            for (int m = 0; m < DH4; ++m) s_k[row][lane + 4 * m] = kp[lane + 4 * m];
            #pragma unroll
            for (int m = 0; m < DV4; ++m) s_v[row][lane + 4 * m] = vp[lane + 4 * m];
            #pragma unroll
            for (int m = 0; m < DW4; ++m) s_w[row][lane + 4 * m] = wp[lane + 4 * m];
            if (lane == 0) s_base[row] = block_cum[(bh * Nq + r) * L + j] + log_sig[bh * L + j];
        }
        __syncthreads();

        for (int j = 0; j < bk; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int m = 0; m < DW4; ++m) dot = fmaf(w_reg[m], s_w[j][lane + 4 * m], dot);
            dot = warp4_sum(dot);
            if (lane == 0) {
                float ld = 0.0f;
                if (valid_i && !(c == r && row <= j) && dot > 0.0f) {
                    float s = (dot < 1.0f) ? dot : 1.0f;
                    float s2 = s * s;
                    float u = alpha_i * (s2 * s2);
                    if (u > clamp_hi) u = clamp_hi;
                    ld = fast_log1m(u);
                }
                s_bias[row][j] = ld;
            }
        }
        __syncthreads();

        if (tid < bk) {
            float run = s_base[tid];
            for (int t = 0; t < bq; ++t) { run += s_bias[t][tid]; s_bias[t][tid] = run; }
        }
        __syncthreads();

        float sc[BK];
        float tile_m = -1e38f;
        for (int j = 0; j < bk; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int m = 0; m < DH4; ++m) dot = fmaf(q_reg[m], s_k[j][lane + 4 * m], dot);
            dot = warp4_sum(dot);
            bool active = valid_i && !(c == r && j > row);
            float s_val = active ? fmaf(dot, scale, s_bias[row][j]) : -1e38f;
            sc[j] = s_val;
            if (active && s_val > tile_m) tile_m = s_val;
        }
        if (valid_i) {
            float m_new = (c == 0) ? tile_m : ((m_val > tile_m) ? m_val : tile_m);
            float exp_old = (c == 0) ? 0.0f : __expf(m_val - m_new);
            l_val *= exp_old;
            #pragma unroll
            for (int m = 0; m < DV4; ++m) o_reg[m] *= exp_old;
            int j_max = (c == r) ? (row + 1) : bk;
            for (int j = 0; j < j_max; ++j) {
                float pj = __expf(sc[j] - m_new);
                l_val += pj;
                #pragma unroll
                for (int m = 0; m < DV4; ++m) o_reg[m] = fmaf(pj, s_v[j][lane + 4 * m], o_reg[m]);
            }
            m_val = m_new;
        }
        __syncthreads();
    }

    if (valid_i) {
        float inv_l = 1.0f / l_val;
        float* op = O + (bh * L + i) * DV;
        #pragma unroll
        for (int m = 0; m < DV4; ++m) op[lane + 4 * m] = o_reg[m] * inv_l;
        if (save_lse && lane == 0) LSE[bh * L + i] = m_val + logf(l_val);
    }
}

extern "C" __global__ void fl_f32_bwd_dq_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ alpha,
    const float* __restrict__ log_sig,
    const float* __restrict__ block_cum,
    const float* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dq,
    float* __restrict__ dB_block_sum,
    int L, int Nq, float scale
) {
    int r = blockIdx.x, bh = blockIdx.y;
    int tid = threadIdx.x, lane = tid & 3, row = tid >> 2;
    int i0 = r * BQ, bq = (i0 + BQ <= L) ? BQ : (L - i0);
    int i = i0 + row;
    bool valid_i = (i < L);

    float q_reg[DH4], dO_reg[DV4], w_reg[DW4], dq_reg[DH4];
    #pragma unroll
    for (int m = 0; m < DH4; ++m) dq_reg[m] = 0.0f;
    if (valid_i) {
        const float* qp = q + (bh * L + i) * DH;
        const float* dop = dO + (bh * L + i) * DV;
        const float* wp = w + (bh * L + i) * DW;
        #pragma unroll
        for (int m = 0; m < DH4; ++m) q_reg[m] = qp[lane + 4 * m];
        #pragma unroll
        for (int m = 0; m < DV4; ++m) dO_reg[m] = dop[lane + 4 * m];
        #pragma unroll
        for (int m = 0; m < DW4; ++m) w_reg[m] = wp[lane + 4 * m];
    } else {
        #pragma unroll
        for (int m = 0; m < DH4; ++m) q_reg[m] = 0.0f;
        #pragma unroll
        for (int m = 0; m < DV4; ++m) dO_reg[m] = 0.0f;
        #pragma unroll
        for (int m = 0; m < DW4; ++m) w_reg[m] = 0.0f;
    }
    float alpha_i = valid_i ? alpha[bh * L + i] : 0.0f;
    float lse_i = valid_i ? LSE[bh * L + i] : 0.0f;
    float D_i = valid_i ? D_vec[bh * L + i] : 0.0f;

    __shared__ float s_k[BK][DH], s_v[BK][DV], s_w[BK][DW];
    __shared__ float s_bias[BQ][BK + 1], s_base[BK];
    const float clamp_hi = 1.0f - 1e-6f;

    for (int c = 0; c <= r; ++c) {
        int j0 = c * BK, bk = (j0 + BK <= L) ? BK : (L - j0);
        if (row < bk) {
            int j = j0 + row;
            const float* kp = k + (bh * L + j) * DH;
            const float* vp = v + (bh * L + j) * DV;
            const float* wp = w + (bh * L + j) * DW;
            #pragma unroll
            for (int m = 0; m < DH4; ++m) s_k[row][lane + 4 * m] = kp[lane + 4 * m];
            #pragma unroll
            for (int m = 0; m < DV4; ++m) s_v[row][lane + 4 * m] = vp[lane + 4 * m];
            #pragma unroll
            for (int m = 0; m < DW4; ++m) s_w[row][lane + 4 * m] = wp[lane + 4 * m];
            if (lane == 0) s_base[row] = block_cum[(bh * Nq + r) * L + j] + log_sig[bh * L + j];
        }
        __syncthreads();

        for (int j = 0; j < bk; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int m = 0; m < DW4; ++m) dot = fmaf(w_reg[m], s_w[j][lane + 4 * m], dot);
            dot = warp4_sum(dot);
            if (lane == 0) {
                float ld = 0.0f;
                if (valid_i && !(c == r && row <= j) && dot > 0.0f) {
                    float s = (dot < 1.0f) ? dot : 1.0f;
                    float s2 = s * s;
                    float u = alpha_i * (s2 * s2);
                    if (u > clamp_hi) u = clamp_hi;
                    ld = fast_log1m(u);
                }
                s_bias[row][j] = ld;
            }
        }
        __syncthreads();

        if (tid < bk) {
            float run = s_base[tid];
            for (int t = 0; t < bq; ++t) { run += s_bias[t][tid]; s_bias[t][tid] = run; }
        }
        __syncthreads();

        for (int j = 0; j < bk; ++j) {
            float dot_qk = 0.0f, dot_ov = 0.0f;
            #pragma unroll
            for (int m = 0; m < DH4; ++m) dot_qk = fmaf(q_reg[m], s_k[j][lane + 4 * m], dot_qk);
            dot_qk = warp4_sum(dot_qk);
            #pragma unroll
            for (int m = 0; m < DV4; ++m) dot_ov = fmaf(dO_reg[m], s_v[j][lane + 4 * m], dot_ov);
            dot_ov = warp4_sum(dot_ov);
            float dA_val = 0.0f;
            if (valid_i && !(c == r && j > row)) {
                float p = __expf(fmaf(dot_qk, scale, s_bias[row][j]) - lse_i);
                dA_val = p * (dot_ov - D_i);
                float dA_s = dA_val * scale;
                #pragma unroll
                for (int m = 0; m < DH4; ++m) dq_reg[m] = fmaf(dA_s, s_k[j][lane + 4 * m], dq_reg[m]);
            }
            if (lane == 0) s_bias[row][j] = dA_val;
        }
        __syncthreads();

        if (tid < bk) {
            float csum = 0.0f;
            for (int t = 0; t < bq; ++t) csum += s_bias[t][tid];
            dB_block_sum[(bh * Nq + r) * L + (j0 + tid)] = csum;
        }
        __syncthreads();
    }

    if (valid_i) {
        float* dqp = dq + (bh * L + i) * DH;
        #pragma unroll
        for (int m = 0; m < DH4; ++m) dqp[lane + 4 * m] = dq_reg[m];
    }
}

extern "C" __global__ void fl_f32_bwd_dkv_dw_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ alpha,
    const float* __restrict__ log_sig,
    const float* __restrict__ block_cum,
    const float* __restrict__ grad_cum,
    const float* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dw,
    float* __restrict__ dlogits,
    int L, int Nq, float scale
) {
    int c = blockIdx.x, bh = blockIdx.y;
    int tid = threadIdx.x, lane = tid & 3, col = tid >> 2;
    int j0 = c * BK, bk = (j0 + BK <= L) ? BK : (L - j0);
    int j = j0 + col;
    bool valid_j = (j < L);

    float k_reg[DH4], v_reg[DV4], w_reg[DW4];
    float dk_reg[DH4], dv_reg[DV4], dwk_reg[DW4];
    #pragma unroll
    for (int m = 0; m < DH4; ++m) dk_reg[m] = 0.0f;
    #pragma unroll
    for (int m = 0; m < DV4; ++m) dv_reg[m] = 0.0f;
    #pragma unroll
    for (int m = 0; m < DW4; ++m) dwk_reg[m] = 0.0f;

    __shared__ float s_wk[BK][DW];
    if (valid_j) {
        const float* kp = k + (bh * L + j) * DH;
        const float* vp = v + (bh * L + j) * DV;
        const float* wp = w + (bh * L + j) * DW;
        #pragma unroll
        for (int m = 0; m < DH4; ++m) k_reg[m] = kp[lane + 4 * m];
        #pragma unroll
        for (int m = 0; m < DV4; ++m) v_reg[m] = vp[lane + 4 * m];
        #pragma unroll
        for (int m = 0; m < DW4; ++m) { float wv = wp[lane + 4 * m]; w_reg[m] = wv; s_wk[col][lane + 4 * m] = wv; }
    } else {
        #pragma unroll
        for (int m = 0; m < DH4; ++m) k_reg[m] = 0.0f;
        #pragma unroll
        for (int m = 0; m < DV4; ++m) v_reg[m] = 0.0f;
        #pragma unroll
        for (int m = 0; m < DW4; ++m) { w_reg[m] = 0.0f; s_wk[col][lane + 4 * m] = 0.0f; }
    }
    float log_sig_j = valid_j ? log_sig[bh * L + j] : 0.0f;

    __shared__ float s_q[BQ][DH], s_dO[BQ][DV], s_wq[BQ][DW];
    __shared__ float s_lse[BQ], s_D[BQ], s_alpha[BQ];
    __shared__ float s_dA[BQ][BK + 1], s_sr[BQ][BK + 1];
    const float clamp_hi = 1.0f - 1e-6f;

    for (int r = c; r < Nq; ++r) {
        int i0 = r * BQ, bq = (i0 + BQ <= L) ? BQ : (L - i0);
        if (col < bq) {
            int i = i0 + col;
            const float* qp = q + (bh * L + i) * DH;
            const float* dop = dO + (bh * L + i) * DV;
            const float* wp = w + (bh * L + i) * DW;
            #pragma unroll
            for (int m = 0; m < DH4; ++m) s_q[col][lane + 4 * m] = qp[lane + 4 * m];
            #pragma unroll
            for (int m = 0; m < DV4; ++m) s_dO[col][lane + 4 * m] = dop[lane + 4 * m];
            #pragma unroll
            for (int m = 0; m < DW4; ++m) s_wq[col][lane + 4 * m] = wp[lane + 4 * m];
            if (lane == 0) {
                s_lse[col] = LSE[bh * L + i];
                s_D[col] = D_vec[bh * L + i];
                s_alpha[col] = alpha[bh * L + i];
            }
        }
        __syncthreads();

        float run_bias = valid_j ? (block_cum[(bh * Nq + r) * L + j] + log_sig_j) : 0.0f;
        for (int t = 0; t < bq; ++t) {
            float dot_w = 0.0f, dot_qk = 0.0f, dot_ov = 0.0f;
            #pragma unroll
            for (int m = 0; m < DW4; ++m) dot_w = fmaf(s_wq[t][lane + 4 * m], w_reg[m], dot_w);
            dot_w = warp4_sum(dot_w);
            #pragma unroll
            for (int m = 0; m < DH4; ++m) dot_qk = fmaf(s_q[t][lane + 4 * m], k_reg[m], dot_qk);
            dot_qk = warp4_sum(dot_qk);
            #pragma unroll
            for (int m = 0; m < DV4; ++m) dot_ov = fmaf(s_dO[t][lane + 4 * m], v_reg[m], dot_ov);
            dot_ov = warp4_sum(dot_ov);

            if (valid_j && !(c == r && t <= col) && dot_w > 0.0f) {
                float s = (dot_w < 1.0f) ? dot_w : 1.0f;
                float s2 = s * s;
                float u = s_alpha[t] * (s2 * s2);
                if (u > clamp_hi) u = clamp_hi;
                run_bias += fast_log1m(u);
            }
            float dA_val = 0.0f;
            if (valid_j && !(c == r && col > t)) {
                float p = __expf(fmaf(dot_qk, scale, run_bias) - s_lse[t]);
                dA_val = p * (dot_ov - s_D[t]);
                #pragma unroll
                for (int m = 0; m < DV4; ++m) dv_reg[m] = fmaf(p, s_dO[t][lane + 4 * m], dv_reg[m]);
                float dA_s = dA_val * scale;
                #pragma unroll
                for (int m = 0; m < DH4; ++m) dk_reg[m] = fmaf(dA_s, s_q[t][lane + 4 * m], dk_reg[m]);
            }
            if (lane == 0) { s_dA[t][col] = dA_val; s_sr[t][col] = dot_w; }
        }

        if (valid_j) {
            float rev_dB = grad_cum[(bh * Nq + r) * L + j];
            for (int t = bq - 1; t >= 0; --t) {
                rev_dB += s_dA[t][col];
                float d_sr = 0.0f, d_al = 0.0f;
                if (!(c == r && t <= col)) {
                    float sr = s_sr[t][col];
                    if (sr > 0.0f) {
                        float sc = (sr < 1.0f) ? sr : 1.0f;
                        float s2 = sc * sc, s3 = s2 * sc, s4 = s2 * s2;
                        float at = s_alpha[t], u_raw = at * s4;
                        if (u_raw <= clamp_hi) {
                            float du = -rev_dB / (1.0f - u_raw);
                            d_al = du * s4;
                            if (sr <= 1.0f) d_sr = du * at * (4.0f * s3);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < DW4; ++m) dwk_reg[m] = fmaf(d_sr, s_wq[t][lane + 4 * m], dwk_reg[m]);
                if (lane == 0) { s_dA[t][col] = d_sr; s_sr[t][col] = d_al; }
            }
        } else {
            for (int t = 0; t < bq; ++t) if (lane == 0) { s_dA[t][col] = 0.0f; s_sr[t][col] = 0.0f; }
        }
        __syncthreads();

        if (col < bq) {
            int i = i0 + col;
            float dwq_part[DW4];
            #pragma unroll
            for (int m = 0; m < DW4; ++m) dwq_part[m] = 0.0f;
            float da_sum = 0.0f;
            for (int k_idx = 0; k_idx < bk; ++k_idx) {
                float dsr = s_dA[col][k_idx];
                #pragma unroll
                for (int m = 0; m < DW4; ++m) dwq_part[m] = fmaf(dsr, s_wk[k_idx][lane + 4 * m], dwq_part[m]);
                if (lane == 0) da_sum += s_sr[col][k_idx];
            }
            float* dwp = dw + (bh * L + i) * DW;
            #pragma unroll
            for (int m = 0; m < DW4; ++m) atomicAdd(dwp + lane + 4 * m, dwq_part[m]);
            if (lane == 0 && da_sum != 0.0f) {
                float ai = s_alpha[col];
                atomicAdd(dlogits + bh * L + i, da_sum * ai * (1.0f - ai));
            }
        }
        __syncthreads();
    }

    if (valid_j) {
        float* dkp = dk + (bh * L + j) * DH;
        float* dvp = dv + (bh * L + j) * DV;
        float* dwp = dw + (bh * L + j) * DW;
        #pragma unroll
        for (int m = 0; m < DH4; ++m) dkp[lane + 4 * m] = dk_reg[m];
        #pragma unroll
        for (int m = 0; m < DV4; ++m) dvp[lane + 4 * m] = dv_reg[m];
        #pragma unroll
        for (int m = 0; m < DW4; ++m) atomicAdd(dwp + lane + 4 * m, dwk_reg[m]);
    }
}
"""
    )


class _FlashLedgerBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, w, logits):
        with torch.autocast(q.device.type, enabled=False):
            q_c = q.to(torch.bfloat16).contiguous()
            k_c = k.to(torch.bfloat16).contiguous()
            v_c = v.to(torch.bfloat16).contiguous()
            w_c = w.to(torch.bfloat16).contiguous()
            logits_c = logits.float().contiguous()

            b, h, seq_len, dh = q_c.shape
            dv, dw = v_c.shape[-1], w_c.shape[-1]
            bh = b * h
            nq = (seq_len + 63) // 64
            scale = 1.0 / math.sqrt(dh)

            alpha = torch.sigmoid(logits_c)
            log_sig = F.logsigmoid(logits_c)
            block_sum = torch.zeros((bh, nq, seq_len), device=q.device, dtype=torch.float32)

            mod = nr.compile_cuda(_bf16_tc_src(dh, dv, dw), f"flash_ledger_bf16_d{dh}_v{dv}_w{dw}.cu")
            mod.launch("fl_block_decay_kernel", (nq, nq, bh), 128, [w_c, alpha, block_sum, seq_len, nq])

            block_cum = torch.zeros_like(block_sum)
            if nq > 1:
                block_cum[:, 1:] = block_sum[:, :-1].cumsum(dim=1)

            need_grad = ctx.needs_input_grad and any(ctx.needs_input_grad)
            out = torch.empty((b, h, seq_len, dv), device=q.device, dtype=torch.bfloat16)
            lse = torch.empty((b, h, seq_len), device=q.device, dtype=torch.float32) if need_grad else alpha
            mod.launch(
                "fl_fwd_kernel", (nq, bh), 128,
                [q_c, k_c, v_c, w_c, alpha, log_sig, block_cum, out, lse, seq_len, nq, scale, int(need_grad)],
            )
            if need_grad:
                ctx.save_for_backward(q_c, k_c, v_c, w_c, alpha, log_sig, block_cum, out, lse)
                ctx.meta = (dh, dv, dw, q.dtype, w.dtype)
            return out.to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        with torch.autocast(do.device.type, enabled=False):
            q_c, k_c, v_c, w_c, alpha, log_sig, block_cum, out, lse = ctx.saved_tensors
            dh, dv, dw, orig_dtype, w_dtype = ctx.meta
            do_c = do.to(torch.bfloat16).contiguous()

            b, h, seq_len, _ = q_c.shape
            bh = b * h
            nq = (seq_len + 63) // 64
            nk_bwd = (seq_len + 31) // 32
            scale = 1.0 / math.sqrt(dh)

            d_vec = (do_c.float() * out.float()).sum(dim=-1).contiguous()
            dq = torch.zeros((b, h, seq_len, dh), device=q_c.device, dtype=torch.float32)
            dk = torch.empty((b, h, seq_len, dh), device=q_c.device, dtype=torch.float32)
            dv_t = torch.empty((b, h, seq_len, dv), device=q_c.device, dtype=torch.float32)
            dw_t = torch.zeros((b, h, seq_len, dw), device=q_c.device, dtype=torch.float32)
            dlogits = torch.zeros((b, h, seq_len), device=q_c.device, dtype=torch.float32)

            mod = nr.compile_cuda(_bf16_tc_src(dh, dv, dw), f"flash_ledger_bf16_d{dh}_v{dv}_w{dw}.cu")
            mod.launch(
                "fl_bwd_fused_kernel", (bh, nk_bwd), 128,
                [
                    q_c, k_c, v_c, w_c, alpha, log_sig, block_cum,
                    do_c, lse, d_vec, dq, dk, dv_t, dw_t, dlogits, seq_len, nq, scale,
                ],
            )
            return dq.to(orig_dtype), dk.to(orig_dtype), dv_t.to(orig_dtype), dw_t.to(w_dtype), dlogits


class _FlashLedgerFP32Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, w, logits):
        with torch.autocast(q.device.type, enabled=False):
            q_c = q.float().contiguous()
            k_c = k.float().contiguous()
            v_c = v.float().contiguous()
            w_c = w.float().contiguous()
            logits_c = logits.float().contiguous()

            b, h, seq_len, dh = q_c.shape
            dv, dw = v_c.shape[-1], w_c.shape[-1]
            bh = b * h
            nq = (seq_len + 31) // 32
            scale = 1.0 / math.sqrt(dh)

            alpha = torch.sigmoid(logits_c)
            log_sig = F.logsigmoid(logits_c)
            block_sum = torch.zeros((bh, nq, seq_len), device=q.device, dtype=torch.float32)

            mod = nr.compile_cuda(_fp32_fallback_src(dh, dv, dw), f"flash_ledger_f32_d{dh}_v{dv}_w{dw}.cu")
            mod.launch("fl_f32_block_decay_kernel", (nq, nq, bh), 32, [w_c, alpha, block_sum, seq_len, nq])

            block_cum = torch.zeros_like(block_sum)
            if nq > 1:
                block_cum[:, 1:] = block_sum[:, :-1].cumsum(dim=1)

            need_grad = ctx.needs_input_grad and any(ctx.needs_input_grad)
            out = torch.empty((b, h, seq_len, dv), device=q.device, dtype=torch.float32)
            lse = torch.empty((b, h, seq_len), device=q.device, dtype=torch.float32) if need_grad else alpha
            mod.launch(
                "fl_f32_fwd_kernel", (nq, bh), 128,
                [q_c, k_c, v_c, w_c, alpha, log_sig, block_cum, out, lse, seq_len, nq, scale, int(need_grad)],
            )
            if need_grad:
                ctx.save_for_backward(q_c, k_c, v_c, w_c, alpha, log_sig, block_cum, out, lse)
                ctx.meta = (dh, dv, dw, q.dtype, w.dtype)
            return out.to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        with torch.autocast(do.device.type, enabled=False):
            q_c, k_c, v_c, w_c, alpha, log_sig, block_cum, out, lse = ctx.saved_tensors
            dh, dv, dw, orig_dtype, w_dtype = ctx.meta
            do_c = do.float().contiguous()

            b, h, seq_len, _ = q_c.shape
            bh = b * h
            nq = (seq_len + 31) // 32
            scale = 1.0 / math.sqrt(dh)

            d_vec = (do_c * out).sum(dim=-1).contiguous()
            dq = torch.empty((b, h, seq_len, dh), device=q_c.device, dtype=torch.float32)
            db_sum = torch.zeros((bh, nq, seq_len), device=q_c.device, dtype=torch.float32)

            mod = nr.compile_cuda(_fp32_fallback_src(dh, dv, dw), f"flash_ledger_f32_d{dh}_v{dv}_w{dw}.cu")
            mod.launch(
                "fl_f32_bwd_dq_kernel", (nq, bh), 128,
                [q_c, k_c, v_c, w_c, alpha, log_sig, block_cum, do_c, lse, d_vec, dq, db_sum, seq_len, nq, scale],
            )
            dlogits = (db_sum.sum(dim=1).view(b, h, seq_len) * (1.0 - alpha)).contiguous()
            grad_cum = torch.zeros_like(db_sum)
            if nq > 1:
                grad_cum[:, :-1] = db_sum[:, 1:].flip(1).cumsum(dim=1).flip(1)

            dk = torch.empty((b, h, seq_len, dh), device=q_c.device, dtype=torch.float32)
            dv_t = torch.empty((b, h, seq_len, dv), device=q_c.device, dtype=torch.float32)
            dw_t = torch.zeros((b, h, seq_len, dw), device=q_c.device, dtype=torch.float32)
            mod.launch(
                "fl_f32_bwd_dkv_dw_kernel", (nq, bh), 128,
                [
                    q_c, k_c, v_c, w_c, alpha, log_sig, block_cum, grad_cum,
                    do_c, lse, d_vec, dk, dv_t, dw_t, dlogits, seq_len, nq, scale,
                ],
            )
            return dq.to(orig_dtype), dk.to(orig_dtype), dv_t.to(orig_dtype), dw_t.to(w_dtype), dlogits


def flash_ledger_bf16(q, k, v, w, logits):
    return _FlashLedgerBF16Fn.apply(q, k, v, w, logits)


def flash_ledger_fp32(q, k, v, w, logits):
    return _FlashLedgerFP32Fn.apply(q, k, v, w, logits)


def flash_ledger(q, k, v, w, logits):
    """Dispatch to BF16 Tensor-Core FlashLedger when aligned, else exact FP32 CUDA kernel."""
    if q.dtype == torch.bfloat16 and q.shape[-1] % 16 == 0 and v.shape[-1] % 8 == 0 and w.shape[-1] % 16 == 0:
        return flash_ledger_bf16(q, k, v, w, logits)
    return flash_ledger_fp32(q, k, v, w, logits)
