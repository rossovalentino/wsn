"""Block-tiled causal Sliding-Window GQA attention CUDA kernels (BF16 Tensor-Core and FP32)."""

import math

import torch
import torch.nn.functional as F

from . import runtime as nr


def _swa_bf16_src(DH: int) -> str:
    assert DH % 16 == 0
    return (
        f"#define DH {DH}\n"
        f"#define DH16 {DH // 16}\n"
        f"#define DH8 {DH // 8}\n"
        "#define BQ 64\n"
        "#define BK_FWD 64\n"
        "#define BK_BWD 32\n"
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

extern "C" __global__ void swa_fwd_bf16_kernel(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    int L, int Hq, int Hkv, int window, float scale, int save_lse
) {
    int r = blockIdx.x, bh = blockIdx.y;
    int b = bh / Hq;
    int h = bh - b * Hq;
    int group = Hq / Hkv;
    int bkv = b * Hkv + (h / group);

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int i0 = r * BQ;
    int row_a = warp * 16 + g, row_b = row_a + 8;
    int gi_a = i0 + row_a, gi_b = i0 + row_b;

    unsigned q_frag[DH16][4];
    float o_frag[DH8][4];
    #pragma unroll
    for (int n = 0; n < DH8; ++n) o_frag[n][0] = o_frag[n][1] = o_frag[n][2] = o_frag[n][3] = 0.0f;

    const unsigned short* qa_p = q + ((long long)bh * L + (gi_a < L ? gi_a : 0)) * DH;
    const unsigned short* qb_p = q + ((long long)bh * L + (gi_b < L ? gi_b : 0)) * DH;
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

    __shared__ __align__(4) unsigned short s_k[BK_FWD][DH + 2];
    __shared__ unsigned short s_vt[DH][BK_FWD + 2];

    float m_a = -1e38f, l_a = 0.0f, m_b = -1e38f, l_b = 0.0f;
    const int dh8 = DH / 8;
    int c_start = (i0 - window + 1) > 0 ? ((i0 - window + 1) / BK_FWD) : 0;

    for (int c = c_start; c <= r; ++c) {
        int j0 = c * BK_FWD;
        for (int idx = tid; idx < BK_FWD * dh8; idx += 128) {
            int cc = idx / dh8, d8 = (idx % dh8) * 8, gj = j0 + cc;
            uint4 vk = (gj < L) ? *reinterpret_cast<const uint4*>(k + ((long long)bkv * L + gj) * DH + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_k[cc][d8]);
            dst[0] = vk.x; dst[1] = vk.y; dst[2] = vk.z; dst[3] = vk.w;
            uint4 vv = (gj < L) ? *reinterpret_cast<const uint4*>(v + ((long long)bkv * L + gj) * DH + d8) : make_uint4(0, 0, 0, 0);
            s_vt[d8 + 0][cc] = (unsigned short)(vv.x & 0xFFFFu); s_vt[d8 + 1][cc] = (unsigned short)(vv.x >> 16);
            s_vt[d8 + 2][cc] = (unsigned short)(vv.y & 0xFFFFu); s_vt[d8 + 3][cc] = (unsigned short)(vv.y >> 16);
            s_vt[d8 + 4][cc] = (unsigned short)(vv.z & 0xFFFFu); s_vt[d8 + 5][cc] = (unsigned short)(vv.z >> 16);
            s_vt[d8 + 6][cc] = (unsigned short)(vv.w & 0xFFFFu); s_vt[d8 + 7][cc] = (unsigned short)(vv.w >> 16);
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
            sc[nt][0] = (gi_a < L && gj0 < L && gj0 <= gi_a && (gi_a - gj0) < window) ? (d0 * scale) : -1e38f;
            sc[nt][1] = (gi_a < L && gj1 < L && gj1 <= gi_a && (gi_a - gj1) < window) ? (d1 * scale) : -1e38f;
            sc[nt][2] = (gi_b < L && gj0 < L && gj0 <= gi_b && (gi_b - gj0) < window) ? (d2 * scale) : -1e38f;
            sc[nt][3] = (gi_b < L && gj1 < L && gj1 <= gi_b && (gi_b - gj1) < window) ? (d3 * scale) : -1e38f;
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
        for (int n = 0; n < DH8; ++n) { o_frag[n][0] *= eo_a; o_frag[n][1] *= eo_a; o_frag[n][2] *= eo_b; o_frag[n][3] *= eo_b; }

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
        for (int n = 0; n < DH8; ++n) {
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
        unsigned short* oa_p = O + ((long long)bh * L + gi_a) * DH;
        #pragma unroll
        for (int n = 0; n < DH8; ++n) {
            oa_p[n * 8 + 2 * t]     = f32_to_bf16(o_frag[n][0] * inv_a);
            oa_p[n * 8 + 2 * t + 1] = f32_to_bf16(o_frag[n][1] * inv_a);
        }
        if (save_lse && t == 0) LSE[(long long)bh * L + gi_a] = m_a + __logf(l_a);
    }
    if (gi_b < L) {
        float inv_b = 1.0f / l_b;
        unsigned short* ob_p = O + ((long long)bh * L + gi_b) * DH;
        #pragma unroll
        for (int n = 0; n < DH8; ++n) {
            ob_p[n * 8 + 2 * t]     = f32_to_bf16(o_frag[n][2] * inv_b);
            ob_p[n * 8 + 2 * t + 1] = f32_to_bf16(o_frag[n][3] * inv_b);
        }
        if (save_lse && t == 0) LSE[(long long)bh * L + gi_b] = m_b + __logf(l_b);
    }
}

extern "C" __global__ void swa_bwd_bf16_kernel(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int L, int Nq, int Hq, int Hkv, int window, float scale
) {
    int bh = blockIdx.x, c = blockIdx.y;
    int b = bh / Hq;
    int h = bh - b * Hq;
    int group = Hq / Hkv;
    int bkv = b * Hkv + (h / group);

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int j0 = c * BK_BWD;
    int w_half = warp & 1;
    int key_base = (warp >> 1) * 16;
    const int dh8 = DH / 8;

    __shared__ __align__(4) unsigned short s_k[BK_BWD][DH + 2];
    __shared__ __align__(4) unsigned short s_v[BK_BWD][DH + 2];
    __shared__ __align__(4) unsigned short s_buf[BQ][DH + 2];
    __shared__ __align__(4) unsigned short s_pt[BK_BWD][BQ + 2];

    for (int idx = tid; idx < BK_BWD * dh8; idx += 128) {
        int cc = idx / dh8, d8 = (idx % dh8) * 8, gj = j0 + cc;
        uint4 vk = (gj < L) ? *reinterpret_cast<const uint4*>(k + ((long long)bkv * L + gj) * DH + d8) : make_uint4(0, 0, 0, 0);
        unsigned int* dst_k = reinterpret_cast<unsigned int*>(&s_k[cc][d8]);
        dst_k[0] = vk.x; dst_k[1] = vk.y; dst_k[2] = vk.z; dst_k[3] = vk.w;
        uint4 vv = (gj < L) ? *reinterpret_cast<const uint4*>(v + ((long long)bkv * L + gj) * DH + d8) : make_uint4(0, 0, 0, 0);
        unsigned int* dst_v = reinterpret_cast<unsigned int*>(&s_v[cc][d8]);
        dst_v[0] = vv.x; dst_v[1] = vv.y; dst_v[2] = vv.z; dst_v[3] = vv.w;
    }
    __syncthreads();

    float dk_acc[(DH8 + 1) / 2][4];
    float dv_acc[(DH8 + 1) / 2][4];
    #pragma unroll
    for (int i = 0; i < (DH8 + 1) / 2; ++i) {
        dk_acc[i][0] = dk_acc[i][1] = dk_acc[i][2] = dk_acc[i][3] = 0.0f;
        dv_acc[i][0] = dv_acc[i][1] = dv_acc[i][2] = dv_acc[i][3] = 0.0f;
    }

    int r_start = c >> 1;
    int max_gi = j0 + BK_BWD - 1 + window - 1;
    int r_end = max_gi / BQ;
    if (r_end >= Nq) r_end = Nq - 1;

    int row_a = warp * 16 + g, row_b = row_a + 8;

    for (int r = r_start; r <= r_end; ++r) {
        int i0 = r * BQ;
        int gi_a = i0 + row_a, gi_b = i0 + row_b;
        float lse_a = (gi_a < L) ? LSE[(long long)bh * L + gi_a] : 0.0f;
        float lse_b = (gi_b < L) ? LSE[(long long)bh * L + gi_b] : 0.0f;
        float D_a   = (gi_a < L) ? D_vec[(long long)bh * L + gi_a] : 0.0f;
        float D_b   = (gi_b < L) ? D_vec[(long long)bh * L + gi_b] : 0.0f;

        for (int idx = tid; idx < BQ * dh8; idx += 128) {
            int rr = idx / dh8, d8 = (idx % dh8) * 8, gi = i0 + rr;
            uint4 vq = (gi < L) ? *reinterpret_cast<const uint4*>(q + ((long long)bh * L + gi) * DH + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_buf[rr][d8]);
            dst[0] = vq.x; dst[1] = vq.y; dst[2] = vq.z; dst[3] = vq.w;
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
            float p0 = (gi_a < L && gj0 < L && gj0 <= gi_a && (gi_a - gj0) < window) ? __expf(qk0 * scale - lse_a) : 0.0f;
            float p1 = (gi_a < L && gj1 < L && gj1 <= gi_a && (gi_a - gj1) < window) ? __expf(qk1 * scale - lse_a) : 0.0f;
            float p2 = (gi_b < L && gj0 < L && gj0 <= gi_b && (gi_b - gj0) < window) ? __expf(qk2 * scale - lse_b) : 0.0f;
            float p3 = (gi_b < L && gj1 < L && gj1 <= gi_b && (gi_b - gj1) < window) ? __expf(qk3 * scale - lse_b) : 0.0f;
            p_reg[nt][0] = p0; p_reg[nt][1] = p1; p_reg[nt][2] = p2; p_reg[nt][3] = p3;
            s_pt[col0][row_a] = f32_to_bf16(p0); s_pt[col1][row_a] = f32_to_bf16(p1);
            s_pt[col0][row_b] = f32_to_bf16(p2); s_pt[col1][row_b] = f32_to_bf16(p3);
        }
        __syncthreads();

        for (int idx = tid; idx < BQ * dh8; idx += 128) {
            int rr = idx / dh8, d8 = (idx % dh8) * 8, gi = i0 + rr;
            uint4 vd = (gi < L) ? *reinterpret_cast<const uint4*>(dO + ((long long)bh * L + gi) * DH + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_buf[rr][d8]);
            dst[0] = vd.x; dst[1] = vd.y; dst[2] = vd.z; dst[3] = vd.w;
        }
        __syncthreads();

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
                    mma_bf16(dv_acc[idx_n][0], dv_acc[idx_n][1], dv_acc[idx_n][2], dv_acc[idx_n][3],
                             a0, a1, a2, a3, b0, b1, dv_acc[idx_n][0], dv_acc[idx_n][1], dv_acc[idx_n][2], dv_acc[idx_n][3]);
                }
            }
        }
        unsigned do_f[DH16][4];
        #pragma unroll
        for (int kk = 0; kk < DH16; ++kk) {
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
            for (int kk = 0; kk < DH16; ++kk) {
                int k0 = kk * 16;
                unsigned b0 = pack_bf16(s_v[c0 + g][k0 + 2 * t],     s_v[c0 + g][k0 + 2 * t + 1]);
                unsigned b1 = pack_bf16(s_v[c0 + g][k0 + 2 * t + 8], s_v[c0 + g][k0 + 2 * t + 9]);
                mma_bf16(ov0, ov1, ov2, ov3, do_f[kk][0], do_f[kk][1], do_f[kk][2], do_f[kk][3], b0, b1, ov0, ov1, ov2, ov3);
            }
            int col0 = c0 + 2 * t, col1 = col0 + 1;
            dA_s[nt][0] = p_reg[nt][0] * (ov0 - D_a) * scale;
            dA_s[nt][1] = p_reg[nt][1] * (ov1 - D_a) * scale;
            dA_s[nt][2] = p_reg[nt][2] * (ov2 - D_b) * scale;
            dA_s[nt][3] = p_reg[nt][3] * (ov3 - D_b) * scale;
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
                float* dqp = dq + ((long long)bh * L + gi_a) * DH;
                if (q0 != 0.0f) atomicAdd(dqp + n * 8 + 2 * t,     q0);
                if (q1 != 0.0f) atomicAdd(dqp + n * 8 + 2 * t + 1, q1);
            }
            if (gi_b < L) {
                float* dqp = dq + ((long long)bh * L + gi_b) * DH;
                if (q2 != 0.0f) atomicAdd(dqp + n * 8 + 2 * t,     q2);
                if (q3 != 0.0f) atomicAdd(dqp + n * 8 + 2 * t + 1, q3);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < BQ * dh8; idx += 128) {
            int rr = idx / dh8, d8 = (idx % dh8) * 8, gi = i0 + rr;
            uint4 vq = (gi < L) ? *reinterpret_cast<const uint4*>(q + ((long long)bh * L + gi) * DH + d8) : make_uint4(0, 0, 0, 0);
            unsigned int* dst = reinterpret_cast<unsigned int*>(&s_buf[rr][d8]);
            dst[0] = vq.x; dst[1] = vq.y; dst[2] = vq.z; dst[3] = vq.w;
        }
        __syncthreads();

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
        __syncthreads();
    }

    int gj_a = j0 + key_base + g, gj_b = gj_a + 8;
    #pragma unroll
    for (int idx_n = 0; idx_n < (DH8 + 1) / 2; ++idx_n) {
        int n = idx_n * 2 + w_half;
        if (n < DH8) {
            if (gj_a < L) {
                float* dkp = dk + ((long long)bkv * L + gj_a) * DH;
                float* dvp = dv + ((long long)bkv * L + gj_a) * DH;
                if (group == 1) {
                    dkp[n * 8 + 2 * t]     = dk_acc[idx_n][0];
                    dkp[n * 8 + 2 * t + 1] = dk_acc[idx_n][1];
                    dvp[n * 8 + 2 * t]     = dv_acc[idx_n][0];
                    dvp[n * 8 + 2 * t + 1] = dv_acc[idx_n][1];
                } else {
                    atomicAdd(dkp + n * 8 + 2 * t,     dk_acc[idx_n][0]);
                    atomicAdd(dkp + n * 8 + 2 * t + 1, dk_acc[idx_n][1]);
                    atomicAdd(dvp + n * 8 + 2 * t,     dv_acc[idx_n][0]);
                    atomicAdd(dvp + n * 8 + 2 * t + 1, dv_acc[idx_n][1]);
                }
            }
            if (gj_b < L) {
                float* dkp = dk + ((long long)bkv * L + gj_b) * DH;
                float* dvp = dv + ((long long)bkv * L + gj_b) * DH;
                if (group == 1) {
                    dkp[n * 8 + 2 * t]     = dk_acc[idx_n][2];
                    dkp[n * 8 + 2 * t + 1] = dk_acc[idx_n][3];
                    dvp[n * 8 + 2 * t]     = dv_acc[idx_n][2];
                    dvp[n * 8 + 2 * t + 1] = dv_acc[idx_n][3];
                } else {
                    atomicAdd(dkp + n * 8 + 2 * t,     dk_acc[idx_n][2]);
                    atomicAdd(dkp + n * 8 + 2 * t + 1, dk_acc[idx_n][3]);
                    atomicAdd(dvp + n * 8 + 2 * t,     dv_acc[idx_n][2]);
                    atomicAdd(dvp + n * 8 + 2 * t + 1, dv_acc[idx_n][3]);
                }
            }
        }
    }
}
"""
    )


def _swa_fp32_src(DH: int) -> str:
    return (
        f"#define DH {DH}\n"
        "#define TILE 32\n"
        + r"""
extern "C" __global__ void swa_fwd_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ O,
    float* __restrict__ LSE,
    int L, int Hq, int Hkv, int window, float scale, int save_lse
) {
    int r = blockIdx.x, bh = blockIdx.y;
    int b = bh / Hq;
    int h = bh - b * Hq;
    int group = Hq / Hkv;
    int bkv = b * Hkv + (h / group);
    int tid = threadIdx.x;
    int gi = r * TILE + tid;

    float q_reg[DH];
    float o_reg[DH];
    #pragma unroll
    for (int d = 0; d < DH; ++d) {
        q_reg[d] = (gi < L) ? q[((long long)bh * L + gi) * DH + d] : 0.0f;
        o_reg[d] = 0.0f;
    }

    __shared__ float s_k[TILE][DH];
    __shared__ float s_v[TILE][DH];

    float m_val = -1e38f, l_val = 0.0f;
    int i0 = r * TILE;
    int c_start = (i0 - window + 1) > 0 ? ((i0 - window + 1) / TILE) : 0;

    for (int c = c_start; c <= r; ++c) {
        int j0 = c * TILE;
        int gj_load = j0 + tid;
        for (int d = 0; d < DH; ++d) {
            s_k[tid][d] = (gj_load < L) ? k[((long long)bkv * L + gj_load) * DH + d] : 0.0f;
            s_v[tid][d] = (gj_load < L) ? v[((long long)bkv * L + gj_load) * DH + d] : 0.0f;
        }
        __syncthreads();

        if (gi < L) {
            float sc[TILE];
            float tm = -1e38f;
            int bk = (j0 + TILE <= L) ? TILE : (L - j0);
            for (int t = 0; t < bk; ++t) {
                int gj = j0 + t;
                if (gj <= gi && (gi - gj) < window) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < DH; ++d) dot = fmaf(q_reg[d], s_k[t][d], dot);
                    sc[t] = dot * scale;
                    tm = fmaxf(tm, sc[t]);
                } else {
                    sc[t] = -1e38f;
                }
            }
            if (tm > -1e30f) {
                float mn = (m_val < -1e30f) ? tm : fmaxf(m_val, tm);
                float eo = (m_val < -1e30f) ? 0.0f : __expf(m_val - mn);
                l_val *= eo;
                #pragma unroll
                for (int d = 0; d < DH; ++d) o_reg[d] *= eo;
                for (int t = 0; t < bk; ++t) {
                    if (sc[t] > -1e30f) {
                        float p = __expf(sc[t] - mn);
                        l_val += p;
                        #pragma unroll
                        for (int d = 0; d < DH; ++d) o_reg[d] = fmaf(p, s_v[t][d], o_reg[d]);
                    }
                }
                m_val = mn;
            }
        }
        __syncthreads();
    }

    if (gi < L) {
        float inv = 1.0f / l_val;
        float* op = O + ((long long)bh * L + gi) * DH;
        #pragma unroll
        for (int d = 0; d < DH; ++d) op[d] = o_reg[d] * inv;
        if (save_lse) LSE[(long long)bh * L + gi] = m_val + __logf(l_val);
    }
}

extern "C" __global__ void swa_bwd_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int L, int Hq, int Hkv, int window, float scale
) {
    int c = blockIdx.y, bh = blockIdx.x;
    int b = bh / Hq;
    int h = bh - b * Hq;
    int group = Hq / Hkv;
    int bkv = b * Hkv + (h / group);
    int tid = threadIdx.x;
    int j0 = c * TILE;
    int gj = j0 + tid;

    float k_reg[DH], v_reg[DH], dk_reg[DH], dv_reg[DH];
    #pragma unroll
    for (int d = 0; d < DH; ++d) {
        k_reg[d] = (gj < L) ? k[((long long)bkv * L + gj) * DH + d] : 0.0f;
        v_reg[d] = (gj < L) ? v[((long long)bkv * L + gj) * DH + d] : 0.0f;
        dk_reg[d] = 0.0f;
        dv_reg[d] = 0.0f;
    }

    __shared__ float s_q[TILE][DH];
    __shared__ float s_do[TILE][DH];
    __shared__ float s_lse[TILE];
    __shared__ float s_D[TILE];
    __shared__ float s_da[TILE][TILE];

    int n_tiles = (L + TILE - 1) / TILE;
    int r_end = (j0 + TILE - 1 + window - 1) / TILE;
    if (r_end >= n_tiles) r_end = n_tiles - 1;

    for (int r = c; r <= r_end; ++r) {
        int i0 = r * TILE;
        int gi_load = i0 + tid;
        for (int d = 0; d < DH; ++d) {
            s_q[tid][d]  = (gi_load < L) ? q[((long long)bh * L + gi_load) * DH + d] : 0.0f;
            s_do[tid][d] = (gi_load < L) ? dO[((long long)bh * L + gi_load) * DH + d] : 0.0f;
        }
        s_lse[tid] = (gi_load < L) ? LSE[(long long)bh * L + gi_load] : 0.0f;
        s_D[tid]   = (gi_load < L) ? D_vec[(long long)bh * L + gi_load] : 0.0f;
        __syncthreads();

        int bq = (i0 + TILE <= L) ? TILE : (L - i0);
        for (int s = 0; s < TILE; ++s) {
            int gi = i0 + s;
            float da = 0.0f;
            if (s < bq && gj < L && gj <= gi && (gi - gj) < window) {
                float qk = 0.0f, ov = 0.0f;
                #pragma unroll
                for (int d = 0; d < DH; ++d) {
                    qk = fmaf(s_q[s][d], k_reg[d], qk);
                    ov = fmaf(s_do[s][d], v_reg[d], ov);
                }
                float p = __expf(qk * scale - s_lse[s]);
                da = p * (ov - s_D[s]) * scale;
                #pragma unroll
                for (int d = 0; d < DH; ++d) {
                    dv_reg[d] = fmaf(p, s_do[s][d], dv_reg[d]);
                    dk_reg[d] = fmaf(da, s_q[s][d], dk_reg[d]);
                }
            }
            s_da[s][tid] = da;
        }
        __syncthreads();

        if (gi_load < L) {
            float* dqp = dq + ((long long)bh * L + gi_load) * DH;
            int bk = (j0 + TILE <= L) ? TILE : (L - j0);
            for (int d = 0; d < DH; ++d) {
                float acc = 0.0f;
                for (int t = 0; t < bk; ++t) {
                    float da = s_da[tid][t];
                    if (da != 0.0f) acc = fmaf(da, k[((long long)bkv * L + (j0 + t)) * DH + d], acc);
                }
                if (acc != 0.0f) atomicAdd(dqp + d, acc);
            }
        }
        __syncthreads();
    }

    if (gj < L) {
        float* dkp = dk + ((long long)bkv * L + gj) * DH;
        float* dvp = dv + ((long long)bkv * L + gj) * DH;
        #pragma unroll
        for (int d = 0; d < DH; ++d) {
            if (group == 1) {
                dkp[d] = dk_reg[d];
                dvp[d] = dv_reg[d];
            } else {
                atomicAdd(dkp + d, dk_reg[d]);
                atomicAdd(dvp + d, dv_reg[d]);
            }
        }
    }
}
"""
    )


class _FlashSWABf16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window: int):
        b, hq, seq_len, dh = q.shape
        hkv = k.shape[1]
        assert hq % hkv == 0 and dh % 16 == 0
        q_c = q.to(torch.bfloat16).contiguous()
        k_c = k.to(torch.bfloat16).contiguous()
        v_c = v.to(torch.bfloat16).contiguous()
        scale = 1.0 / math.sqrt(dh)

        out = torch.empty_like(q_c)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        lse = torch.empty((b, hq, seq_len), device=q.device, dtype=torch.float32) if need_grad else torch.empty(1, device=q.device, dtype=torch.float32)
        nq = (seq_len + 63) // 64

        mod = nr.compile_cuda(_swa_bf16_src(dh), f"flash_swa_bf16_dh{dh}.cu")
        mod.launch(
            "swa_fwd_bf16_kernel",
            (nq, b * hq, 1),
            (128, 1, 1),
            [q_c, k_c, v_c, out, lse, seq_len, hq, hkv, int(window), scale, 1 if need_grad else 0],
        )
        ctx.save_for_backward(q_c, k_c, v_c, out, lse)
        ctx.window = int(window)
        ctx.scale = scale
        ctx.in_dtype = q.dtype
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        q_c, k_c, v_c, out, lse = ctx.saved_tensors
        b, hq, seq_len, dh = q_c.shape
        hkv = k_c.shape[1]
        do_c = grad_out.to(torch.bfloat16).contiguous()
        d_vec = (out.float() * do_c.float()).sum(dim=-1).contiguous()

        dq = torch.zeros((b, hq, seq_len, dh), device=q_c.device, dtype=torch.float32)
        dk = torch.zeros((b, hkv, seq_len, dh), device=q_c.device, dtype=torch.float32)
        dv = torch.zeros((b, hkv, seq_len, dh), device=q_c.device, dtype=torch.float32)

        nq = (seq_len + 63) // 64
        nk = (seq_len + 31) // 32
        mod = nr.compile_cuda(_swa_bf16_src(dh), f"flash_swa_bf16_dh{dh}.cu")
        mod.launch(
            "swa_bwd_bf16_kernel",
            (b * hq, nk, 1),
            (128, 1, 1),
            [q_c, k_c, v_c, do_c, lse, d_vec, dq, dk, dv, seq_len, nq, hq, hkv, ctx.window, ctx.scale],
        )
        return dq.to(ctx.in_dtype), dk.to(ctx.in_dtype), dv.to(ctx.in_dtype), None


class _FlashSWAFp32Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window: int):
        b, hq, seq_len, dh = q.shape
        hkv = k.shape[1]
        assert hq % hkv == 0
        q_c = q.float().contiguous()
        k_c = k.float().contiguous()
        v_c = v.float().contiguous()
        scale = 1.0 / math.sqrt(dh)

        out = torch.empty_like(q_c)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        lse = torch.empty((b, hq, seq_len), device=q.device, dtype=torch.float32) if need_grad else torch.empty(1, device=q.device, dtype=torch.float32)
        nq = (seq_len + 31) // 32

        mod = nr.compile_cuda(_swa_fp32_src(dh), f"flash_swa_f32_dh{dh}.cu")
        mod.launch(
            "swa_fwd_f32_kernel",
            (nq, b * hq, 1),
            (32, 1, 1),
            [q_c, k_c, v_c, out, lse, seq_len, hq, hkv, int(window), scale, 1 if need_grad else 0],
        )
        ctx.save_for_backward(q_c, k_c, v_c, out, lse)
        ctx.window = int(window)
        ctx.scale = scale
        ctx.in_dtype = q.dtype
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        q_c, k_c, v_c, out, lse = ctx.saved_tensors
        b, hq, seq_len, dh = q_c.shape
        hkv = k_c.shape[1]
        do_c = grad_out.float().contiguous()
        d_vec = (out * do_c).sum(dim=-1).contiguous()

        dq = torch.zeros((b, hq, seq_len, dh), device=q_c.device, dtype=torch.float32)
        dk = torch.zeros((b, hkv, seq_len, dh), device=q_c.device, dtype=torch.float32)
        dv = torch.zeros((b, hkv, seq_len, dh), device=q_c.device, dtype=torch.float32)

        nk = (seq_len + 31) // 32
        mod = nr.compile_cuda(_swa_fp32_src(dh), f"flash_swa_f32_dh{dh}.cu")
        mod.launch(
            "swa_bwd_f32_kernel",
            (b * hq, nk, 1),
            (32, 1, 1),
            [q_c, k_c, v_c, do_c, lse, d_vec, dq, dk, dv, seq_len, hq, hkv, ctx.window, ctx.scale],
        )
        return dq.to(ctx.in_dtype), dk.to(ctx.in_dtype), dv.to(ctx.in_dtype), None


def sliding_window_attention_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
    """Reference PyTorch causal sliding-window GQA attention."""
    seq_len = q.shape[2]
    if seq_len <= window:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(q.shape[1] != k.shape[1]))
    idx = torch.arange(seq_len, device=q.device)
    diff = idx[:, None] - idx[None, :]
    mask = (diff >= 0) & (diff < window)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=(q.shape[1] != k.shape[1]))


def flash_swa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
    """Block-tiled CUDA sliding-window GQA attention (auto-dispatches BF16 TC or FP32)."""
    if not q.is_cuda:
        return sliding_window_attention_ref(q, k, v, window)
    if q.shape[2] <= window:
        # When context fits inside the window, cuDNN/FlashAttention-2 SDPA is exact and fastest for MHA & GQA.
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(q.shape[1] != k.shape[1]))
    dh = q.shape[-1]
    if q.dtype == torch.bfloat16 and dh % 16 == 0:
        return _FlashSWABf16Fn.apply(q, k, v, window)
    return _FlashSWAFp32Fn.apply(q, k, v, window)
