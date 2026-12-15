"""CUDA single-step decode kernels and static-shape CUDA Graph decoder."""

import math

import torch
import torch.nn.functional as F

from .. import ledger, models
from . import runtime as nr


def _decode_src(dh: int, dw: int, dt: int) -> str:
    dv = dh + dt
    return (
        f"#define DH {dh}\n#define DW {dw}\n#define DT {dt}\n#define DV {dv}\n"
        r"""
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sig_f(float x)  { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}
__device__ __forceinline__ float logsig_f(float x) {
    return (x >= 0.0f) ? (-__logf(1.0f + __expf(-x))) : (x - __logf(1.0f + __expf(x)));
}
__device__ __forceinline__ float fast_log1m(float u) {
    return (u < 1e-3f) ? (-u * (1.0f + 0.5f * u)) : __logf(1.0f - u);
}

extern "C" __global__ void gdn_step_f32_kernel(
    const float* __restrict__ qkv_proj,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_buf,
    const float* __restrict__ ab_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ S,
    float* __restrict__ o_out,
    int H
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int col = threadIdx.x;
    int D = H * DH;

    __shared__ float sq[DH];
    __shared__ float sk[DH];
    __shared__ float sv[DH];
    __shared__ float s_nq[DH];
    __shared__ float s_nk[DH];

    int c_q = h * DH + col;
    int c_k = D + h * DH + col;
    int c_v = 2 * D + h * DH + col;

    auto conv_update = [&](int c_idx) -> float {
        int buf_off = (b * 3 * D + c_idx) * 3;
        const float* w = conv_w + c_idx * 4;
        float x0 = conv_buf[buf_off + 0];
        float x1 = conv_buf[buf_off + 1];
        float x2 = conv_buf[buf_off + 2];
        float x3 = qkv_proj[b * 3 * D + c_idx];
        conv_buf[buf_off + 0] = x1;
        conv_buf[buf_off + 1] = x2;
        conv_buf[buf_off + 2] = x3;
        return silu_f(w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3);
    };

    float qv = conv_update(c_q);
    float kv = conv_update(c_k);
    float vv = conv_update(c_v);
    sq[col] = qv; sk[col] = kv; sv[col] = vv;
    s_nq[col] = qv * qv;
    s_nk[col] = kv * kv;
    __syncthreads();

    for (int off = DH >> 1; off > 0; off >>= 1) {
        if (col < off) {
            s_nq[col] += s_nq[col + off];
            s_nk[col] += s_nk[col + off];
        }
        __syncthreads();
    }
    float inv_q = 1.0f / (sqrtf(s_nq[0]) + 1e-6f);
    float inv_k = 1.0f / (sqrtf(s_nk[0]) + 1e-6f);
    sq[col] *= inv_q;
    sk[col] *= inv_k;
    __syncthreads();

    float bl = ab_raw[b * 2 * H + h];
    float al = ab_raw[b * 2 * H + H + h];
    float beta = sig_f(bl) * 2.0f;
    float alpha = __expf(-__expf(A_log[h]) * softplus_f(al + dt_bias[h]));

    float* S_bh = S + bh * DH * DH;
    float kS = 0.0f;
    #pragma unroll
    for (int r = 0; r < DH; ++r) {
        kS = fmaf(sk[r], S_bh[r * DH + col], kS);
    }
    float u_c = beta * (sv[col] - alpha * kS);
    float o_c = 0.0f;
    #pragma unroll
    for (int r = 0; r < DH; ++r) {
        float s_new = fmaf(alpha, S_bh[r * DH + col], sk[r] * u_c);
        S_bh[r * DH + col] = s_new;
        o_c = fmaf(sq[r], s_new, o_c);
    }
    o_out[bh * DH + col] = o_c;
}

extern "C" __global__ void conv4_step_f32_kernel(
    const float* __restrict__ proj,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_buf,
    float* __restrict__ z_out,
    int B, int C3
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C3) return;
    int c = idx % C3;
    int buf_off = idx * 3;
    const float* w = conv_w + c * 4;
    float x0 = conv_buf[buf_off + 0];
    float x1 = conv_buf[buf_off + 1];
    float x2 = conv_buf[buf_off + 2];
    float x3 = proj[idx];
    conv_buf[buf_off + 0] = x1;
    conv_buf[buf_off + 1] = x2;
    conv_buf[buf_off + 2] = x3;
    z_out[idx] = w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3;
}

// Single-step Ledger decode with O(1) SO(8) frame update and permanent threshold eviction.
extern "C" __global__ void ledger_step_f32_kernel(
    const float* __restrict__ z_qkv,
    const float* __restrict__ w_raw,
    const float* __restrict__ lam_raw,
    const float* __restrict__ ab_raw,
    const float* __restrict__ frame_p,
    const float* __restrict__ tgate_raw,
    float* __restrict__ P_state,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    float* __restrict__ W_cache,
    float* __restrict__ S_cache,
    float* __restrict__ out_y,
    const int* __restrict__ step_ptr,
    int H, int MAX_L, float scale, float log_tau, int has_frame
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * DH;
    int pos = *step_ptr;

    __shared__ float sq[DH];
    __shared__ float sk[DH];
    __shared__ float sv[DH];
    __shared__ float sw[DW];
    __shared__ float s_T[DT][DT];
    __shared__ float s_Pprev[DT][DT];
    __shared__ float s_Pnew[DT][DT];
    __shared__ float s_u[4][DT];
    __shared__ float s_tmp[DT];
    __shared__ float s_val[DV];

    if (tid < DH) {
        sq[tid] = z_qkv[b * 3 * D + h * DH + tid];
        sk[tid] = z_qkv[b * 3 * D + D + h * DH + tid];
        sv[tid] = z_qkv[b * 3 * D + 2 * D + h * DH + tid];
    }
    if (tid < DW) sw[tid] = w_raw[bh * DW + tid];
    if (tid < 64) {
        int r = tid >> 3, c = tid & 7;
        s_Pprev[r][c] = P_state[bh * 64 + tid];
        s_T[r][c] = (r == c) ? 1.0f : 0.0f;
    }
    if (tid < 32) {
        int vec = tid >> 3, d = tid & 7;
        s_u[vec][d] = ab_raw[bh * 32 + tid];
    }
    __syncthreads();

    if (tid == 0) {
        float ws = 1e-12f;
        #pragma unroll
        for (int d = 0; d < DW; ++d) ws = fmaf(sw[d], sw[d], ws);
        float inv_w = rsqrtf(ws);
        #pragma unroll
        for (int d = 0; d < DW; ++d) sw[d] *= inv_w;
    }
    if (tid >= 32 && tid < 36) {
        int vec = tid - 32;
        float us = 1e-12f;
        #pragma unroll
        for (int d = 0; d < DT; ++d) us = fmaf(s_u[vec][d], s_u[vec][d], us);
        float inv_u = rsqrtf(us);
        #pragma unroll
        for (int d = 0; d < DT; ++d) s_u[vec][d] *= inv_u;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (tid < 8) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < DT; ++j) dot = fmaf(s_T[tid][j], s_u[k][j], dot);
            s_tmp[tid] = dot;
        }
        __syncthreads();
        if (tid < 64) {
            int r = tid >> 3, c = tid & 7;
            s_T[r][c] = fmaf(-2.0f * s_tmp[r], s_u[k][c], s_T[r][c]);
        }
        __syncthreads();
    }

    if (tid < 64) {
        int r = tid >> 3, c = tid & 7;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < DT; ++j) acc = fmaf(s_T[r][j], s_Pprev[j][c], acc);
        s_Pnew[r][c] = acc;
        P_state[bh * 64 + tid] = acc;
    }
    __syncthreads();

    if (tid < DT) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < DT; ++j) acc = fmaf(s_Pnew[j][tid], sv[j], acc);
        s_val[tid] = acc;
        s_val[DH + tid] = sv[tid];
    } else if (tid < DH) {
        s_val[tid] = sv[tid];
    }
    __syncthreads();

    float* K_bh = K_cache + (long long)bh * MAX_L * DH;
    float* V_bh = V_cache + (long long)bh * MAX_L * DV;
    float* W_bh = W_cache + (long long)bh * MAX_L * DW;
    float* S_bh = S_cache + (long long)bh * MAX_L;

    if (tid < DH) K_bh[pos * DH + tid] = sk[tid];
    if (tid < DV) V_bh[pos * DV + tid] = s_val[tid];
    if (tid < DW) W_bh[pos * DW + tid] = sw[tid];

    float lam = lam_raw[bh];
    float alpha_t = sig_f(lam);
    float log_sig_t = logsig_f(lam);
    if (tid == 0) S_bh[pos] = log_sig_t;
    __syncthreads();

    __shared__ int s_live_j[256];
    __shared__ float s_live_sc[256];
    __shared__ int s_live_cnt;
    __shared__ float s_o[DV];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_red[128];

    if (tid == 0) { s_m = -1e38f; s_l = 0.0f; }
    if (tid < DV) s_o[tid] = 0.0f;
    __syncthreads();

    const float clamp_hi = 1.0f - 1e-6f;
    int len = pos + 1;

    for (int base = 0; base < len; base += 256) {
        if (tid == 0) s_live_cnt = 0;
        __syncthreads();

        int end = (base + 256 < len) ? (base + 256) : len;
        for (int j = base + tid; j < end; j += 128) {
            float sj = S_bh[j];
            if (sj <= -1e30f) continue;

            if (j < pos) {
                const float* wj = W_bh + j * DW;
                float dw_dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < DW; ++d) dw_dot = fmaf(wj[d], sw[d], dw_dot);
                if (dw_dot > 0.0f) {
                    float s = (dw_dot < 1.0f) ? dw_dot : 1.0f;
                    float s2 = s * s;
                    float u = alpha_t * (s2 * s2);
                    if (u > clamp_hi) u = clamp_hi;
                    sj += fast_log1m(u);
                }
                if (sj < log_tau) {
                    S_bh[j] = -1e38f;
                    continue;
                }
                S_bh[j] = sj;
            }
            const float* kj = K_bh + j * DH;
            float qk = 0.0f;
            #pragma unroll
            for (int d = 0; d < DH; ++d) qk = fmaf(kj[d], sq[d], qk);
            float sc = fmaf(qk, scale, sj);

            int slot = atomicAdd(&s_live_cnt, 1);
            s_live_j[slot] = j;
            s_live_sc[slot] = sc;
        }
        __syncthreads();

        int n_live = s_live_cnt;
        if (n_live > 0) {
            float cm = -1e38f;
            for (int k = tid; k < n_live; k += 128) {
                float sc = s_live_sc[k];
                if (sc > cm) cm = sc;
            }
            s_red[tid] = cm;
            __syncthreads();
            for (int off = 64; off > 0; off >>= 1) {
                if (tid < off && s_red[tid + off] > s_red[tid]) s_red[tid] = s_red[tid + off];
                __syncthreads();
            }
            float m_chunk = s_red[0];
            float m_old = s_m;
            float m_new = (m_old > m_chunk) ? m_old : m_chunk;
            float exp_old = (m_old > -1e30f) ? __expf(m_old - m_new) : 0.0f;

            float cl = 0.0f;
            for (int k = tid; k < n_live; k += 128) {
                float p = __expf(s_live_sc[k] - m_new);
                s_live_sc[k] = p;
                cl += p;
            }
            s_red[tid] = cl;
            __syncthreads();
            for (int off = 64; off > 0; off >>= 1) {
                if (tid < off) s_red[tid] += s_red[tid + off];
                __syncthreads();
            }
            if (tid == 0) {
                s_m = m_new;
                s_l = s_l * exp_old + s_red[0];
            }

            if (tid < DV) {
                float o_acc = s_o[tid] * exp_old;
                for (int k = 0; k < n_live; ++k) {
                    o_acc = fmaf(s_live_sc[k], V_bh[s_live_j[k] * DV + tid], o_acc);
                }
                s_o[tid] = o_acc;
            }
            __syncthreads();
        }
    }

    if (tid == 0 && pos > 0 && log_sig_t < log_tau) {
        S_bh[pos] = -1e38f;
    }

    float inv_l = 1.0f / s_l;
    if (tid < DV) s_o[tid] *= inv_l;
    __syncthreads();

    if (tid < DT) {
        float rot = 0.0f;
        #pragma unroll
        for (int j = 0; j < DT; ++j) {
            float yj = s_o[j] + (has_frame ? frame_p[h * DT + j] : 0.0f);
            rot = fmaf(s_Pnew[tid][j], yj, rot);
        }
        float gate = sig_f(tgate_raw[bh]);
        float unrot = s_o[DH + tid];
        out_y[bh * DH + tid] = unrot + gate * (rot - unrot);
    } else if (tid < DH) {
        out_y[bh * DH + tid] = s_o[tid];
    }
}

// Single-step overwrite-only Ledger decode (W block) with permanent threshold eviction and DV = DH.
extern "C" __global__ void ow_ledger_step_f32_kernel(
    const float* __restrict__ z_qkv,
    const float* __restrict__ w_raw,
    const float* __restrict__ lam_raw,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    float* __restrict__ W_cache,
    float* __restrict__ S_cache,
    float* __restrict__ out_y,
    const int* __restrict__ step_ptr,
    int H, int MAX_L, float scale, float log_tau
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * DH;
    int pos = *step_ptr;

    __shared__ float sq[DH];
    __shared__ float sk[DH];
    __shared__ float sv[DH];
    __shared__ float sw[DW];

    if (tid < DH) {
        sq[tid] = z_qkv[b * 3 * D + h * DH + tid];
        sk[tid] = z_qkv[b * 3 * D + D + h * DH + tid];
        sv[tid] = z_qkv[b * 3 * D + 2 * D + h * DH + tid];
    }
    if (tid < DW) sw[tid] = w_raw[bh * DW + tid];
    __syncthreads();

    if (tid == 0) {
        float ws = 1e-12f;
        #pragma unroll
        for (int d = 0; d < DW; ++d) ws = fmaf(sw[d], sw[d], ws);
        float inv_w = rsqrtf(ws);
        #pragma unroll
        for (int d = 0; d < DW; ++d) sw[d] *= inv_w;
    }
    __syncthreads();

    float* K_bh = K_cache + (long long)bh * MAX_L * DH;
    float* V_bh = V_cache + (long long)bh * MAX_L * DH;
    float* W_bh = W_cache + (long long)bh * MAX_L * DW;
    float* S_bh = S_cache + (long long)bh * MAX_L;

    if (tid < DH) {
        K_bh[(long long)pos * DH + tid] = sk[tid];
        V_bh[(long long)pos * DH + tid] = sv[tid];
    }
    if (tid < DW) W_bh[(long long)pos * DW + tid] = sw[tid];

    float lam = lam_raw[bh];
    float alpha_t = sig_f(lam);
    float log_sig_t = logsig_f(lam);
    if (tid == 0) S_bh[pos] = log_sig_t;
    __syncthreads();

    __shared__ int s_live_j[256];
    __shared__ float s_live_sc[256];
    __shared__ int s_live_cnt;
    __shared__ float s_o[DH];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_red[128];

    if (tid == 0) { s_m = -1e38f; s_l = 0.0f; }
    if (tid < DH) s_o[tid] = 0.0f;
    __syncthreads();

    const float clamp_hi = 1.0f - 1e-6f;
    int len = pos + 1;

    for (int base = 0; base < len; base += 256) {
        if (tid == 0) s_live_cnt = 0;
        __syncthreads();

        int end = (base + 256 < len) ? (base + 256) : len;
        for (int j = base + tid; j < end; j += 128) {
            float sj = S_bh[j];
            if (sj <= -1e30f) continue;

            if (j < pos) {
                const float* wj = W_bh + (long long)j * DW;
                float dw_dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < DW; ++d) dw_dot = fmaf(wj[d], sw[d], dw_dot);
                if (dw_dot > 0.0f) {
                    float s = (dw_dot < 1.0f) ? dw_dot : 1.0f;
                    float s2 = s * s;
                    float u = alpha_t * (s2 * s2);
                    if (u > clamp_hi) u = clamp_hi;
                    sj += fast_log1m(u);
                }
                if (sj < log_tau) {
                    S_bh[j] = -1e38f;
                    continue;
                }
                S_bh[j] = sj;
            }
            const float* kj = K_bh + (long long)j * DH;
            float qk = 0.0f;
            #pragma unroll
            for (int d = 0; d < DH; ++d) qk = fmaf(kj[d], sq[d], qk);
            float sc = fmaf(qk, scale, sj);

            int slot = atomicAdd(&s_live_cnt, 1);
            s_live_j[slot] = j;
            s_live_sc[slot] = sc;
        }
        __syncthreads();

        int n_live = s_live_cnt;
        if (n_live > 0) {
            float cm = -1e38f;
            for (int k = tid; k < n_live; k += 128) {
                float sc = s_live_sc[k];
                if (sc > cm) cm = sc;
            }
            s_red[tid] = cm;
            __syncthreads();
            for (int off = 64; off > 0; off >>= 1) {
                if (tid < off && s_red[tid + off] > s_red[tid]) s_red[tid] = s_red[tid + off];
                __syncthreads();
            }
            float m_chunk = s_red[0];
            float m_old = s_m;
            float m_new = (m_old > m_chunk) ? m_old : m_chunk;
            float exp_old = (m_old > -1e30f) ? __expf(m_old - m_new) : 0.0f;

            float cl = 0.0f;
            for (int k = tid; k < n_live; k += 128) {
                float p = __expf(s_live_sc[k] - m_new);
                s_live_sc[k] = p;
                cl += p;
            }
            s_red[tid] = cl;
            __syncthreads();
            for (int off = 64; off > 0; off >>= 1) {
                if (tid < off) s_red[tid] += s_red[tid + off];
                __syncthreads();
            }
            if (tid == 0) {
                s_m = m_new;
                s_l = s_l * exp_old + s_red[0];
            }

            if (tid < DH) {
                float o_acc = s_o[tid] * exp_old;
                for (int k = 0; k < n_live; ++k) {
                    o_acc = fmaf(s_live_sc[k], V_bh[(long long)s_live_j[k] * DH + tid], o_acc);
                }
                s_o[tid] = o_acc;
            }
            __syncthreads();
        }
    }

    if (tid == 0 && pos > 0 && log_sig_t < log_tau) {
        S_bh[pos] = -1e38f;
    }

    if (tid < DH) out_y[bh * DH + tid] = s_o[tid] / s_l;
}

// Race-free single-step GQA Sliding-Window circular ring-buffer attention (S block).
extern "C" __global__ void swa_gqa_step_f32_kernel(
    const float* __restrict__ z_qkv,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    float* __restrict__ out_y,
    const int* __restrict__ step_ptr,
    int Hq, int Hkv, int buf_len, float scale
) {
    int bh = blockIdx.x;
    int b = bh / Hq;
    int h = bh - b * Hq;
    int group = Hq / Hkv;
    int hkv = h / group;
    int bkv = b * Hkv + hkv;
    int tid = threadIdx.x;
    int D = Hq * DH;
    int kv_dim = Hkv * DH;
    int qkv_dim = D + 2 * kv_dim;
    int pos = *step_ptr;
    int slot = pos % buf_len;
    int live = (pos + 1 < buf_len) ? (pos + 1) : buf_len;

    float* K_bh = K_cache + (long long)bkv * buf_len * DH;
    float* V_bh = V_cache + (long long)bkv * buf_len * DH;

    __shared__ float sq[DH];
    __shared__ float sk_cur[DH];
    __shared__ float sv_cur[DH];
    __shared__ float s_sc[256];
    __shared__ float s_o[DH];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_red[128];

    if (tid < DH) {
        long long base_z = (long long)b * qkv_dim;
        sq[tid] = z_qkv[base_z + h * DH + tid];
        sk_cur[tid] = z_qkv[base_z + D + hkv * DH + tid];
        sv_cur[tid] = z_qkv[base_z + D + kv_dim + hkv * DH + tid];
    }
    __syncthreads();

    if (tid == 0) {
        float qk_cur = 0.0f;
        #pragma unroll
        for (int d = 0; d < DH; ++d) qk_cur = fmaf(sq[d], sk_cur[d], qk_cur);
        s_m = qk_cur * scale;
        s_l = 1.0f;
    }
    if (tid < DH) s_o[tid] = sv_cur[tid];
    __syncthreads();

    for (int base = 0; base < live; base += 256) {
        int n = (base + 256 < live) ? 256 : (live - base);
        float cm = -1e38f;
        for (int k = tid; k < n; k += 128) {
            int j = base + k;
            if (j == slot) {
                s_sc[k] = -1e38f;
            } else {
                const float* kj = K_bh + (long long)j * DH;
                float qk = 0.0f;
                #pragma unroll
                for (int d = 0; d < DH; ++d) qk = fmaf(kj[d], sq[d], qk);
                float sc = qk * scale;
                s_sc[k] = sc;
                if (sc > cm) cm = sc;
            }
        }
        s_red[tid] = cm;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off && s_red[tid + off] > s_red[tid]) s_red[tid] = s_red[tid + off];
            __syncthreads();
        }
        if (s_red[0] > -1e30f) {
            float m_old = s_m;
            float m_new = (m_old > s_red[0]) ? m_old : s_red[0];
            float exp_old = __expf(m_old - m_new);

            float cl = 0.0f;
            for (int k = tid; k < n; k += 128) {
                int j = base + k;
                float p = (j == slot) ? 0.0f : __expf(s_sc[k] - m_new);
                s_sc[k] = p;
                cl += p;
            }
            s_red[tid] = cl;
            __syncthreads();
            for (int off = 64; off > 0; off >>= 1) {
                if (tid < off) s_red[tid] += s_red[tid + off];
                __syncthreads();
            }
            if (tid == 0) {
                s_m = m_new;
                s_l = s_l * exp_old + s_red[0];
            }
            if (tid < DH) {
                float o_acc = s_o[tid] * exp_old;
                for (int k = 0; k < n; ++k) {
                    int j = base + k;
                    if (j != slot) o_acc = fmaf(s_sc[k], V_bh[(long long)j * DH + tid], o_acc);
                }
                s_o[tid] = o_acc;
            }
            __syncthreads();
        }
    }

    if ((h % group) == 0 && tid < DH) {
        K_bh[(long long)slot * DH + tid] = sk_cur[tid];
        V_bh[(long long)slot * DH + tid] = sv_cur[tid];
    }
    if (tid < DH) out_y[bh * DH + tid] = s_o[tid] / s_l;
}

extern "C" __global__ void plain_kv_step_f32_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    float* __restrict__ out_y,
    const int* __restrict__ step_ptr,
    int MAX_L, float scale
) {
    int bh = blockIdx.x;
    int tid = threadIdx.x;
    int pos = *step_ptr;
    int len = pos + 1;

    float* K_bh = K_cache + (long long)bh * MAX_L * DH;
    float* V_bh = V_cache + (long long)bh * MAX_L * DH;

    __shared__ float sq[DH];
    __shared__ float s_sc[256];
    __shared__ float s_o[DH];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_red[128];

    if (tid < DH) {
        sq[tid] = q_in[bh * DH + tid];
        K_bh[pos * DH + tid] = k_in[bh * DH + tid];
        V_bh[pos * DH + tid] = v_in[bh * DH + tid];
        s_o[tid] = 0.0f;
    }
    if (tid == 0) { s_m = -1e38f; s_l = 0.0f; }
    __syncthreads();

    for (int base = 0; base < len; base += 256) {
        int n = (base + 256 < len) ? 256 : (len - base);
        float cm = -1e38f;
        for (int k = tid; k < n; k += 128) {
            const float* kj = K_bh + (base + k) * DH;
            float qk = 0.0f;
            #pragma unroll
            for (int d = 0; d < DH; ++d) qk = fmaf(kj[d], sq[d], qk);
            float sc = qk * scale;
            s_sc[k] = sc;
            if (sc > cm) cm = sc;
        }
        s_red[tid] = cm;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off && s_red[tid + off] > s_red[tid]) s_red[tid] = s_red[tid + off];
            __syncthreads();
        }
        float m_old = s_m;
        float m_new = (m_old > s_red[0]) ? m_old : s_red[0];
        float exp_old = (m_old > -1e30f) ? __expf(m_old - m_new) : 0.0f;

        float cl = 0.0f;
        for (int k = tid; k < n; k += 128) {
            float p = __expf(s_sc[k] - m_new);
            s_sc[k] = p;
            cl += p;
        }
        s_red[tid] = cl;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            s_m = m_new;
            s_l = s_l * exp_old + s_red[0];
        }
        if (tid < DH) {
            float o_acc = s_o[tid] * exp_old;
            for (int k = 0; k < n; ++k) {
                o_acc = fmaf(s_sc[k], V_bh[(base + k) * DH + tid], o_acc);
            }
            s_o[tid] = o_acc;
        }
        __syncthreads();
    }

    if (tid < DH) out_y[bh * DH + tid] = s_o[tid] / s_l;
}
"""
    )


class FastDecodeCache:
    """Static-shape CUDA and CUDA-Graph autoregressive decoder for WSN and baseline models."""

    def __init__(self, model: models.Model, batch_size: int, max_len: int, device, *, tau: float = 0.0):
        self.model = model
        self.B = batch_size
        self.max_len = max_len
        self.device = torch.device(device)
        self.tau = float(tau)
        self.log_tau = math.log(tau) if tau > 0.0 else -1e30

        first_mix = model.blocks[0].mix
        if isinstance(first_mix, models.GatedDeltaNet):
            heads, dh = first_mix.H, first_mix.dh
        elif isinstance(first_mix, models.StandardAttention):
            heads, dh = first_mix.heads, model.d // first_mix.heads
        else:
            heads, dh = first_mix.heads, first_mix.dh
        self.H, self.dh, self.D = heads, dh, model.d
        self.dw, self.dt = 32, 8
        for blk in model.blocks:
            if isinstance(blk.mix, ledger.LedgerAttention):
                self.dw, self.dt = blk.mix.dw, blk.mix.dt
                break

        self.mod = nr.compile_cuda(_decode_src(self.dh, self.dw, self.dt), f"decode_d{self.dh}_w{self.dw}.cu")
        self.step_tensor = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.pos = 0

        self.block_states = []
        for blk in model.blocks:
            mix = blk.mix
            if isinstance(mix, models.GatedDeltaNet):
                self.block_states.append({
                    "kind": "G",
                    "conv_w": mix.conv.weight.view(-1, 4).float().contiguous(),
                    "conv_buf": torch.zeros((batch_size, 3 * self.D, 3), device=self.device, dtype=torch.float32),
                    "S": torch.zeros((batch_size, heads, dh, dh), device=self.device, dtype=torch.float32),
                    "o_tmp": torch.empty((batch_size, heads, dh), device=self.device, dtype=torch.float32),
                })
            elif isinstance(mix, models.StandardAttention):
                self.block_states.append({
                    "kind": "T",
                    "K": torch.empty((batch_size, heads, max_len, dh), device=self.device, dtype=torch.float32),
                    "V": torch.empty((batch_size, heads, max_len, dh), device=self.device, dtype=torch.float32),
                    "o_tmp": torch.empty((batch_size, heads, dh), device=self.device, dtype=torch.float32),
                })
            elif isinstance(mix, models.SlidingWindowAttention):
                buf_len = min(mix.window, max_len)
                self.block_states.append({
                    "kind": "S",
                    "buf_len": buf_len,
                    "kv_heads": mix.kv_heads,
                    "qkv_dim": mix.qkv_dim,
                    "conv_w": mix.conv.weight.view(-1, 4).float().contiguous(),
                    "conv_buf": torch.zeros((batch_size, mix.qkv_dim, 3), device=self.device, dtype=torch.float32),
                    "z_tmp": torch.empty((batch_size, mix.qkv_dim), device=self.device, dtype=torch.float32),
                    "K": torch.empty((batch_size, mix.kv_heads, buf_len, dh), device=self.device, dtype=torch.float32),
                    "V": torch.empty((batch_size, mix.kv_heads, buf_len, dh), device=self.device, dtype=torch.float32),
                    "o_tmp": torch.empty((batch_size, heads, dh), device=self.device, dtype=torch.float32),
                })
            elif isinstance(mix, ledger.LedgerAttention) and mix.overwrite_only:
                self.block_states.append({
                    "kind": "W",
                    "conv_w": mix.conv.weight.view(-1, 4).float().contiguous(),
                    "conv_buf": torch.zeros((batch_size, 3 * self.D, 3), device=self.device, dtype=torch.float32),
                    "z_tmp": torch.empty((batch_size, 3 * self.D), device=self.device, dtype=torch.float32),
                    "K": torch.empty((batch_size, heads, max_len, dh), device=self.device, dtype=torch.float32),
                    "V": torch.empty((batch_size, heads, max_len, dh), device=self.device, dtype=torch.float32),
                    "W": torch.empty((batch_size, heads, max_len, self.dw), device=self.device, dtype=torch.float32),
                    "S_surv": torch.full((batch_size, heads, max_len), -1e38, device=self.device, dtype=torch.float32),
                    "o_tmp": torch.empty((batch_size, heads, dh), device=self.device, dtype=torch.float32),
                })
            elif isinstance(mix, ledger.LedgerAttention):
                self.block_states.append({
                    "kind": "E",
                    "conv_w": mix.conv.weight.view(-1, 4).float().contiguous(),
                    "conv_buf": torch.zeros((batch_size, 3 * self.D, 3), device=self.device, dtype=torch.float32),
                    "z_tmp": torch.empty((batch_size, 3 * self.D), device=self.device, dtype=torch.float32),
                    "P": torch.eye(self.dt, device=self.device, dtype=torch.float32).expand(batch_size, heads, self.dt, self.dt).clone(),
                    "K": torch.empty((batch_size, heads, max_len, dh), device=self.device, dtype=torch.float32),
                    "V": torch.empty((batch_size, heads, max_len, dh + self.dt), device=self.device, dtype=torch.float32),
                    "W": torch.empty((batch_size, heads, max_len, self.dw), device=self.device, dtype=torch.float32),
                    "S_surv": torch.full((batch_size, heads, max_len), -1e38, device=self.device, dtype=torch.float32),
                    "o_tmp": torch.empty((batch_size, heads, dh), device=self.device, dtype=torch.float32),
                })
            else:
                raise ValueError(type(mix))

        self._graph = None
        self._g_tok = None
        self._g_out = None

    def reset(self):
        self.pos = 0
        self.step_tensor.zero_()
        for st in self.block_states:
            if "conv_buf" in st:
                st["conv_buf"].zero_()
            if st["kind"] == "G":
                st["S"].zero_()
            elif st["kind"] == "E":
                st["P"].copy_(torch.eye(self.dt, device=self.device, dtype=torch.float32))
                st["S_surv"].fill_(-1e38)
            elif st["kind"] == "W":
                st["S_surv"].fill_(-1e38)

    def live_ledger_retention(self) -> float:
        if self.pos == 0:
            return 1.0
        rets = []
        for st in self.block_states:
            if st["kind"] in ("E", "W"):
                alive = (st["S_surv"][:, :, : self.pos] > -1e30).float().mean().item()
                rets.append(alive)
        return sum(rets) / len(rets) if rets else 1.0

    def _forward_step_impl(self, tok_buf: torch.Tensor) -> torch.Tensor:
        b, heads, dh, d = self.B, self.H, self.dh, self.D
        bh = b * heads
        scale = 1.0 / math.sqrt(dh)

        x = self.model.emb(tok_buf)
        raw_ev = x
        for blk, st in zip(self.model.blocks, self.block_states):
            h = blk.n1(x)
            mix = blk.mix
            kind = st["kind"]

            if kind == "G":
                qkv_proj = mix.qkv(h).float().contiguous()
                ab_raw = mix.ab(h).float().contiguous()
                self.mod.launch(
                    "gdn_step_f32_kernel", bh, dh,
                    [qkv_proj, st["conv_w"], st["conv_buf"], ab_raw, mix.A_log, mix.dt_bias, st["S"], st["o_tmp"], heads],
                )
                o = mix.onorm(st["o_tmp"].to(h.dtype))
                o = o * F.silu(mix.gate(h)).view(b, heads, dh)
                x = x + mix.out(o.reshape(b, d))

            elif kind == "E":
                qkv_proj = mix.qkv(h).float().contiguous()
                c3 = 3 * d
                self.mod.launch(
                    "conv4_step_f32_kernel", (b * c3 + 255) // 256, 256,
                    [qkv_proj, st["conv_w"], st["conv_buf"], st["z_tmp"], b, c3],
                )
                z_in = st["z_tmp"]
                if mix.q_norm is not None:
                    q_r, k_r, v_r = z_in.chunk(3, -1)
                    q_n = mix.q_norm(q_r.view(b, heads, dh)).float().reshape(b, d)
                    k_n = mix.k_norm(k_r.view(b, heads, dh)).float().reshape(b, d)
                    z_in = torch.cat([q_n, k_n, v_r], dim=-1).contiguous()
                w_raw = mix.wk(h).float().contiguous()
                lam_raw = mix.lam(h).float().contiguous()
                ev = raw_ev if blk.source else h
                with torch.autocast(self.device.type, enabled=False):
                    ab_raw = mix.ab(ev.float()).float().contiguous()
                tgate_raw = mix.tgate(h).float().contiguous()
                has_frame = 1 if mix.frame is not None else 0
                frame_ptr = mix.frame.float().contiguous() if has_frame else st["o_tmp"]
                self.mod.launch(
                    "ledger_step_f32_kernel", bh, 128,
                    [
                        z_in, w_raw, lam_raw, ab_raw, frame_ptr, tgate_raw,
                        st["P"], st["K"], st["V"], st["W"], st["S_surv"], st["o_tmp"],
                        self.step_tensor, heads, self.max_len, scale, self.log_tau, has_frame,
                    ],
                )
                y = st["o_tmp"].reshape(b, d).to(h.dtype)
                x = x + mix.out(y * mix.gate(h).sigmoid())

            elif kind == "W":
                qkv_proj = mix.qkv(h).float().contiguous()
                c3 = 3 * d
                self.mod.launch(
                    "conv4_step_f32_kernel", (b * c3 + 255) // 256, 256,
                    [qkv_proj, st["conv_w"], st["conv_buf"], st["z_tmp"], b, c3],
                )
                z_in = st["z_tmp"]
                if mix.q_norm is not None:
                    q_r, k_r, v_r = z_in.chunk(3, -1)
                    q_n = mix.q_norm(q_r.view(b, heads, dh)).float().reshape(b, d)
                    k_n = mix.k_norm(k_r.view(b, heads, dh)).float().reshape(b, d)
                    z_in = torch.cat([q_n, k_n, v_r], dim=-1).contiguous()
                w_raw = mix.wk(h).float().contiguous()
                lam_raw = mix.lam(h).float().contiguous()
                self.mod.launch(
                    "ow_ledger_step_f32_kernel", bh, 128,
                    [
                        z_in, w_raw, lam_raw,
                        st["K"], st["V"], st["W"], st["S_surv"], st["o_tmp"],
                        self.step_tensor, heads, self.max_len, scale, self.log_tau,
                    ],
                )
                y = st["o_tmp"].reshape(b, d).to(h.dtype)
                x = x + mix.out(y * mix.gate(h).sigmoid())

            elif kind == "S":
                qkv_proj = mix.qkv(h).float().contiguous()
                c_qkv = st["qkv_dim"]
                self.mod.launch(
                    "conv4_step_f32_kernel", (b * c_qkv + 255) // 256, 256,
                    [qkv_proj, st["conv_w"], st["conv_buf"], st["z_tmp"], b, c_qkv],
                )
                z_in = st["z_tmp"]
                if mix.q_norm is not None:
                    q_r, k_r, v_r = z_in.split([d, mix.kv_dim, mix.kv_dim], dim=-1)
                    q_n = mix.q_norm(q_r.view(b, heads, dh)).float().reshape(b, d)
                    k_n = mix.k_norm(k_r.view(b, mix.kv_heads, dh)).float().reshape(b, mix.kv_dim)
                    z_in = torch.cat([q_n, k_n, v_r], dim=-1).contiguous()
                self.mod.launch(
                    "swa_gqa_step_f32_kernel", bh, 128,
                    [
                        z_in, st["K"], st["V"], st["o_tmp"], self.step_tensor,
                        heads, st["kv_heads"], st["buf_len"], scale,
                    ],
                )
                y = st["o_tmp"].reshape(b, d).to(h.dtype)
                x = x + mix.out(y * mix.gate(h).sigmoid())

            elif kind == "T":
                q, k, v = (t.reshape(b, heads, dh).float().contiguous() for t in mix.qkv(h).chunk(3, -1))
                if mix.rope is not None:
                    c = mix.rope.cos.index_select(0, self.step_tensor).view(1, 1, dh // 2)
                    s = mix.rope.sin.index_select(0, self.step_tensor).view(1, 1, dh // 2)
                    q1, q2 = q[..., ::2], q[..., 1::2]
                    q = torch.stack([q1 * c - q2 * s, q1 * s + q2 * c], -1).flatten(-2).contiguous()
                    k1, k2 = k[..., ::2], k[..., 1::2]
                    k = torch.stack([k1 * c - k2 * s, k1 * s + k2 * c], -1).flatten(-2).contiguous()
                self.mod.launch(
                    "plain_kv_step_f32_kernel", bh, 128,
                    [q, k, v, st["K"], st["V"], st["o_tmp"], self.step_tensor, self.max_len, scale],
                )
                y = st["o_tmp"].reshape(b, d).to(h.dtype)
                if mix.gate is not None:
                    y = y * mix.gate(h).sigmoid()
                x = x + mix.out(y)

            x = x + blk.mlp(blk.n2(x))

        h = self.model.norm(x)
        logits = F.linear(h, self.model.emb.weight)
        self.step_tensor.add_(1)
        return logits

    @torch.inference_mode()
    def capture_graph(self, dtype=torch.bfloat16):
        self.reset()
        self._g_tok = torch.zeros((self.B,), device=self.device, dtype=torch.long)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.autocast("cuda", dtype=dtype, enabled=(dtype == torch.bfloat16)):
            for _ in range(3):
                self._forward_step_impl(self._g_tok)
        torch.cuda.current_stream().wait_stream(stream)
        self.reset()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream), torch.autocast("cuda", dtype=dtype, enabled=(dtype == torch.bfloat16)):
            self._g_out = self._forward_step_impl(self._g_tok)
        self.reset()
        return self

    @torch.inference_mode()
    def step(self, token: torch.Tensor, use_graph: bool = False, dtype=torch.bfloat16) -> torch.Tensor:
        if self.pos >= self.max_len:
            raise IndexError(f"Decode position {self.pos} exceeds max_len={self.max_len}")
        if use_graph:
            if self._graph is None:
                self.capture_graph(dtype=dtype)
            self._g_tok.copy_(token)
            self._graph.replay()
            self.pos += 1
            return self._g_out
        with torch.autocast("cuda", dtype=dtype, enabled=(dtype == torch.bfloat16)):
            out = self._forward_step_impl(token)
        self.pos += 1
        return out
