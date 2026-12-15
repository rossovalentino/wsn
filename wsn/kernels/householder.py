"""Fused Householder pair construction and SO(8) orthogonal prefix scan."""

import torch

from . import runtime as nr

# Backward uses orthogonality of T_t in SO(8):
#   S_rev[t] = sum_{s >= t} P_s^T dP_s,   dT_t = P_t S_rev[t] P_{t-1}^T.
_HH_SCAN_SRC = r"""
#define CHUNK_HH 32

__device__ __forceinline__ void hh_right_mul(float s_M[8][8], const float s_u[8], float s_v[8], int row, int col) {
    if (col == 0) {
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(s_M[row][k], s_u[k], dot);
        s_v[row] = dot;
    }
    __syncthreads();
    s_M[row][col] = fmaf(-2.0f * s_v[row], s_u[col], s_M[row][col]);
    __syncthreads();
}

extern "C" __global__ void hh_chunk_scan_fwd_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ P_out,
    float* __restrict__ chunk_tot,
    int L, int N_chunks
) {
    int n = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int row = tid >> 3;
    int col = tid & 7;

    int t0 = n * CHUNK_HH;
    int clen = (t0 + CHUNK_HH <= L) ? CHUNK_HH : (L - t0);

    __shared__ float s_T[8][8];
    __shared__ float s_cur[8][8];
    __shared__ float s_u[4][8];
    __shared__ float s_v[8];

    float cur = (row == col) ? 1.0f : 0.0f;
    s_cur[row][col] = cur;
    __syncthreads();

    for (int s = 0; s < clen; ++s) {
        int t = t0 + s;
        int ab_base = (bh * L + t) * 16;
        if (tid < 16) {
            int p = tid >> 3;
            int d = tid & 7;
            s_u[2 * p][d] = a[ab_base + tid];
            s_u[2 * p + 1][d] = b[ab_base + tid];
        }
        s_T[row][col] = (row == col) ? 1.0f : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 4; ++k) hh_right_mul(s_T, s_u[k], s_v, row, col);

        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(s_T[row][k], s_cur[k][col], acc);
        __syncthreads();
        cur = acc;
        s_cur[row][col] = cur;
        P_out[(bh * L + t) * 64 + tid] = cur;
        __syncthreads();
    }
    chunk_tot[(bh * N_chunks + n) * 64 + tid] = cur;
}

extern "C" __global__ void hh_scan_carries_fwd_kernel(
    const float* __restrict__ chunk_tot,
    float* __restrict__ carries,
    int N_chunks
) {
    int bh = blockIdx.x;
    int tid = threadIdx.x;
    int row = tid >> 3;
    int col = tid & 7;

    __shared__ float s_cur[8][8];
    __shared__ float s_tot[8][8];

    float cur = (row == col) ? 1.0f : 0.0f;
    for (int n = 0; n < N_chunks; ++n) {
        carries[(bh * N_chunks + n) * 64 + tid] = cur;
        if (n + 1 < N_chunks) {
            s_cur[row][col] = cur;
            s_tot[row][col] = chunk_tot[(bh * N_chunks + n) * 64 + tid];
            __syncthreads();
            float nxt = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) nxt = fmaf(s_tot[row][k], s_cur[k][col], nxt);
            __syncthreads();
            cur = nxt;
        }
    }
}

extern "C" __global__ void hh_apply_carry_fwd_kernel(
    float* __restrict__ P,
    const float* __restrict__ carries,
    int L, int N_chunks
) {
    int n = blockIdx.x + 1;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int row = tid >> 3;
    int col = tid & 7;

    __shared__ float s_C[8][8];
    __shared__ float s_P[8][8];
    s_C[row][col] = carries[(bh * N_chunks + n) * 64 + tid];
    __syncthreads();

    int t0 = n * CHUNK_HH;
    int clen = (t0 + CHUNK_HH <= L) ? CHUNK_HH : (L - t0);
    for (int s = 0; s < clen; ++s) {
        int off = (bh * L + t0 + s) * 64;
        s_P[row][col] = P[off + tid];
        __syncthreads();
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(s_P[row][k], s_C[k][col], acc);
        __syncthreads();
        P[off + tid] = acc;
    }
}

extern "C" __global__ void hh_bwd_chunk_sum_kernel(
    const float* __restrict__ P,
    const float* __restrict__ dP,
    float* __restrict__ chunk_M_sum,
    int L, int N_chunks
) {
    int n = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int row = tid >> 3;
    int col = tid & 7;

    int t0 = n * CHUNK_HH;
    int clen = (t0 + CHUNK_HH <= L) ? CHUNK_HH : (L - t0);

    __shared__ float s_P[8][8];
    __shared__ float s_dP[8][8];

    float sum_val = 0.0f;
    for (int s = 0; s < clen; ++s) {
        int off = (bh * L + t0 + s) * 64;
        s_P[row][col] = P[off + tid];
        s_dP[row][col] = dP[off + tid];
        __syncthreads();
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(s_P[k][row], s_dP[k][col], acc);
        sum_val += acc;
        __syncthreads();
    }
    chunk_M_sum[(bh * N_chunks + n) * 64 + tid] = sum_val;
}

extern "C" __global__ void hh_bwd_du_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ rev_carry,
    float* __restrict__ da,
    float* __restrict__ db,
    int L, int N_chunks
) {
    int n = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int row = tid >> 3;
    int col = tid & 7;

    int t0 = n * CHUNK_HH;
    int clen = (t0 + CHUNK_HH <= L) ? CHUNK_HH : (L - t0);

    __shared__ float s_P[8][8];
    __shared__ float s_Pprev[8][8];
    __shared__ float s_S[8][8];
    __shared__ float s_M[8][8];
    __shared__ float s_G[8][8];
    __shared__ float s_u[4][8];
    __shared__ float s_v1[8];
    __shared__ float s_v2[8];
    __shared__ float s_du[4][8];

    float S_val = rev_carry[(bh * N_chunks + n) * 64 + tid];

    for (int s = clen - 1; s >= 0; --s) {
        int t = t0 + s;
        int off = (bh * L + t) * 64;
        s_P[row][col] = P[off + tid];
        s_G[row][col] = dP[off + tid];
        s_Pprev[row][col] = (t > 0) ? P[(bh * L + t - 1) * 64 + tid] : ((row == col) ? 1.0f : 0.0f);
        int ab_base = (bh * L + t) * 16;
        if (tid < 16) {
            int p = tid >> 3;
            int d = tid & 7;
            s_u[2 * p][d] = a[ab_base + tid];
            s_u[2 * p + 1][d] = b[ab_base + tid];
        }
        __syncthreads();

        float m_entry = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) m_entry = fmaf(s_P[k][row], s_G[k][col], m_entry);
        S_val += m_entry;
        s_S[row][col] = S_val;
        __syncthreads();

        float A_entry = 0.0f;
        float T_entry = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            A_entry = fmaf(s_P[row][k], s_S[k][col], A_entry);
            T_entry = fmaf(s_P[row][k], s_Pprev[col][k], T_entry);
        }
        s_G[row][col] = A_entry;
        __syncthreads();

        float dT_entry = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dT_entry = fmaf(s_G[row][k], s_Pprev[col][k], dT_entry);
        __syncthreads();
        s_M[row][col] = T_entry;
        s_G[row][col] = dT_entry;
        __syncthreads();

        #pragma unroll
        for (int k = 3; k >= 0; --k) {
            const float* uk = s_u[k];
            hh_right_mul(s_M, uk, s_v1, row, col);
            if (col == 0) {
                float gv = 0.0f, mv = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    gv = fmaf(s_G[row][j], uk[j], gv);
                    mv = fmaf(s_M[row][j], uk[j], mv);
                }
                s_v1[row] = gv;
                s_v2[row] = mv;
            }
            __syncthreads();
            if (row == 0) {
                float du_c = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    du_c = fmaf(s_M[r][col], s_v1[r], du_c);
                    du_c = fmaf(s_G[r][col], s_v2[r], du_c);
                }
                s_du[k][col] = -2.0f * du_c;
            }
            __syncthreads();
            s_G[row][col] = fmaf(-2.0f * s_v1[row], uk[col], s_G[row][col]);
            __syncthreads();
        }

        if (tid < 16) {
            int p = tid >> 3;
            int d = tid & 7;
            da[ab_base + tid] = s_du[2 * p][d];
            db[ab_base + tid] = s_du[2 * p + 1][d];
        }
        __syncthreads();
    }
}
"""


class _HouseholderScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        with torch.autocast(a.device.type, enabled=False):
            a_c = a.float().contiguous()
            b_c = b.float().contiguous()
            bs, h, seq_len, m, d = a_c.shape
            assert m == 2 and d == 8
            bh = bs * h
            n_chunks = (seq_len + 31) // 32

            p_out = torch.empty((bs, h, seq_len, 8, 8), device=a.device, dtype=torch.float32)
            chunk_tot = torch.empty((bh, n_chunks, 8, 8), device=a.device, dtype=torch.float32)
            mod = nr.compile_cuda(_HH_SCAN_SRC, "householder_scan.cu")
            mod.launch("hh_chunk_scan_fwd_kernel", (n_chunks, bh), 64, [a_c, b_c, p_out, chunk_tot, seq_len, n_chunks])

            if n_chunks > 1:
                carries = torch.empty_like(chunk_tot)
                mod.launch("hh_scan_carries_fwd_kernel", bh, 64, [chunk_tot, carries, n_chunks])
                mod.launch("hh_apply_carry_fwd_kernel", (n_chunks - 1, bh), 64, [p_out, carries, seq_len, n_chunks])

            ctx.save_for_backward(a_c, b_c, p_out)
            return p_out

    @staticmethod
    def backward(ctx, dp):
        with torch.autocast(dp.device.type, enabled=False):
            a_c, b_c, p_out = ctx.saved_tensors
            dp_c = dp.float().contiguous()
            bs, h, seq_len, _, _ = a_c.shape
            bh = bs * h
            n_chunks = (seq_len + 31) // 32

            chunk_m_sum = torch.empty((bh, n_chunks, 8, 8), device=a_c.device, dtype=torch.float32)
            mod = nr.compile_cuda(_HH_SCAN_SRC, "householder_scan.cu")
            mod.launch("hh_bwd_chunk_sum_kernel", (n_chunks, bh), 64, [p_out, dp_c, chunk_m_sum, seq_len, n_chunks])

            rev_carry = torch.zeros_like(chunk_m_sum)
            if n_chunks > 1:
                rev_carry[:, :-1] = chunk_m_sum[:, 1:].flip(1).cumsum(dim=1).flip(1)

            da = torch.empty_like(a_c)
            db = torch.empty_like(b_c)
            mod.launch("hh_bwd_du_kernel", (n_chunks, bh), 64, [a_c, b_c, p_out, dp_c, rev_carry, da, db, seq_len, n_chunks])
            return da.to(a_c.dtype), db.to(b_c.dtype)


def householder_scan_cuda(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _HouseholderScanFn.apply(a, b)
