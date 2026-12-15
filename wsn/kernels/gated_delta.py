"""CUDA kernels for Gated DeltaNet: register-resident recurrence and chunk-32 WY Tensor-Core."""

import torch

from . import runtime as nr


def _io_helpers(is_bf16: bool) -> str:
    if is_bf16:
        return """
typedef unsigned short IO_T;
__device__ __forceinline__ float io_to_f32(unsigned short x) {
    return __uint_as_float(((unsigned int)x) << 16);
}
__device__ __forceinline__ unsigned short f32_to_io(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
}
"""
    return """
typedef float IO_T;
__device__ __forceinline__ float io_to_f32(float x) { return x; }
__device__ __forceinline__ float f32_to_io(float x) { return x; }
"""


def _recurrent_src(dh: int, is_bf16: bool) -> str:
    assert dh in (32, 64), f"Unsupported dh={dh}"
    return (
        f"#define DH {dh}\n"
        + _io_helpers(is_bf16)
        + r"""
__device__ __forceinline__ float sig_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return (x > 20.0f) ? x : __logf(1.0f + __expf(x)); }

__device__ __forceinline__ void block_sum2_f(float v1, float v2, float& out1, float& out2, float* sm_w) {
    v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 16);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 2);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 1);
#if DH == 64
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        sm_w[wid] = v1;
        sm_w[2 + wid] = v2;
    }
    __syncthreads();
    out1 = sm_w[0] + sm_w[1];
    out2 = sm_w[2] + sm_w[3];
#else
    out1 = v1;
    out2 = v2;
#endif
}

__device__ __forceinline__ void block_sum_fd(float vf, double vd, float& out_f, double& out_d, float* sm_f, double* sm_d) {
    vf += __shfl_xor_sync(0xffffffffu, vf, 16);
    vf += __shfl_xor_sync(0xffffffffu, vf, 8);
    vf += __shfl_xor_sync(0xffffffffu, vf, 4);
    vf += __shfl_xor_sync(0xffffffffu, vf, 2);
    vf += __shfl_xor_sync(0xffffffffu, vf, 1);
    vd += __shfl_xor_sync(0xffffffffu, vd, 16);
    vd += __shfl_xor_sync(0xffffffffu, vd, 8);
    vd += __shfl_xor_sync(0xffffffffu, vd, 4);
    vd += __shfl_xor_sync(0xffffffffu, vd, 2);
    vd += __shfl_xor_sync(0xffffffffu, vd, 1);
#if DH == 64
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        sm_f[wid] = vf;
        sm_d[wid] = vd;
    }
    __syncthreads();
    out_f = sm_f[0] + sm_f[1];
    out_d = sm_d[0] + sm_d[1];
#else
    __syncthreads();
    out_f = vf;
    out_d = vd;
#endif
}

extern "C" __global__ void gdn_rec_fwd_kernel(
    const IO_T* __restrict__ qkv,
    const IO_T* __restrict__ ab_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    IO_T* __restrict__ o_out,
    float* __restrict__ qn_save,
    float* __restrict__ kn_save,
    float* __restrict__ u_save,
    float* __restrict__ p_save,
    float* __restrict__ o_save,
    float* __restrict__ rq_save,
    float* __restrict__ rk_save,
    int L, int H
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int col = threadIdx.x;
    int D = H * DH;

    float S_col[DH];
    #pragma unroll
    for (int r = 0; r < DH; ++r) S_col[r] = 0.0f;

    __shared__ float sq[DH];
    __shared__ float sk[DH];
    __shared__ float sv[DH];
    __shared__ float sm_red[4];

    float A_val = __expf(A_log[h]);
    float dt_b = dt_bias[h];
    long long bh_vec_base = (long long)bh * L * DH;
    long long bh_sc_base = (long long)bh * L;

    for (int t = 0; t < L; ++t) {
        long long qkv_base = ((long long)b * L + t) * 3 * D;
        float qr = io_to_f32(qkv[qkv_base + h * DH + col]);
        float kr = io_to_f32(qkv[qkv_base + D + h * DH + col]);
        float vr = io_to_f32(qkv[qkv_base + 2 * D + h * DH + col]);

        float q2_sum, k2_sum;
        block_sum2_f(qr * qr, kr * kr, q2_sum, k2_sum, sm_red);
        float rq = sqrtf(q2_sum);
        float rk = sqrtf(k2_sum);
        float qn = qr / (rq + 1e-6f);
        float kn = kr / (rk + 1e-6f);
        sq[col] = qn;
        sk[col] = kn;
        sv[col] = vr;
        __syncthreads();

        long long ab_off = ((long long)b * L + t) * 2 * H;
        float bl = io_to_f32(ab_raw[ab_off + h]);
        float al = io_to_f32(ab_raw[ab_off + H + h]);
        float beta = sig_f(bl) * 2.0f;
        float alpha = __expf(-A_val * softplus_f(al + dt_b));

        float kS = 0.0f;
        #pragma unroll
        for (int r = 0; r < DH; ++r) kS = fmaf(sk[r], S_col[r], kS);

        float u_c = beta * (sv[col] - alpha * kS);
        float o_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            float s_new = fmaf(alpha, S_col[r], sk[r] * u_c);
            S_col[r] = s_new;
            o_c = fmaf(sq[r], s_new, o_c);
        }

        long long out_off = (((long long)b * L + t) * H + h) * DH + col;
        o_out[out_off] = f32_to_io(o_c);

        long long sv_off = bh_vec_base + (long long)t * DH + col;
        qn_save[sv_off] = qn;
        kn_save[sv_off] = kn;
        u_save[sv_off] = u_c;
        p_save[sv_off] = kS;
        o_save[sv_off] = o_c;
        if (col == 0) {
            rq_save[bh_sc_base + t] = rq;
            rk_save[bh_sc_base + t] = rk;
        }
        __syncthreads();
    }
}

// Backward pass 1: reverse recurrence with FP64 scalar Z_t = <S_t, dS_t> identity.
extern "C" __global__ void gdn_rec_bwd_pass1_kernel(
    const IO_T* __restrict__ qkv,
    const IO_T* __restrict__ ab_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ qn_save,
    const float* __restrict__ kn_save,
    const float* __restrict__ u_save,
    const float* __restrict__ p_save,
    const float* __restrict__ o_save,
    const IO_T* __restrict__ dO,
    IO_T* __restrict__ dqkv,
    IO_T* __restrict__ dab_raw,
    float* __restrict__ dA_log_out,
    float* __restrict__ ddt_bias_out,
    float* __restrict__ dk1_out,
    float* __restrict__ dp_out,
    int L, int H
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int col = threadIdx.x;
    int D = H * DH;

    float dS_col[DH];
    #pragma unroll
    for (int r = 0; r < DH; ++r) dS_col[r] = 0.0f;

    __shared__ float sq[DH];
    __shared__ float sk[DH];
    __shared__ float s_dk_mat[DH][DH + 1];
    __shared__ float sm_f[2];
    __shared__ double sm_d[2];

    float A_val = __expf(A_log[h]);
    float dt_b = dt_bias[h];
    long long bh_vec_base = (long long)bh * L * DH;
    double Z = 0.0;
    float dA_acc = 0.0f;
    float ddt_acc = 0.0f;

    for (int t = L - 1; t >= 0; --t) {
        long long sv_off = bh_vec_base + (long long)t * DH + col;
        float qn = qn_save[sv_off];
        float kn = kn_save[sv_off];
        float u_c = u_save[sv_off];
        float p_c = p_save[sv_off];
        float o_c = o_save[sv_off];
        float do_c = io_to_f32(dO[(((long long)b * L + t) * H + h) * DH + col]);
        float v_c = io_to_f32(qkv[(((long long)b * L + t) * 3 * D) + 2 * D + h * DH + col]);

        sq[col] = qn;
        sk[col] = kn;
        __syncthreads();

        long long ab_off = ((long long)b * L + t) * 2 * H;
        float bl = io_to_f32(ab_raw[ab_off + h]);
        float al = io_to_f32(ab_raw[ab_off + H + h]);
        float sig_bl = sig_f(bl);
        float beta = sig_bl * 2.0f;
        float x_sp = al + dt_b;
        float sp = softplus_f(x_sp);
        float alpha = __expf(-A_val * sp);

        float du_c = 0.0f;
        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            float dSt = fmaf(sq[r], do_c, dS_col[r]);
            dS_col[r] = dSt;
            du_c = fmaf(sk[r], dSt, du_c);
        }

        float dv_c = beta * du_c;
        float dp_c = -beta * alpha * du_c;

        #pragma unroll
        for (int r = 0; r < DH; ++r) {
            s_dk_mat[r][col] = dS_col[r] * u_c;
            dS_col[r] = fmaf(alpha, dS_col[r], sk[r] * dp_c);
        }

        float db_sum;
        double dz_sum;
        block_sum_fd(
            (v_c - alpha * p_c) * du_c,
            (double)o_c * (double)do_c - (double)u_c * (double)du_c + (double)p_c * (double)dp_c,
            db_sum, dz_sum, sm_f, sm_d
        );

        float dk1_c = 0.0f;
        #pragma unroll
        for (int j = 0; j < DH; ++j) dk1_c += s_dk_mat[col][j];

        dqkv[(((long long)b * L + t) * 3 * D) + 2 * D + h * DH + col] = f32_to_io(dv_c);
        dp_out[sv_off] = dp_c;
        dk1_out[sv_off] = dk1_c;

        if (col == 0) {
            Z += dz_sum;
            float d_la = (float)Z;
            float d_bl = db_sum * 2.0f * sig_bl * (1.0f - sig_bl);
            float d_sp = d_la * (-A_val);
            float d_al = d_sp * sig_f(x_sp);
            dab_raw[ab_off + h] = f32_to_io(d_bl);
            dab_raw[ab_off + H + h] = f32_to_io(d_al);
            dA_acc += d_la * (-A_val * sp);
            ddt_acc += d_al;
        }
        __syncthreads();
    }

    if (col == 0) {
        atomicAdd(dA_log_out + h, dA_acc);
        atomicAdd(ddt_bias_out + h, ddt_acc);
    }
}

// Backward pass 2: forward state replay and L2 normalization Jacobian for Q and K.
extern "C" __global__ void gdn_rec_bwd_pass2_kernel(
    const IO_T* __restrict__ ab_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ qn_save,
    const float* __restrict__ kn_save,
    const float* __restrict__ u_save,
    const float* __restrict__ rq_save,
    const float* __restrict__ rk_save,
    const IO_T* __restrict__ dO,
    const float* __restrict__ dp,
    const float* __restrict__ dk1,
    IO_T* __restrict__ dqkv,
    int L, int H
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int row = threadIdx.x;
    int D = H * DH;

    float S_row[DH];
    #pragma unroll
    for (int c = 0; c < DH; ++c) S_row[c] = 0.0f;

    __shared__ float su[DH];
    __shared__ float sdo[DH];
    __shared__ float sdp[DH];
    __shared__ float sm_red[4];

    float A_val = __expf(A_log[h]);
    float dt_b = dt_bias[h];
    long long bh_vec_base = (long long)bh * L * DH;
    long long bh_sc_base = (long long)bh * L;

    for (int t = 0; t < L; ++t) {
        long long sv_off = bh_vec_base + (long long)t * DH + row;
        float qn = qn_save[sv_off];
        float kn = kn_save[sv_off];
        su[row] = u_save[sv_off];
        sdo[row] = io_to_f32(dO[(((long long)b * L + t) * H + h) * DH + row]);
        sdp[row] = dp[sv_off];
        __syncthreads();

        long long ab_off = ((long long)b * L + t) * 2 * H;
        float al = io_to_f32(ab_raw[ab_off + H + h]);
        float alpha = __expf(-A_val * softplus_f(al + dt_b));

        float dk2_r = 0.0f;
        float dq_n = 0.0f;
        #pragma unroll
        for (int c = 0; c < DH; ++c) {
            float s_prev = S_row[c];
            dk2_r = fmaf(s_prev, sdp[c], dk2_r);
            float s_new = fmaf(alpha, s_prev, kn * su[c]);
            S_row[c] = s_new;
            dq_n = fmaf(s_new, sdo[c], dq_n);
        }
        float dk_n = dk1[sv_off] + dk2_r;

        float rq = rq_save[bh_sc_base + t];
        float rk = rk_save[bh_sc_base + t];
        float qdot, kdot;
        block_sum2_f(qn * dq_n, kn * dk_n, qdot, kdot, sm_red);

        float sq_s = rq + 1e-6f;
        float sk_s = rk + 1e-6f;
        float dq_raw = (rq > 1e-12f) ? ((dq_n - qn * (qdot * sq_s / rq)) / sq_s) : (dq_n / sq_s);
        float dk_raw = (rk > 1e-12f) ? ((dk_n - kn * (kdot * sk_s / rk)) / sk_s) : (dk_n / sk_s);

        long long qkv_base = ((long long)b * L + t) * 3 * D;
        dqkv[qkv_base + h * DH + row] = f32_to_io(dq_raw);
        dqkv[qkv_base + D + h * DH + row] = f32_to_io(dk_raw);
        __syncthreads();
    }
}
"""
    )


class _GatedDeltaRecurrentFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, ab_raw, a_log, dt_bias, heads: int):
        with torch.autocast(qkv.device.type, enabled=False):
            is_bf16 = qkv.dtype == torch.bfloat16
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            qkv_c = qkv.to(io_dt).contiguous()
            ab_c = ab_raw.to(io_dt).contiguous()
            a_f = a_log.float().contiguous()
            dt_f = dt_bias.float().contiguous()

            b, seq_len, c3 = qkv_c.shape
            d = c3 // 3
            dh = d // heads
            bh = b * heads

            o_out = torch.empty((b, seq_len, heads, dh), device=qkv.device, dtype=io_dt)
            qn_s = torch.empty((bh, seq_len, dh), device=qkv.device, dtype=torch.float32)
            kn_s = torch.empty((bh, seq_len, dh), device=qkv.device, dtype=torch.float32)
            u_s = torch.empty((bh, seq_len, dh), device=qkv.device, dtype=torch.float32)
            p_s = torch.empty((bh, seq_len, dh), device=qkv.device, dtype=torch.float32)
            o_s = torch.empty((bh, seq_len, dh), device=qkv.device, dtype=torch.float32)
            rq_s = torch.empty((bh, seq_len), device=qkv.device, dtype=torch.float32)
            rk_s = torch.empty((bh, seq_len), device=qkv.device, dtype=torch.float32)

            mod = nr.compile_cuda(_recurrent_src(dh, is_bf16), f"gdn_rec_d{dh}_{'bf16' if is_bf16 else 'f32'}.cu")
            mod.launch(
                "gdn_rec_fwd_kernel", bh, dh,
                [qkv_c, ab_c, a_f, dt_f, o_out, qn_s, kn_s, u_s, p_s, o_s, rq_s, rk_s, seq_len, heads],
            )
            ctx.save_for_backward(qkv_c, ab_c, a_f, dt_f, qn_s, kn_s, u_s, p_s, o_s, rq_s, rk_s)
            ctx.meta = (heads, dh, is_bf16, qkv.dtype, ab_raw.dtype, a_log.dtype, dt_bias.dtype)
            return o_out

    @staticmethod
    def backward(ctx, do):
        with torch.autocast(do.device.type, enabled=False):
            qkv_c, ab_c, a_f, dt_f, qn_s, kn_s, u_s, p_s, o_s, rq_s, rk_s = ctx.saved_tensors
            heads, dh, is_bf16, qkv_dt, ab_dt, a_dt, dt_dt = ctx.meta
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            do_c = do.to(io_dt).contiguous()

            b, seq_len, _ = qkv_c.shape
            bh = b * heads
            dqkv = torch.empty_like(qkv_c)
            dab = torch.empty_like(ab_c)
            da = torch.zeros_like(a_f)
            ddt = torch.zeros_like(dt_f)
            dk1 = torch.empty((bh, seq_len, dh), device=qkv_c.device, dtype=torch.float32)
            dp = torch.empty((bh, seq_len, dh), device=qkv_c.device, dtype=torch.float32)

            mod = nr.compile_cuda(_recurrent_src(dh, is_bf16), f"gdn_rec_d{dh}_{'bf16' if is_bf16 else 'f32'}.cu")
            mod.launch(
                "gdn_rec_bwd_pass1_kernel", bh, dh,
                [qkv_c, ab_c, a_f, dt_f, qn_s, kn_s, u_s, p_s, o_s, do_c, dqkv, dab, da, ddt, dk1, dp, seq_len, heads],
            )
            mod.launch(
                "gdn_rec_bwd_pass2_kernel", bh, dh,
                [ab_c, a_f, dt_f, qn_s, kn_s, u_s, rq_s, rk_s, do_c, dp, dk1, dqkv, seq_len, heads],
            )
            return dqkv.to(qkv_dt), dab.to(ab_dt), da.to(a_dt), ddt.to(dt_dt), None


def gated_delta_recurrent(qkv, ab_raw, a_log, dt_bias, heads: int):
    return _GatedDeltaRecurrentFn.apply(qkv, ab_raw, a_log, dt_bias, heads)


def _chunk_tc_src(dh: int, is_bf16: bool) -> str:
    assert dh in (32, 64), f"Unsupported dh={dh}"
    return (
        f"#define DH {dh}\n"
        f"#define DH8 {dh // 8}\n"
        f"#define C_SZ 32\n"
        f"#define C8 4\n"
        + _io_helpers(is_bf16)
        + r"""
__device__ __forceinline__ unsigned f32_to_tf32(float x) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float sig_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return (x > 20.0f) ? x : __logf(1.0f + __expf(x)); }

__device__ __forceinline__ void mma_tf32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Forward pass 1: normalize q/k, compute chunk decay cumsum g, solve 32x32 WY system -> A_inv, Ut, W.
extern "C" __global__ void gdn_tc_prep_wy_kernel(
    const IO_T* __restrict__ qkv,
    const IO_T* __restrict__ ab_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ qn_out,
    float* __restrict__ kn_out,
    float* __restrict__ Ut_out,
    float* __restrict__ W_out,
    float* __restrict__ Ainv_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    float* __restrict__ rq_out,
    float* __restrict__ rk_out,
    int L, int H, int N
) {
    int n = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;
    int t0 = n * 32;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g_idx = lane >> 2;
    int t_idx = lane & 3;

    __shared__ float s_k[32][DH + 1];
    __shared__ float s_v[32][DH + 1];
    __shared__ unsigned s_tf[32][DH + 1];
    __shared__ float s_A[32][33];
    __shared__ float s_Ainv[32][33];
    __shared__ float s_g[32];
    __shared__ float s_beta[32];

    long long cn_base = ((long long)bh * N + n) * 32;
    long long cn_vec = cn_base * DH;

    for (int r_off = 0; r_off < 8; ++r_off) {
        int i = warp * 8 + r_off;
        int gi = t0 + i;
        float qr0 = 0.0f, qr1 = 0.0f, kr0 = 0.0f, kr1 = 0.0f, vr0 = 0.0f, vr1 = 0.0f;
        if (gi < L) {
            long long qb = ((long long)b * L + gi) * 3 * D + h * DH;
            qr0 = io_to_f32(qkv[qb + lane]);
            kr0 = io_to_f32(qkv[qb + D + lane]);
            vr0 = io_to_f32(qkv[qb + 2 * D + lane]);
#if DH == 64
            qr1 = io_to_f32(qkv[qb + lane + 32]);
            kr1 = io_to_f32(qkv[qb + D + lane + 32]);
            vr1 = io_to_f32(qkv[qb + 2 * D + lane + 32]);
#endif
        }
        float rq = sqrtf(warp_sum(qr0 * qr0 + qr1 * qr1));
        float rk = sqrtf(warp_sum(kr0 * kr0 + kr1 * kr1));
        float inv_q = 1.0f / (rq + 1e-6f);
        float inv_k = 1.0f / (rk + 1e-6f);
        float qn0 = qr0 * inv_q, kn0 = kr0 * inv_k;
        qn_out[cn_vec + i * DH + lane] = qn0;
        kn_out[cn_vec + i * DH + lane] = kn0;
        s_k[i][lane] = kn0;
        s_v[i][lane] = vr0;
        s_tf[i][lane] = f32_to_tf32(kn0);
#if DH == 64
        float qn1 = qr1 * inv_q, kn1 = kr1 * inv_k;
        qn_out[cn_vec + i * DH + lane + 32] = qn1;
        kn_out[cn_vec + i * DH + lane + 32] = kn1;
        s_k[i][lane + 32] = kn1;
        s_v[i][lane + 32] = vr1;
        s_tf[i][lane + 32] = f32_to_tf32(kn1);
#endif
        if (lane == 0) {
            rq_out[cn_base + i] = rq;
            rk_out[cn_base + i] = rk;
        }
    }

    if (warp == 0) {
        int gi = t0 + lane;
        float beta_v = 0.0f, la_v = 0.0f;
        if (gi < L) {
            long long ab_off = ((long long)b * L + gi) * 2 * H;
            float bl = io_to_f32(ab_raw[ab_off + h]);
            float al = io_to_f32(ab_raw[ab_off + H + h]);
            beta_v = sig_f(bl) * 2.0f;
            la_v = -__expf(A_log[h]) * softplus_f(al + dt_bias[h]);
        }
        float g_v = la_v;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xffffffffu, g_v, off);
            if (lane >= off) g_v += up;
        }
        s_g[lane] = g_v;
        s_beta[lane] = beta_v;
        g_out[cn_base + lane] = g_v;
        beta_out[cn_base + lane] = beta_v;
    }
    __syncthreads();

    int w_row = (warp >> 1) * 16;
    int w_col = (warp & 1) * 16;
    int r_a = w_row + g_idx, r_b = r_a + 8;
    float ba = s_beta[r_a], bb = s_beta[r_b];
    float ga = s_g[r_a], gb = s_g[r_b];

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int c0 = w_col + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < DH8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     s_tf[r_a][k0 + t_idx], s_tf[r_b][k0 + t_idx],
                     s_tf[r_a][k0 + t_idx + 4], s_tf[r_b][k0 + t_idx + 4],
                     s_tf[c0 + g_idx][k0 + t_idx], s_tf[c0 + g_idx][k0 + t_idx + 4],
                     d0, d1, d2, d3);
        }
        int col0 = c0 + 2 * t_idx, col1 = col0 + 1;
        s_A[r_a][col0] = (r_a > col0) ? (ba * d0 * __expf(ga - s_g[col0])) : 0.0f;
        s_A[r_a][col1] = (r_a > col1) ? (ba * d1 * __expf(ga - s_g[col1])) : 0.0f;
        s_A[r_b][col0] = (r_b > col0) ? (bb * d2 * __expf(gb - s_g[col0])) : 0.0f;
        s_A[r_b][col1] = (r_b > col1) ? (bb * d3 * __expf(gb - s_g[col1])) : 0.0f;
    }
    __syncthreads();

    if (tid < 32) {
        int j = tid;
        for (int i = 0; i < j; ++i) s_Ainv[i][j] = 0.0f;
        s_Ainv[j][j] = 1.0f;
        for (int i = j + 1; i < 32; ++i) {
            float sum = 0.0f;
            for (int m = j; m < i; ++m) sum = fmaf(s_A[i][m], s_Ainv[m][j], sum);
            s_Ainv[i][j] = -sum;
        }
    }
    __syncthreads();

    long long ainv_base = ((long long)bh * N + n) * 1024;
    for (int idx = tid; idx < 1024; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        float av = s_Ainv[r][c];
        Ainv_out[ainv_base + idx] = av;
        reinterpret_cast<unsigned*>(s_A[r])[c] = f32_to_tf32(av);
    }
    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        s_tf[r][d] = f32_to_tf32(s_beta[r] * s_v[r][d]);
    }
    __syncthreads();

    int wy_row = (warp & 1) * 16;
    int wy_half = warp >> 1;
    int ra = wy_row + g_idx, rb = ra + 8;
    const unsigned* ainv_u = reinterpret_cast<const unsigned*>(s_A);

    #pragma unroll
    for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
        int nt = idx_n * 2 + wy_half;
        int d_col = nt * 8 + g_idx;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < C8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     ainv_u[ra * 33 + k0 + t_idx], ainv_u[rb * 33 + k0 + t_idx],
                     ainv_u[ra * 33 + k0 + t_idx + 4], ainv_u[rb * 33 + k0 + t_idx + 4],
                     s_tf[k0 + t_idx][d_col], s_tf[k0 + t_idx + 4][d_col],
                     d0, d1, d2, d3);
        }
        Ut_out[cn_vec + ra * DH + nt * 8 + 2 * t_idx]     = d0;
        Ut_out[cn_vec + ra * DH + nt * 8 + 2 * t_idx + 1] = d1;
        Ut_out[cn_vec + rb * DH + nt * 8 + 2 * t_idx]     = d2;
        Ut_out[cn_vec + rb * DH + nt * 8 + 2 * t_idx + 1] = d3;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        s_tf[r][d] = f32_to_tf32(s_beta[r] * __expf(s_g[r]) * s_k[r][d]);
    }
    __syncthreads();

    #pragma unroll
    for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
        int nt = idx_n * 2 + wy_half;
        int d_col = nt * 8 + g_idx;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < C8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     ainv_u[ra * 33 + k0 + t_idx], ainv_u[rb * 33 + k0 + t_idx],
                     ainv_u[ra * 33 + k0 + t_idx + 4], ainv_u[rb * 33 + k0 + t_idx + 4],
                     s_tf[k0 + t_idx][d_col], s_tf[k0 + t_idx + 4][d_col],
                     d0, d1, d2, d3);
        }
        W_out[cn_vec + ra * DH + nt * 8 + 2 * t_idx]     = d0;
        W_out[cn_vec + ra * DH + nt * 8 + 2 * t_idx + 1] = d1;
        W_out[cn_vec + rb * DH + nt * 8 + 2 * t_idx]     = d2;
        W_out[cn_vec + rb * DH + nt * 8 + 2 * t_idx + 1] = d3;
    }
}

// Forward pass 2: inter-chunk state recurrence in registers over N = ceil(L / 32) chunks.
extern "C" __global__ void gdn_tc_state_fwd_kernel(
    const float* __restrict__ kn,
    const float* __restrict__ Ut,
    const float* __restrict__ W,
    const float* __restrict__ g,
    float* __restrict__ U_out,
    float* __restrict__ S_ckpt,
    int N
) {
    int bh = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g_idx = lane >> 2;
    int t_idx = lane & 3;

#if DH == 64
    const int s_row0 = warp * 16;
    const int s_col0 = 0;
    const int S_NT = 8;
#else
    const int s_row0 = (warp >> 1) * 16;
    const int s_col0 = (warp & 1) * 16;
    const int S_NT = 2;
#endif
    float S_frag[S_NT][4];
    #pragma unroll
    for (int nt = 0; nt < S_NT; ++nt) {
        S_frag[nt][0] = S_frag[nt][1] = S_frag[nt][2] = S_frag[nt][3] = 0.0f;
    }

    __shared__ unsigned s_S[DH][DH + 1];
    __shared__ unsigned s_M1[32][DH + 1];
    __shared__ unsigned s_U[32][DH + 1];
    __shared__ float s_g[32];

    int u_row = (warp & 1) * 16;
    int u_half = warp >> 1;
    int ra = u_row + g_idx, rb = ra + 8;

    for (int n = 0; n < N; ++n) {
        long long cn_base = ((long long)bh * N + n) * 32;
        long long cn_vec = cn_base * DH;
        long long s_base = ((long long)bh * N + n) * DH * DH;

        int sr_a = s_row0 + g_idx, sr_b = sr_a + 8;
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            int sc = s_col0 + nt * 8 + 2 * t_idx;
            S_ckpt[s_base + sr_a * DH + sc]     = S_frag[nt][0];
            S_ckpt[s_base + sr_a * DH + sc + 1] = S_frag[nt][1];
            S_ckpt[s_base + sr_b * DH + sc]     = S_frag[nt][2];
            S_ckpt[s_base + sr_b * DH + sc + 1] = S_frag[nt][3];
            s_S[sr_a][sc]     = f32_to_tf32(S_frag[nt][0]);
            s_S[sr_a][sc + 1] = f32_to_tf32(S_frag[nt][1]);
            s_S[sr_b][sc]     = f32_to_tf32(S_frag[nt][2]);
            s_S[sr_b][sc + 1] = f32_to_tf32(S_frag[nt][3]);
        }
        for (int idx = tid; idx < 32 * DH; idx += 128) {
            int r = idx / DH, d = idx % DH;
            s_M1[r][d] = f32_to_tf32(W[cn_vec + idx]);
        }
        if (tid < 32) s_g[tid] = g[cn_base + tid];
        __syncthreads();

        #pragma unroll
        for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
            int nt = idx_n * 2 + u_half;
            int d_col = nt * 8 + g_idx;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < DH8; ++kk) {
                int k0 = kk * 8;
                mma_tf32(d0, d1, d2, d3,
                         s_M1[ra][k0 + t_idx], s_M1[rb][k0 + t_idx],
                         s_M1[ra][k0 + t_idx + 4], s_M1[rb][k0 + t_idx + 4],
                         s_S[k0 + t_idx][d_col], s_S[k0 + t_idx + 4][d_col],
                         d0, d1, d2, d3);
            }
            int dc0 = nt * 8 + 2 * t_idx;
            float u0 = Ut[cn_vec + ra * DH + dc0]     - d0;
            float u1 = Ut[cn_vec + ra * DH + dc0 + 1] - d1;
            float u2 = Ut[cn_vec + rb * DH + dc0]     - d2;
            float u3 = Ut[cn_vec + rb * DH + dc0 + 1] - d3;
            U_out[cn_vec + ra * DH + dc0]     = u0;
            U_out[cn_vec + ra * DH + dc0 + 1] = u1;
            U_out[cn_vec + rb * DH + dc0]     = u2;
            U_out[cn_vec + rb * DH + dc0 + 1] = u3;
            s_U[ra][dc0]     = f32_to_tf32(u0);
            s_U[ra][dc0 + 1] = f32_to_tf32(u1);
            s_U[rb][dc0]     = f32_to_tf32(u2);
            s_U[rb][dc0 + 1] = f32_to_tf32(u3);
        }
        __syncthreads();

        float g_last = s_g[31];
        float dec_last = __expf(g_last);
        for (int idx = tid; idx < 32 * DH; idx += 128) {
            int r = idx / DH, d = idx % DH;
            s_M1[r][d] = f32_to_tf32(kn[cn_vec + idx] * __expf(g_last - s_g[r]));
        }
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            S_frag[nt][0] *= dec_last; S_frag[nt][1] *= dec_last;
            S_frag[nt][2] *= dec_last; S_frag[nt][3] *= dec_last;
            int d_col = s_col0 + nt * 8 + g_idx;
            #pragma unroll
            for (int kk = 0; kk < C8; ++kk) {
                int k0 = kk * 8;
                mma_tf32(S_frag[nt][0], S_frag[nt][1], S_frag[nt][2], S_frag[nt][3],
                         s_M1[k0 + t_idx][sr_a], s_M1[k0 + t_idx][sr_b],
                         s_M1[k0 + t_idx + 4][sr_a], s_M1[k0 + t_idx + 4][sr_b],
                         s_U[k0 + t_idx][d_col], s_U[k0 + t_idx + 4][d_col],
                         S_frag[nt][0], S_frag[nt][1], S_frag[nt][2], S_frag[nt][3]);
            }
        }
        __syncthreads();
    }
}

// Forward pass 3: parallel intra-chunk output O_n = exp(g) * (Q_n @ S_n) + L_n @ U_n.
extern "C" __global__ void gdn_tc_out_fwd_kernel(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ U,
    const float* __restrict__ S_ckpt,
    const float* __restrict__ g,
    IO_T* __restrict__ o_out,
    int L, int H, int N
) {
    int n = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh - b * H;
    int t0 = n * 32;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g_idx = lane >> 2;
    int t_idx = lane & 3;

    __shared__ unsigned s_S[DH][DH + 1];
    __shared__ unsigned s_Q[32][DH + 1];
    __shared__ unsigned s_KU[32][DH + 1];
    __shared__ unsigned s_L[32][33];
    __shared__ float s_g[32];

    long long cn_base = ((long long)bh * N + n) * 32;
    long long cn_vec = cn_base * DH;
    long long s_base = ((long long)bh * N + n) * DH * DH;

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        s_Q[r][d] = f32_to_tf32(qn[cn_vec + idx]);
        s_KU[r][d] = f32_to_tf32(kn[cn_vec + idx]);
    }
    for (int idx = tid; idx < DH * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        s_S[r][d] = f32_to_tf32(S_ckpt[s_base + idx]);
    }
    if (tid < 32) s_g[tid] = g[cn_base + tid];
    __syncthreads();

    int w_row = (warp >> 1) * 16;
    int w_col = (warp & 1) * 16;
    int r_a = w_row + g_idx, r_b = r_a + 8;
    float ga = s_g[r_a], gb = s_g[r_b];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int c0 = w_col + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < DH8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     s_Q[r_a][k0 + t_idx], s_Q[r_b][k0 + t_idx],
                     s_Q[r_a][k0 + t_idx + 4], s_Q[r_b][k0 + t_idx + 4],
                     s_KU[c0 + g_idx][k0 + t_idx], s_KU[c0 + g_idx][k0 + t_idx + 4],
                     d0, d1, d2, d3);
        }
        int col0 = c0 + 2 * t_idx, col1 = col0 + 1;
        s_L[r_a][col0] = f32_to_tf32((r_a >= col0) ? (d0 * __expf(ga - s_g[col0])) : 0.0f);
        s_L[r_a][col1] = f32_to_tf32((r_a >= col1) ? (d1 * __expf(ga - s_g[col1])) : 0.0f);
        s_L[r_b][col0] = f32_to_tf32((r_b >= col0) ? (d2 * __expf(gb - s_g[col0])) : 0.0f);
        s_L[r_b][col1] = f32_to_tf32((r_b >= col1) ? (d3 * __expf(gb - s_g[col1])) : 0.0f);
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        s_KU[r][d] = f32_to_tf32(U[cn_vec + idx]);
    }
    __syncthreads();

    int o_row = (warp & 1) * 16;
    int o_half = warp >> 1;
    int ra = o_row + g_idx, rb = ra + 8;
    float ega = __expf(s_g[ra]), egb = __expf(s_g[rb]);
    int gia = t0 + ra, gib = t0 + rb;

    #pragma unroll
    for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
        int nt = idx_n * 2 + o_half;
        int d_col = nt * 8 + g_idx;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < DH8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(q0, q1, q2, q3,
                     s_Q[ra][k0 + t_idx], s_Q[rb][k0 + t_idx],
                     s_Q[ra][k0 + t_idx + 4], s_Q[rb][k0 + t_idx + 4],
                     s_S[k0 + t_idx][d_col], s_S[k0 + t_idx + 4][d_col],
                     q0, q1, q2, q3);
        }
        q0 *= ega; q1 *= ega; q2 *= egb; q3 *= egb;
        #pragma unroll
        for (int kk = 0; kk < C8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(q0, q1, q2, q3,
                     s_L[ra][k0 + t_idx], s_L[rb][k0 + t_idx],
                     s_L[ra][k0 + t_idx + 4], s_L[rb][k0 + t_idx + 4],
                     s_KU[k0 + t_idx][d_col], s_KU[k0 + t_idx + 4][d_col],
                     q0, q1, q2, q3);
        }
        int dc0 = nt * 8 + 2 * t_idx;
        if (gia < L) {
            long long off = (((long long)b * L + gia) * H + h) * DH + dc0;
            o_out[off]     = f32_to_io(q0);
            o_out[off + 1] = f32_to_io(q1);
        }
        if (gib < L) {
            long long off = (((long long)b * L + gib) * H + h) * DH + dc0;
            o_out[off]     = f32_to_io(q2);
            o_out[off + 1] = f32_to_io(q3);
        }
    }
}

// Backward pass 1: parallel intra-chunk gradients dQ, dK_local, dU_local, dS_local, dg_local.
extern "C" __global__ void gdn_tc_bwd_local_kernel(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ U,
    const float* __restrict__ S_ckpt,
    const float* __restrict__ g,
    const IO_T* __restrict__ dO,
    float* __restrict__ dQ_out,
    float* __restrict__ dK_loc_out,
    float* __restrict__ dU_loc_out,
    float* __restrict__ dS_loc_out,
    float* __restrict__ dg_loc_out,
    int L, int H, int N
) {
    int n = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh - b * H;
    int t0 = n * 32;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g_idx = lane >> 2;
    int t_idx = lane & 3;

    __shared__ unsigned s_Q[32][DH + 1];
    __shared__ unsigned s_dO[32][DH + 1];
    __shared__ union {
        unsigned S[DH][DH + 1];
        struct {
            unsigned M[32][DH + 1];
            float L[32][33];
            float dQK[32][33];
        } b;
    } u;
    __shared__ float s_g[32];
    __shared__ float s_dg[32];

    long long cn_base = ((long long)bh * N + n) * 32;
    long long cn_vec = cn_base * DH;
    long long s_base = ((long long)bh * N + n) * DH * DH;

    if (tid < 32) {
        s_g[tid] = g[cn_base + tid];
        s_dg[tid] = 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        int gi = t0 + r;
        s_Q[r][d] = f32_to_tf32(qn[cn_vec + idx]);
        float dov = (gi < L) ? io_to_f32(dO[(((long long)b * L + gi) * H + h) * DH + d]) : 0.0f;
        s_dO[r][d] = f32_to_tf32(dov);
    }
    for (int idx = tid; idx < DH * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        u.S[r][d] = f32_to_tf32(S_ckpt[s_base + idx]);
    }
    __syncthreads();

    int r_half = (warp & 1) * 16;
    int c_half = warp >> 1;
    int ra = r_half + g_idx, rb = ra + 8;
    float ega = __expf(s_g[ra]), egb = __expf(s_g[rb]);

    float dg_a_acc = 0.0f, dg_b_acc = 0.0f;
    #pragma unroll
    for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
        int nt = idx_n * 2 + c_half;
        int d_col = nt * 8 + g_idx;
        float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < DH8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(qs0, qs1, qs2, qs3,
                     s_Q[ra][k0 + t_idx], s_Q[rb][k0 + t_idx],
                     s_Q[ra][k0 + t_idx + 4], s_Q[rb][k0 + t_idx + 4],
                     u.S[k0 + t_idx][d_col], u.S[k0 + t_idx + 4][d_col],
                     qs0, qs1, qs2, qs3);
            mma_tf32(dq0, dq1, dq2, dq3,
                     s_dO[ra][k0 + t_idx], s_dO[rb][k0 + t_idx],
                     s_dO[ra][k0 + t_idx + 4], s_dO[rb][k0 + t_idx + 4],
                     u.S[d_col][k0 + t_idx], u.S[d_col][k0 + t_idx + 4],
                     dq0, dq1, dq2, dq3);
        }
        int dc0 = nt * 8 + 2 * t_idx;
        dQ_out[cn_vec + ra * DH + dc0]     = dq0 * ega;
        dQ_out[cn_vec + ra * DH + dc0 + 1] = dq1 * ega;
        dQ_out[cn_vec + rb * DH + dc0]     = dq2 * egb;
        dQ_out[cn_vec + rb * DH + dc0 + 1] = dq3 * egb;

        int gia = t0 + ra, gib = t0 + rb;
        if (gia < L) {
            long long off = (((long long)b * L + gia) * H + h) * DH + dc0;
            dg_a_acc += ega * (io_to_f32(dO[off]) * qs0 + io_to_f32(dO[off + 1]) * qs1);
        }
        if (gib < L) {
            long long off = (((long long)b * L + gib) * H + h) * DH + dc0;
            dg_b_acc += egb * (io_to_f32(dO[off]) * qs2 + io_to_f32(dO[off + 1]) * qs3);
        }
    }
    dg_a_acc += __shfl_xor_sync(0xffffffffu, dg_a_acc, 1);
    dg_a_acc += __shfl_xor_sync(0xffffffffu, dg_a_acc, 2);
    dg_b_acc += __shfl_xor_sync(0xffffffffu, dg_b_acc, 1);
    dg_b_acc += __shfl_xor_sync(0xffffffffu, dg_b_acc, 2);
    if (t_idx == 0) {
        atomicAdd(s_dg + ra, dg_a_acc);
        atomicAdd(s_dg + rb, dg_b_acc);
    }

#if DH == 64
    const int ds_row0 = warp * 16;
    const int ds_col0 = 0;
    const int DS_NT = 8;
#else
    const int ds_row0 = (warp >> 1) * 16;
    const int ds_col0 = (warp & 1) * 16;
    const int DS_NT = 2;
#endif
    int sra = ds_row0 + g_idx, srb = sra + 8;
    #pragma unroll
    for (int nt = 0; nt < DS_NT; ++nt) {
        int d_col = ds_col0 + nt * 8 + g_idx;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < C8; ++kk) {
            int k0 = kk * 8;
            float e0 = __expf(s_g[k0 + t_idx]);
            float e1 = __expf(s_g[k0 + t_idx + 4]);
            unsigned a0 = f32_to_tf32(qn[cn_vec + (k0 + t_idx) * DH + sra] * e0);
            unsigned a1 = f32_to_tf32(qn[cn_vec + (k0 + t_idx) * DH + srb] * e0);
            unsigned a2 = f32_to_tf32(qn[cn_vec + (k0 + t_idx + 4) * DH + sra] * e1);
            unsigned a3 = f32_to_tf32(qn[cn_vec + (k0 + t_idx + 4) * DH + srb] * e1);
            mma_tf32(d0, d1, d2, d3, a0, a1, a2, a3,
                     s_dO[k0 + t_idx][d_col], s_dO[k0 + t_idx + 4][d_col],
                     d0, d1, d2, d3);
        }
        int sc = ds_col0 + nt * 8 + 2 * t_idx;
        dS_loc_out[s_base + sra * DH + sc]     = d0;
        dS_loc_out[s_base + sra * DH + sc + 1] = d1;
        dS_loc_out[s_base + srb * DH + sc]     = d2;
        dS_loc_out[s_base + srb * DH + sc + 1] = d3;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        u.b.M[r][d] = f32_to_tf32(kn[cn_vec + idx]);
    }
    __syncthreads();

    int w_row = (warp >> 1) * 16;
    int w_col = (warp & 1) * 16;
    int r_a = w_row + g_idx, r_b = r_a + 8;
    float ga = s_g[r_a], gb = s_g[r_b];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int c0 = w_col + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < DH8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     s_Q[r_a][k0 + t_idx], s_Q[r_b][k0 + t_idx],
                     s_Q[r_a][k0 + t_idx + 4], s_Q[r_b][k0 + t_idx + 4],
                     u.b.M[c0 + g_idx][k0 + t_idx], u.b.M[c0 + g_idx][k0 + t_idx + 4],
                     d0, d1, d2, d3);
        }
        int col0 = c0 + 2 * t_idx, col1 = col0 + 1;
        u.b.L[r_a][col0] = (r_a >= col0) ? (d0 * __expf(ga - s_g[col0])) : 0.0f;
        u.b.L[r_a][col1] = (r_a >= col1) ? (d1 * __expf(ga - s_g[col1])) : 0.0f;
        u.b.L[r_b][col0] = (r_b >= col0) ? (d2 * __expf(gb - s_g[col0])) : 0.0f;
        u.b.L[r_b][col1] = (r_b >= col1) ? (d3 * __expf(gb - s_g[col1])) : 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        u.b.M[r][d] = f32_to_tf32(U[cn_vec + idx]);
    }
    __syncthreads();

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int c0 = w_col + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < DH8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     s_dO[r_a][k0 + t_idx], s_dO[r_b][k0 + t_idx],
                     s_dO[r_a][k0 + t_idx + 4], s_dO[r_b][k0 + t_idx + 4],
                     u.b.M[c0 + g_idx][k0 + t_idx], u.b.M[c0 + g_idx][k0 + t_idx + 4],
                     d0, d1, d2, d3);
        }
        int col0 = c0 + 2 * t_idx, col1 = col0 + 1;
        float dl0 = (r_a >= col0) ? d0 : 0.0f;
        float dl1 = (r_a >= col1) ? d1 : 0.0f;
        float dl2 = (r_b >= col0) ? d2 : 0.0f;
        float dl3 = (r_b >= col1) ? d3 : 0.0f;
        u.b.dQK[r_a][col0] = (r_a >= col0) ? (dl0 * __expf(ga - s_g[col0])) : 0.0f;
        u.b.dQK[r_a][col1] = (r_a >= col1) ? (dl1 * __expf(ga - s_g[col1])) : 0.0f;
        u.b.dQK[r_b][col0] = (r_b >= col0) ? (dl2 * __expf(gb - s_g[col0])) : 0.0f;
        u.b.dQK[r_b][col1] = (r_b >= col1) ? (dl3 * __expf(gb - s_g[col1])) : 0.0f;
        // Stash dL[r, c] * L[r, c] in the strict upper triangle u.b.L[c][r] for reduction without atomics.
        if (r_a > col0) u.b.L[col0][r_a] = dl0 * u.b.L[r_a][col0];
        if (r_a > col1) u.b.L[col1][r_a] = dl1 * u.b.L[r_a][col1];
        if (r_b > col0) u.b.L[col0][r_b] = dl2 * u.b.L[r_b][col0];
        if (r_b > col1) u.b.L[col1][r_b] = dl3 * u.b.L[r_b][col1];
    }
    __syncthreads();

    if (tid < 32) {
        float acc = 0.0f;
        for (int j = 0; j < tid; ++j) acc += u.b.L[j][tid];
        for (int i = tid + 1; i < 32; ++i) acc -= u.b.L[tid][i];
        s_dg[tid] += acc;
    }
    __syncthreads();
    for (int idx = tid; idx < 1024; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        if (c > r) u.b.L[r][c] = 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
        int nt = idx_n * 2 + c_half;
        int d_col = nt * 8 + g_idx;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < C8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     f32_to_tf32(u.b.L[k0 + t_idx][ra]), f32_to_tf32(u.b.L[k0 + t_idx][rb]),
                     f32_to_tf32(u.b.L[k0 + t_idx + 4][ra]), f32_to_tf32(u.b.L[k0 + t_idx + 4][rb]),
                     s_dO[k0 + t_idx][d_col], s_dO[k0 + t_idx + 4][d_col],
                     d0, d1, d2, d3);
        }
        int dc0 = nt * 8 + 2 * t_idx;
        dU_loc_out[cn_vec + ra * DH + dc0]     = d0;
        dU_loc_out[cn_vec + ra * DH + dc0 + 1] = d1;
        dU_loc_out[cn_vec + rb * DH + dc0]     = d2;
        dU_loc_out[cn_vec + rb * DH + dc0 + 1] = d3;
    }

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        u.b.M[r][d] = f32_to_tf32(kn[cn_vec + idx]);
    }
    __syncthreads();

    #pragma unroll
    for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
        int nt = idx_n * 2 + c_half;
        int d_col = nt * 8 + g_idx;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
        float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < C8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(dq0, dq1, dq2, dq3,
                     f32_to_tf32(u.b.dQK[ra][k0 + t_idx]), f32_to_tf32(u.b.dQK[rb][k0 + t_idx]),
                     f32_to_tf32(u.b.dQK[ra][k0 + t_idx + 4]), f32_to_tf32(u.b.dQK[rb][k0 + t_idx + 4]),
                     u.b.M[k0 + t_idx][d_col], u.b.M[k0 + t_idx + 4][d_col],
                     dq0, dq1, dq2, dq3);
            mma_tf32(dk0, dk1, dk2, dk3,
                     f32_to_tf32(u.b.dQK[k0 + t_idx][ra]), f32_to_tf32(u.b.dQK[k0 + t_idx][rb]),
                     f32_to_tf32(u.b.dQK[k0 + t_idx + 4][ra]), f32_to_tf32(u.b.dQK[k0 + t_idx + 4][rb]),
                     s_Q[k0 + t_idx][d_col], s_Q[k0 + t_idx + 4][d_col],
                     dk0, dk1, dk2, dk3);
        }
        int dc0 = nt * 8 + 2 * t_idx;
        dQ_out[cn_vec + ra * DH + dc0]     += dq0;
        dQ_out[cn_vec + ra * DH + dc0 + 1] += dq1;
        dQ_out[cn_vec + rb * DH + dc0]     += dq2;
        dQ_out[cn_vec + rb * DH + dc0 + 1] += dq3;
        dK_loc_out[cn_vec + ra * DH + dc0]     = dk0;
        dK_loc_out[cn_vec + ra * DH + dc0 + 1] = dk1;
        dK_loc_out[cn_vec + rb * DH + dc0]     = dk2;
        dK_loc_out[cn_vec + rb * DH + dc0 + 1] = dk3;
    }
    if (tid < 32) dg_loc_out[cn_base + tid] = s_dg[tid];
}

// Backward pass 2: reverse inter-chunk state recurrence over N chunks.
extern "C" __global__ void gdn_tc_state_bwd_kernel(
    const float* __restrict__ kn,
    const float* __restrict__ U,
    const float* __restrict__ W,
    const float* __restrict__ S_ckpt,
    const float* __restrict__ g,
    const float* __restrict__ dU_loc,
    const float* __restrict__ dS_loc,
    float* __restrict__ dU_out,
    float* __restrict__ dW_out,
    float* __restrict__ dK_dec_out,
    float* __restrict__ dg_last_out,
    int N
) {
    int bh = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g_idx = lane >> 2;
    int t_idx = lane & 3;

#if DH == 64
    const int s_row0 = warp * 16;
    const int s_col0 = 0;
    const int S_NT = 8;
#else
    const int s_row0 = (warp >> 1) * 16;
    const int s_col0 = (warp & 1) * 16;
    const int S_NT = 2;
#endif
    float dS_frag[S_NT][4];
    #pragma unroll
    for (int nt = 0; nt < S_NT; ++nt) {
        dS_frag[nt][0] = dS_frag[nt][1] = dS_frag[nt][2] = dS_frag[nt][3] = 0.0f;
    }

    __shared__ unsigned s_mat64[DH][DH + 1];
    __shared__ unsigned s_M1[32][DH + 1];
    __shared__ unsigned s_dU[32][DH + 1];
    __shared__ float s_g[32];
    __shared__ float s_red[4];

    int u_row = (warp & 1) * 16;
    int u_half = warp >> 1;
    int ra = u_row + g_idx, rb = ra + 8;
    int sr_a = s_row0 + g_idx, sr_b = sr_a + 8;

    for (int n = N - 1; n >= 0; --n) {
        long long cn_base = ((long long)bh * N + n) * 32;
        long long cn_vec = cn_base * DH;
        long long s_base = ((long long)bh * N + n) * DH * DH;

        if (tid < 32) s_g[tid] = g[cn_base + tid];
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            int sc = s_col0 + nt * 8 + 2 * t_idx;
            s_mat64[sr_a][sc]     = f32_to_tf32(dS_frag[nt][0]);
            s_mat64[sr_a][sc + 1] = f32_to_tf32(dS_frag[nt][1]);
            s_mat64[sr_b][sc]     = f32_to_tf32(dS_frag[nt][2]);
            s_mat64[sr_b][sc + 1] = f32_to_tf32(dS_frag[nt][3]);
        }
        __syncthreads();

        float g_last = s_g[31];
        float dec_last = __expf(g_last);
        for (int idx = tid; idx < 32 * DH; idx += 128) {
            int r = idx / DH, d = idx % DH;
            s_M1[r][d] = f32_to_tf32(kn[cn_vec + idx] * __expf(g_last - s_g[r]));
        }
        __syncthreads();

        #pragma unroll
        for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
            int nt = idx_n * 2 + u_half;
            int d_col = nt * 8 + g_idx;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < DH8; ++kk) {
                int k0 = kk * 8;
                mma_tf32(d0, d1, d2, d3,
                         s_M1[ra][k0 + t_idx], s_M1[rb][k0 + t_idx],
                         s_M1[ra][k0 + t_idx + 4], s_M1[rb][k0 + t_idx + 4],
                         s_mat64[k0 + t_idx][d_col], s_mat64[k0 + t_idx + 4][d_col],
                         d0, d1, d2, d3);
            }
            int dc0 = nt * 8 + 2 * t_idx;
            float u0 = dU_loc[cn_vec + ra * DH + dc0]     + d0;
            float u1 = dU_loc[cn_vec + ra * DH + dc0 + 1] + d1;
            float u2 = dU_loc[cn_vec + rb * DH + dc0]     + d2;
            float u3 = dU_loc[cn_vec + rb * DH + dc0 + 1] + d3;
            dU_out[cn_vec + ra * DH + dc0]     = u0;
            dU_out[cn_vec + ra * DH + dc0 + 1] = u1;
            dU_out[cn_vec + rb * DH + dc0]     = u2;
            dU_out[cn_vec + rb * DH + dc0 + 1] = u3;
            s_dU[ra][dc0]     = f32_to_tf32(u0);
            s_dU[ra][dc0 + 1] = f32_to_tf32(u1);
            s_dU[rb][dc0]     = f32_to_tf32(u2);
            s_dU[rb][dc0 + 1] = f32_to_tf32(u3);
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * DH; idx += 128) {
            int r = idx / DH, d = idx % DH;
            s_M1[r][d] = f32_to_tf32(U[cn_vec + idx]);
        }
        __syncthreads();

        #pragma unroll
        for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
            int nt = idx_n * 2 + u_half;
            int d_col = nt * 8 + g_idx;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < DH8; ++kk) {
                int k0 = kk * 8;
                mma_tf32(d0, d1, d2, d3,
                         s_M1[ra][k0 + t_idx], s_M1[rb][k0 + t_idx],
                         s_M1[ra][k0 + t_idx + 4], s_M1[rb][k0 + t_idx + 4],
                         s_mat64[d_col][k0 + t_idx], s_mat64[d_col][k0 + t_idx + 4],
                         d0, d1, d2, d3);
            }
            int dc0 = nt * 8 + 2 * t_idx;
            dK_dec_out[cn_vec + ra * DH + dc0]     = d0;
            dK_dec_out[cn_vec + ra * DH + dc0 + 1] = d1;
            dK_dec_out[cn_vec + rb * DH + dc0]     = d2;
            dK_dec_out[cn_vec + rb * DH + dc0 + 1] = d3;
        }
        __syncthreads();

        float s_dot = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            int sc = s_col0 + nt * 8 + 2 * t_idx;
            float s0 = S_ckpt[s_base + sr_a * DH + sc];
            float s1 = S_ckpt[s_base + sr_a * DH + sc + 1];
            float s2 = S_ckpt[s_base + sr_b * DH + sc];
            float s3 = S_ckpt[s_base + sr_b * DH + sc + 1];
            s_dot += s0 * dS_frag[nt][0] + s1 * dS_frag[nt][1] + s2 * dS_frag[nt][2] + s3 * dS_frag[nt][3];
            s_mat64[sr_a][sc]     = f32_to_tf32(s0);
            s_mat64[sr_a][sc + 1] = f32_to_tf32(s1);
            s_mat64[sr_b][sc]     = f32_to_tf32(s2);
            s_mat64[sr_b][sc + 1] = f32_to_tf32(s3);
        }
        s_dot = warp_sum(s_dot);
        if (lane == 0) s_red[warp] = s_dot;

        for (int idx = tid; idx < 32 * DH; idx += 128) {
            int r = idx / DH, d = idx % DH;
            s_M1[r][d] = f32_to_tf32(W[cn_vec + idx]);
        }
        __syncthreads();
        if (tid == 0) {
            dg_last_out[(long long)bh * N + n] = dec_last * (s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        }

        #pragma unroll
        for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
            int nt = idx_n * 2 + u_half;
            int d_col = nt * 8 + g_idx;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < DH8; ++kk) {
                int k0 = kk * 8;
                mma_tf32(d0, d1, d2, d3,
                         s_dU[ra][k0 + t_idx], s_dU[rb][k0 + t_idx],
                         s_dU[ra][k0 + t_idx + 4], s_dU[rb][k0 + t_idx + 4],
                         s_mat64[d_col][k0 + t_idx], s_mat64[d_col][k0 + t_idx + 4],
                         d0, d1, d2, d3);
            }
            int dc0 = nt * 8 + 2 * t_idx;
            dW_out[cn_vec + ra * DH + dc0]     = -d0;
            dW_out[cn_vec + ra * DH + dc0 + 1] = -d1;
            dW_out[cn_vec + rb * DH + dc0]     = -d2;
            dW_out[cn_vec + rb * DH + dc0 + 1] = -d3;
        }

        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            int sc = s_col0 + nt * 8 + 2 * t_idx;
            int d_col = s_col0 + nt * 8 + g_idx;
            float wu0 = 0.0f, wu1 = 0.0f, wu2 = 0.0f, wu3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < C8; ++kk) {
                int k0 = kk * 8;
                mma_tf32(wu0, wu1, wu2, wu3,
                         s_M1[k0 + t_idx][sr_a], s_M1[k0 + t_idx][sr_b],
                         s_M1[k0 + t_idx + 4][sr_a], s_M1[k0 + t_idx + 4][sr_b],
                         s_dU[k0 + t_idx][d_col], s_dU[k0 + t_idx + 4][d_col],
                         wu0, wu1, wu2, wu3);
            }
            dS_frag[nt][0] = dS_loc[s_base + sr_a * DH + sc]     + dec_last * dS_frag[nt][0] - wu0;
            dS_frag[nt][1] = dS_loc[s_base + sr_a * DH + sc + 1] + dec_last * dS_frag[nt][1] - wu1;
            dS_frag[nt][2] = dS_loc[s_base + sr_b * DH + sc]     + dec_last * dS_frag[nt][2] - wu2;
            dS_frag[nt][3] = dS_loc[s_base + sr_b * DH + sc + 1] + dec_last * dS_frag[nt][3] - wu3;
        }
        __syncthreads();
    }
}

// Backward pass 3: parallel WY backward and L2 normalization Jacobian -> dqkv, dab, dA_log, ddt_bias.
extern "C" __global__ void gdn_tc_bwd_wy_kernel(
    const IO_T* __restrict__ qkv,
    const IO_T* __restrict__ ab_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ Ut,
    const float* __restrict__ W,
    const float* __restrict__ Ainv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ rq,
    const float* __restrict__ rk,
    const float* __restrict__ dQ,
    const float* __restrict__ dK_loc,
    const float* __restrict__ dK_dec,
    const float* __restrict__ dU0,
    const float* __restrict__ dW,
    const float* __restrict__ dg_loc,
    const float* __restrict__ dg_last,
    IO_T* __restrict__ dqkv,
    IO_T* __restrict__ dab_raw,
    float* __restrict__ dA_log_out,
    float* __restrict__ ddt_bias_out,
    int L, int H, int N
) {
    int n = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;
    int t0 = n * 32;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g_idx = lane >> 2;
    int t_idx = lane & 3;

    __shared__ unsigned s_Ainv[32][33];
    __shared__ float s_dA[32][33];
    __shared__ float s_M1[32][DH + 1];
    __shared__ float s_M2[32][DH + 1];
    __shared__ unsigned s_M3[32][DH + 1];
    __shared__ float s_g[32];
    __shared__ float s_beta[32];
    __shared__ float s_dg[32];
    __shared__ float s_dbeta[32];

    long long cn_base = ((long long)bh * N + n) * 32;
    long long cn_vec = cn_base * DH;
    long long ainv_base = ((long long)bh * N + n) * 1024;

    if (tid < 32) {
        s_g[tid] = g[cn_base + tid];
        s_beta[tid] = beta[cn_base + tid];
        s_dg[tid] = dg_loc[cn_base + tid];
        s_dbeta[tid] = 0.0f;
    }
    for (int idx = tid; idx < 1024; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        s_Ainv[r][c] = f32_to_tf32(Ainv[ainv_base + idx]);
    }
    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        s_M3[r][d] = f32_to_tf32(dU0[cn_vec + idx]);
    }
    __syncthreads();

    int r_half = (warp & 1) * 16;
    int c_half = warp >> 1;
    int ra = r_half + g_idx, rb = ra + 8;

    #pragma unroll
    for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
        int nt = idx_n * 2 + c_half;
        int d_col = nt * 8 + g_idx;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < C8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     s_Ainv[k0 + t_idx][ra], s_Ainv[k0 + t_idx][rb],
                     s_Ainv[k0 + t_idx + 4][ra], s_Ainv[k0 + t_idx + 4][rb],
                     s_M3[k0 + t_idx][d_col], s_M3[k0 + t_idx + 4][d_col],
                     d0, d1, d2, d3);
        }
        int dc0 = nt * 8 + 2 * t_idx;
        s_M1[ra][dc0] = d0; s_M1[ra][dc0 + 1] = d1;
        s_M1[rb][dc0] = d2; s_M1[rb][dc0 + 1] = d3;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        s_M3[r][d] = f32_to_tf32(dW[cn_vec + idx]);
    }
    __syncthreads();

    #pragma unroll
    for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
        int nt = idx_n * 2 + c_half;
        int d_col = nt * 8 + g_idx;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < C8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     s_Ainv[k0 + t_idx][ra], s_Ainv[k0 + t_idx][rb],
                     s_Ainv[k0 + t_idx + 4][ra], s_Ainv[k0 + t_idx + 4][rb],
                     s_M3[k0 + t_idx][d_col], s_M3[k0 + t_idx + 4][d_col],
                     d0, d1, d2, d3);
        }
        int dc0 = nt * 8 + 2 * t_idx;
        s_M2[ra][dc0] = d0; s_M2[ra][dc0 + 1] = d1;
        s_M2[rb][dc0] = d2; s_M2[rb][dc0 + 1] = d3;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        s_M3[r][d] = f32_to_tf32(Ut[cn_vec + idx]);
    }
    __syncthreads();

    int w_row = (warp >> 1) * 16;
    int w_col = (warp & 1) * 16;
    int r_a = w_row + g_idx, r_b = r_a + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int c0 = w_col + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < DH8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     f32_to_tf32(s_M1[r_a][k0 + t_idx]), f32_to_tf32(s_M1[r_b][k0 + t_idx]),
                     f32_to_tf32(s_M1[r_a][k0 + t_idx + 4]), f32_to_tf32(s_M1[r_b][k0 + t_idx + 4]),
                     s_M3[c0 + g_idx][k0 + t_idx], s_M3[c0 + g_idx][k0 + t_idx + 4],
                     d0, d1, d2, d3);
        }
        int col0 = c0 + 2 * t_idx, col1 = col0 + 1;
        s_dA[r_a][col0] = (r_a > col0) ? -d0 : 0.0f;
        s_dA[r_a][col1] = (r_a > col1) ? -d1 : 0.0f;
        s_dA[r_b][col0] = (r_b > col0) ? -d2 : 0.0f;
        s_dA[r_b][col1] = (r_b > col1) ? -d3 : 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * DH; idx += 128) {
        int r = idx / DH, d = idx % DH;
        s_M3[r][d] = f32_to_tf32(W[cn_vec + idx]);
    }
    __syncthreads();

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int c0 = w_col + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < DH8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     f32_to_tf32(s_M2[r_a][k0 + t_idx]), f32_to_tf32(s_M2[r_b][k0 + t_idx]),
                     f32_to_tf32(s_M2[r_a][k0 + t_idx + 4]), f32_to_tf32(s_M2[r_b][k0 + t_idx + 4]),
                     s_M3[c0 + g_idx][k0 + t_idx], s_M3[c0 + g_idx][k0 + t_idx + 4],
                     d0, d1, d2, d3);
        }
        int col0 = c0 + 2 * t_idx, col1 = col0 + 1;
        if (r_a > col0) s_dA[r_a][col0] -= d0;
        if (r_a > col1) s_dA[r_a][col1] -= d1;
        if (r_b > col0) s_dA[r_b][col0] -= d2;
        if (r_b > col1) s_dA[r_b][col1] -= d3;
    }
    __syncthreads();

    float g_last = s_g[31];
    float dg_last_extra = 0.0f;
    for (int r_off = 0; r_off < 8; ++r_off) {
        int i = warp * 8 + r_off;
        int gi = t0 + i;
        float bi = s_beta[i];
        float egi = __expf(s_g[i]);
        float edec = __expf(g_last - s_g[i]);

        float gu0 = s_M1[i][lane], gw0 = s_M2[i][lane], k0 = kn[cn_vec + i * DH + lane];
        float dkd0 = dK_dec[cn_vec + i * DH + lane];
        float v0 = 0.0f;
        if (gi < L) {
            long long vb = ((long long)b * L + gi) * 3 * D + 2 * D + h * DH;
            v0 = io_to_f32(qkv[vb + lane]);
            dqkv[vb + lane] = f32_to_io(bi * gu0);
        }
        float db_part = gu0 * v0 + egi * (gw0 * k0);
        float dg_w_part = bi * egi * (gw0 * k0);
        float dkd_k = edec * (dkd0 * k0);
#if DH == 64
        float gu1 = s_M1[i][lane + 32], gw1 = s_M2[i][lane + 32], k1 = kn[cn_vec + i * DH + lane + 32];
        float dkd1 = dK_dec[cn_vec + i * DH + lane + 32];
        float v1 = 0.0f;
        if (gi < L) {
            long long vb = ((long long)b * L + gi) * 3 * D + 2 * D + h * DH;
            v1 = io_to_f32(qkv[vb + lane + 32]);
            dqkv[vb + lane + 32] = f32_to_io(bi * gu1);
        }
        db_part += gu1 * v1 + egi * (gw1 * k1);
        dg_w_part += bi * egi * (gw1 * k1);
        dkd_k += edec * (dkd1 * k1);
#endif
        db_part = warp_sum(db_part);
        dg_w_part = warp_sum(dg_w_part);
        dkd_k = warp_sum(dkd_k);
        if (lane == 0) {
            s_dbeta[i] += db_part;
            s_dg[i] += dg_w_part - dkd_k;
            dg_last_extra += dkd_k;
        }
        s_M3[i][lane] = f32_to_tf32(k0);
        s_M1[i][lane] = dK_loc[cn_vec + i * DH + lane] + (bi * egi) * gw0 + edec * dkd0;
#if DH == 64
        s_M3[i][lane + 32] = f32_to_tf32(k1);
        s_M1[i][lane + 32] = dK_loc[cn_vec + i * DH + lane + 32] + (bi * egi) * gw1 + edec * dkd1;
#endif
    }
    __syncthreads();
    if (lane == 0) atomicAdd(s_dg + 31, dg_last_extra);
    if (tid == 0) atomicAdd(s_dg + 31, dg_last[(long long)bh * N + n]);
    __syncthreads();

    float ba = s_beta[r_a], bb = s_beta[r_b];
    float ga = s_g[r_a], gb = s_g[r_b];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int c0 = w_col + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < DH8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     s_M3[r_a][k0 + t_idx], s_M3[r_b][k0 + t_idx],
                     s_M3[r_a][k0 + t_idx + 4], s_M3[r_b][k0 + t_idx + 4],
                     s_M3[c0 + g_idx][k0 + t_idx], s_M3[c0 + g_idx][k0 + t_idx + 4],
                     d0, d1, d2, d3);
        }
        int col0 = c0 + 2 * t_idx, col1 = col0 + 1;
        auto handle_pair = [&](int r, int c, float kk_val, float br, float gr) {
            if (r > c) {
                float dec = __expf(gr - s_g[c]);
                float da_v = s_dA[r][c];
                float base_term = da_v * kk_val * dec;
                s_dA[c][r] = base_term;
                s_dA[r][c] = da_v * br * dec;
            }
        };
        handle_pair(r_a, col0, d0, ba, ga);
        handle_pair(r_a, col1, d1, ba, ga);
        handle_pair(r_b, col0, d2, bb, gb);
        handle_pair(r_b, col1, d3, bb, gb);
    }
    __syncthreads();

    if (tid < 32) {
        float db_acc = 0.0f;
        float dg_acc = 0.0f;
        float bt = s_beta[tid];
        for (int c = 0; c < tid; ++c) {
            float b_term = s_dA[c][tid];
            db_acc += b_term;
            dg_acc += b_term * bt;
        }
        for (int r = tid + 1; r < 32; ++r) {
            dg_acc -= s_dA[tid][r] * s_beta[r];
        }
        s_dbeta[tid] += db_acc;
        s_dg[tid] += dg_acc;
    }
    __syncthreads();

    for (int idx = tid; idx < 1024; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        float mv = (r > c) ? s_dA[r][c] : ((c > r) ? s_dA[c][r] : 0.0f);
        s_Ainv[r][c] = f32_to_tf32(mv);
    }
    __syncthreads();

    #pragma unroll
    for (int idx_n = 0; idx_n < DH8 / 2; ++idx_n) {
        int nt = idx_n * 2 + c_half;
        int d_col = nt * 8 + g_idx;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < C8; ++kk) {
            int k0 = kk * 8;
            mma_tf32(d0, d1, d2, d3,
                     s_Ainv[ra][k0 + t_idx], s_Ainv[rb][k0 + t_idx],
                     s_Ainv[ra][k0 + t_idx + 4], s_Ainv[rb][k0 + t_idx + 4],
                     s_M3[k0 + t_idx][d_col], s_M3[k0 + t_idx + 4][d_col],
                     d0, d1, d2, d3);
        }
        int dc0 = nt * 8 + 2 * t_idx;
        s_M1[ra][dc0] += d0; s_M1[ra][dc0 + 1] += d1;
        s_M1[rb][dc0] += d2; s_M1[rb][dc0 + 1] += d3;
    }
    __syncthreads();

    for (int r_off = 0; r_off < 8; ++r_off) {
        int i = warp * 8 + r_off;
        int gi = t0 + i;
        if (gi < L) {
            float rqv = rq[cn_base + i];
            float rkv = rk[cn_base + i];
            float qn0 = qn[cn_vec + i * DH + lane], dq0 = dQ[cn_vec + i * DH + lane];
            float kn0 = kn[cn_vec + i * DH + lane], dk0 = s_M1[i][lane];
            float qdot = qn0 * dq0, kdot = kn0 * dk0;
#if DH == 64
            float qn1 = qn[cn_vec + i * DH + lane + 32], dq1 = dQ[cn_vec + i * DH + lane + 32];
            float kn1 = kn[cn_vec + i * DH + lane + 32], dk1 = s_M1[i][lane + 32];
            qdot += qn1 * dq1;
            kdot += kn1 * dk1;
#endif
            qdot = warp_sum(qdot);
            kdot = warp_sum(kdot);
            float sq_s = rqv + 1e-6f, sk_s = rkv + 1e-6f;
            float q_fac = (rqv > 1e-12f) ? (qdot * sq_s / rqv) : 0.0f;
            float k_fac = (rkv > 1e-12f) ? (kdot * sk_s / rkv) : 0.0f;
            long long qb = ((long long)b * L + gi) * 3 * D + h * DH;
            dqkv[qb + lane]     = f32_to_io((dq0 - qn0 * q_fac) / sq_s);
            dqkv[qb + D + lane] = f32_to_io((dk0 - kn0 * k_fac) / sk_s);
#if DH == 64
            dqkv[qb + lane + 32]     = f32_to_io((dq1 - qn1 * q_fac) / sq_s);
            dqkv[qb + D + lane + 32] = f32_to_io((dk1 - kn1 * k_fac) / sk_s);
#endif
        }
    }

    if (warp == 0) {
        float dg_v = s_dg[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float dn = __shfl_down_sync(0xffffffffu, dg_v, off);
            if (lane + off < 32) dg_v += dn;
        }
        int gi = t0 + lane;
        float dA_part = 0.0f, ddt_part = 0.0f;
        if (gi < L) {
            long long ab_off = ((long long)b * L + gi) * 2 * H;
            float bl = io_to_f32(ab_raw[ab_off + h]);
            float al = io_to_f32(ab_raw[ab_off + H + h]);
            float sig_bl = sig_f(bl);
            float A_val = __expf(A_log[h]);
            float x_sp = al + dt_bias[h];
            float sp = softplus_f(x_sp);

            float d_bl = s_dbeta[lane] * 2.0f * sig_bl * (1.0f - sig_bl);
            float d_al = dg_v * (-A_val) * sig_f(x_sp);
            dab_raw[ab_off + h] = f32_to_io(d_bl);
            dab_raw[ab_off + H + h] = f32_to_io(d_al);
            dA_part = dg_v * (-A_val * sp);
            ddt_part = d_al;
        }
        dA_part = warp_sum(dA_part);
        ddt_part = warp_sum(ddt_part);
        if (lane == 0) {
            atomicAdd(dA_log_out + h, dA_part);
            atomicAdd(ddt_bias_out + h, ddt_part);
        }
    }
}
"""
    )


class _GatedDeltaChunkTCFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, ab_raw, a_log, dt_bias, heads: int):
        with torch.autocast(qkv.device.type, enabled=False):
            is_bf16 = qkv.dtype == torch.bfloat16
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            qkv_c = qkv.to(io_dt).contiguous()
            ab_c = ab_raw.to(io_dt).contiguous()
            a_f = a_log.float().contiguous()
            dt_f = dt_bias.float().contiguous()

            b, seq_len, c3 = qkv_c.shape
            d = c3 // 3
            dh = d // heads
            bh = b * heads
            n_chunks = (seq_len + 31) // 32
            dev = qkv_c.device

            qn = torch.empty((bh, n_chunks, 32, dh), device=dev, dtype=torch.float32)
            kn = torch.empty((bh, n_chunks, 32, dh), device=dev, dtype=torch.float32)
            ut = torch.empty((bh, n_chunks, 32, dh), device=dev, dtype=torch.float32)
            w = torch.empty((bh, n_chunks, 32, dh), device=dev, dtype=torch.float32)
            ainv = torch.empty((bh, n_chunks, 32, 32), device=dev, dtype=torch.float32)
            g = torch.empty((bh, n_chunks, 32), device=dev, dtype=torch.float32)
            beta = torch.empty((bh, n_chunks, 32), device=dev, dtype=torch.float32)
            rq = torch.empty((bh, n_chunks, 32), device=dev, dtype=torch.float32)
            rk = torch.empty((bh, n_chunks, 32), device=dev, dtype=torch.float32)
            u = torch.empty((bh, n_chunks, 32, dh), device=dev, dtype=torch.float32)
            s_ckpt = torch.empty((bh, n_chunks, dh, dh), device=dev, dtype=torch.float32)
            o_out = torch.empty((b, seq_len, heads, dh), device=dev, dtype=io_dt)

            mod = nr.compile_cuda(_chunk_tc_src(dh, is_bf16), f"gdn_tc_d{dh}_{'bf16' if is_bf16 else 'f32'}.cu")
            mod.launch(
                "gdn_tc_prep_wy_kernel", (n_chunks, bh), 128,
                [qkv_c, ab_c, a_f, dt_f, qn, kn, ut, w, ainv, g, beta, rq, rk, seq_len, heads, n_chunks],
            )
            mod.launch("gdn_tc_state_fwd_kernel", bh, 128, [kn, ut, w, g, u, s_ckpt, n_chunks])
            mod.launch("gdn_tc_out_fwd_kernel", (n_chunks, bh), 128, [qn, kn, u, s_ckpt, g, o_out, seq_len, heads, n_chunks])

            ctx.save_for_backward(qkv_c, ab_c, a_f, dt_f, qn, kn, ut, w, ainv, g, beta, rq, rk, u, s_ckpt)
            ctx.meta = (heads, dh, n_chunks, is_bf16, qkv.dtype, ab_raw.dtype, a_log.dtype, dt_bias.dtype)
            return o_out

    @staticmethod
    def backward(ctx, do):
        with torch.autocast(do.device.type, enabled=False):
            qkv_c, ab_c, a_f, dt_f, qn, kn, ut, w, ainv, g, beta, rq, rk, u, s_ckpt = ctx.saved_tensors
            heads, dh, n_chunks, is_bf16, qkv_dt, ab_dt, a_dt, dt_dt = ctx.meta
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            do_c = do.to(io_dt).contiguous()

            b, seq_len, _ = qkv_c.shape
            bh = b * heads
            dev = qkv_c.device

            dq = torch.empty_like(qn)
            dk_loc = torch.empty_like(kn)
            du_loc = torch.empty_like(u)
            ds_loc = torch.empty_like(s_ckpt)
            dg_loc = torch.empty_like(g)
            du0 = torch.empty_like(u)
            dw = torch.empty_like(w)
            dk_dec = torch.empty_like(kn)
            dg_last = torch.empty((bh, n_chunks), device=dev, dtype=torch.float32)

            dqkv = torch.empty_like(qkv_c)
            dab = torch.empty_like(ab_c)
            da = torch.zeros_like(a_f)
            ddt = torch.zeros_like(dt_f)

            mod = nr.compile_cuda(_chunk_tc_src(dh, is_bf16), f"gdn_tc_d{dh}_{'bf16' if is_bf16 else 'f32'}.cu")
            mod.launch(
                "gdn_tc_bwd_local_kernel", (n_chunks, bh), 128,
                [qn, kn, u, s_ckpt, g, do_c, dq, dk_loc, du_loc, ds_loc, dg_loc, seq_len, heads, n_chunks],
            )
            mod.launch(
                "gdn_tc_state_bwd_kernel", bh, 128,
                [kn, u, w, s_ckpt, g, du_loc, ds_loc, du0, dw, dk_dec, dg_last, n_chunks],
            )
            mod.launch(
                "gdn_tc_bwd_wy_kernel", (n_chunks, bh), 128,
                [
                    qkv_c, ab_c, a_f, dt_f, qn, kn, ut, w, ainv, g, beta, rq, rk,
                    dq, dk_loc, dk_dec, du0, dw, dg_loc, dg_last,
                    dqkv, dab, da, ddt, seq_len, heads, n_chunks,
                ],
            )
            return dqkv.to(qkv_dt), dab.to(ab_dt), da.to(a_dt), ddt.to(dt_dt), None


def gated_delta_chunk_tc(qkv, ab_raw, a_log, dt_bias, heads: int):
    return _GatedDeltaChunkTCFn.apply(qkv, ab_raw, a_log, dt_bias, heads)


def _fp32_delta_src(dh: int) -> str:
    assert dh in (16, 32, 64), f"Unsupported dh={dh}"
    return f"#define DH {dh}\n#define T_TILE 8\n" + r"""
extern "C" __global__ void gdn_f32_fwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ log_alpha,
    float* __restrict__ o_out,
    float* __restrict__ u_out,
    float* __restrict__ p_out,
    int L
) {
    int bh = blockIdx.x;
    int col = threadIdx.x;
    float S_col[DH];
    #pragma unroll
    for (int r = 0; r < DH; ++r) S_col[r] = 0.0f;

    __shared__ float sq[T_TILE][DH];
    __shared__ float sk[T_TILE][DH];
    __shared__ float sv[T_TILE][DH];
    __shared__ float sbeta[T_TILE];
    __shared__ float salpha[T_TILE];

    int base_vec = bh * L * DH;
    int base_sc = bh * L;
    for (int t0 = 0; t0 < L; t0 += T_TILE) {
        int n = (t0 + T_TILE <= L) ? T_TILE : (L - t0);
        for (int s = 0; s < n; ++s) {
            int off = base_vec + (t0 + s) * DH + col;
            sq[s][col] = q[off];
            sk[s][col] = k[off];
            sv[s][col] = v[off];
        }
        if (col < n) {
            sbeta[col] = beta[base_sc + t0 + col];
            salpha[col] = __expf(log_alpha[base_sc + t0 + col]);
        }
        __syncthreads();

        for (int s = 0; s < n; ++s) {
            float a = salpha[s], b = sbeta[s], kS = 0.0f;
            #pragma unroll
            for (int r = 0; r < DH; ++r) kS = fmaf(sk[s][r], S_col[r], kS);
            float u_c = b * (sv[s][col] - a * kS);
            float o_c = 0.0f;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                float s_new = fmaf(a, S_col[r], sk[s][r] * u_c);
                S_col[r] = s_new;
                o_c = fmaf(sq[s][r], s_new, o_c);
            }
            int off = base_vec + (t0 + s) * DH + col;
            o_out[off] = o_c;
            u_out[off] = u_c;
            p_out[off] = kS;
        }
        __syncthreads();
    }
}

extern "C" __global__ void gdn_f32_bwd_pass1_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ log_alpha,
    const float* __restrict__ o,
    const float* __restrict__ u,
    const float* __restrict__ p,
    const float* __restrict__ dO,
    float* __restrict__ dv_out,
    float* __restrict__ dbeta_out,
    float* __restrict__ dk1_out,
    float* __restrict__ dp_out,
    float* __restrict__ dlog_alpha_out,
    int L
) {
    int bh = blockIdx.x;
    int col = threadIdx.x;
    float dS_col[DH];
    #pragma unroll
    for (int r = 0; r < DH; ++r) dS_col[r] = 0.0f;

    __shared__ float sq[T_TILE][DH], sk[T_TILE][DH], su[T_TILE][DH], sdo[T_TILE][DH];
    __shared__ float sv[T_TILE][DH], sp[T_TILE][DH], so[T_TILE][DH];
    __shared__ float sbeta[T_TILE], salpha[T_TILE], s_red[DH];
    __shared__ double s_red_d[DH];
    __shared__ float s_dk_mat[DH][DH + 1];

    int base_vec = bh * L * DH, base_sc = bh * L;
    double Z = 0.0;
    int num_tiles = (L + T_TILE - 1) / T_TILE;
    for (int tile = num_tiles - 1; tile >= 0; --tile) {
        int t0 = tile * T_TILE;
        int n = (t0 + T_TILE <= L) ? T_TILE : (L - t0);
        for (int s = 0; s < n; ++s) {
            int off = base_vec + (t0 + s) * DH + col;
            sq[s][col] = q[off]; sk[s][col] = k[off]; su[s][col] = u[off];
            sdo[s][col] = dO[off]; sv[s][col] = v[off]; sp[s][col] = p[off]; so[s][col] = o[off];
        }
        if (col < n) {
            sbeta[col] = beta[base_sc + t0 + col];
            salpha[col] = __expf(log_alpha[base_sc + t0 + col]);
        }
        __syncthreads();

        for (int s = n - 1; s >= 0; --s) {
            float a = salpha[s], b = sbeta[s], do_c = sdo[s][col], u_c = su[s][col], du_c = 0.0f;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                float dSt = fmaf(sq[s][r], do_c, dS_col[r]);
                dS_col[r] = dSt;
                du_c = fmaf(sk[s][r], dSt, du_c);
            }
            float dv_c = b * du_c, dp_c = -b * a * du_c;
            #pragma unroll
            for (int r = 0; r < DH; ++r) {
                s_dk_mat[r][col] = dS_col[r] * u_c;
                dS_col[r] = fmaf(a, dS_col[r], sk[s][r] * dp_c);
            }
            float p_c = sp[s][col];
            s_red[col] = (sv[s][col] - a * p_c) * du_c;
            s_red_d[col] = (double)so[s][col] * (double)do_c - (double)u_c * (double)du_c + (double)p_c * (double)dp_c;
            __syncthreads();

            float dk1_c = 0.0f;
            #pragma unroll
            for (int j = 0; j < DH; ++j) dk1_c += s_dk_mat[col][j];
            int off = base_vec + (t0 + s) * DH + col;
            dv_out[off] = dv_c; dp_out[off] = dp_c; dk1_out[off] = dk1_c;
            if (col == 0) {
                float db_sum = 0.0f; double dz = 0.0;
                #pragma unroll
                for (int j = 0; j < DH; ++j) { db_sum += s_red[j]; dz += s_red_d[j]; }
                Z += dz;
                dbeta_out[base_sc + t0 + s] = db_sum;
                dlog_alpha_out[base_sc + t0 + s] = (float)Z;
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void gdn_f32_bwd_pass2_kernel(
    const float* __restrict__ k,
    const float* __restrict__ u,
    const float* __restrict__ log_alpha,
    const float* __restrict__ dO,
    const float* __restrict__ dp,
    const float* __restrict__ dk1,
    float* __restrict__ dq_out,
    float* __restrict__ dk_out,
    int L
) {
    int bh = blockIdx.x;
    int row = threadIdx.x;
    float S_row[DH];
    #pragma unroll
    for (int c = 0; c < DH; ++c) S_row[c] = 0.0f;

    __shared__ float sk[T_TILE][DH], su[T_TILE][DH], sdo[T_TILE][DH], sdp[T_TILE][DH], salpha[T_TILE];
    int base_vec = bh * L * DH, base_sc = bh * L;
    for (int t0 = 0; t0 < L; t0 += T_TILE) {
        int n = (t0 + T_TILE <= L) ? T_TILE : (L - t0);
        for (int s = 0; s < n; ++s) {
            int off = base_vec + (t0 + s) * DH + row;
            sk[s][row] = k[off]; su[s][row] = u[off]; sdo[s][row] = dO[off]; sdp[s][row] = dp[off];
        }
        if (row < n) salpha[row] = expf(log_alpha[base_sc + t0 + row]);
        __syncthreads();
        for (int s = 0; s < n; ++s) {
            float a = salpha[s], k_r = sk[s][row], dk2_r = 0.0f, dq_r = 0.0f;
            #pragma unroll
            for (int c = 0; c < DH; ++c) {
                float s_prev = S_row[c];
                dk2_r = fmaf(s_prev, sdp[s][c], dk2_r);
                float s_new = fmaf(a, s_prev, k_r * su[s][c]);
                S_row[c] = s_new;
                dq_r = fmaf(s_new, sdo[s][c], dq_r);
            }
            int off = base_vec + (t0 + s) * DH + row;
            dq_out[off] = dq_r;
            dk_out[off] = dk1[off] + dk2_r;
        }
        __syncthreads();
    }
}
"""


class _GatedDeltaFP32Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta, log_alpha):
        with torch.autocast(q.device.type, enabled=False):
            q_f = q.float().contiguous()
            k_f = k.float().contiguous()
            v_f = v.float().contiguous()
            b_f = beta.float().contiguous()
            la_f = log_alpha.float().contiguous()
            bs, h, seq_len, dh = q_f.shape
            o = torch.empty_like(v_f)
            u = torch.empty_like(v_f)
            p = torch.empty_like(v_f)
            mod = nr.compile_cuda(_fp32_delta_src(dh), f"gdn_f32_d{dh}.cu")
            mod.launch("gdn_f32_fwd_kernel", bs * h, dh, [q_f, k_f, v_f, b_f, la_f, o, u, p, seq_len])
            ctx.save_for_backward(q_f, k_f, v_f, b_f, la_f, o, u, p)
            ctx.dh = dh
            return o

    @staticmethod
    def backward(ctx, do):
        with torch.autocast(do.device.type, enabled=False):
            q, k, v, b_f, la, o, u, p = ctx.saved_tensors
            dh = ctx.dh
            do_f = do.float().contiguous()
            bs, h, seq_len, _ = q.shape
            dv = torch.empty_like(v)
            db = torch.empty_like(b_f)
            dk1 = torch.empty_like(k)
            dp = torch.empty_like(v)
            dla = torch.empty_like(la)
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            mod = nr.compile_cuda(_fp32_delta_src(dh), f"gdn_f32_d{dh}.cu")
            mod.launch("gdn_f32_bwd_pass1_kernel", bs * h, dh, [q, k, v, b_f, la, o, u, p, do_f, dv, db, dk1, dp, dla, seq_len])
            mod.launch("gdn_f32_bwd_pass2_kernel", bs * h, dh, [k, u, la, do_f, dp, dk1, dq, dk, seq_len])
            return dq, dk, dv, db, dla


def gated_delta_fp32(q, k, v, beta, log_alpha):
    return _GatedDeltaFP32Fn.apply(q, k, v, beta, log_alpha)


def gated_delta_cuda(qkv, ab_raw, a_log, dt_bias, heads: int):
    """Dispatch between register-resident recurrence (short sequences) and chunk-32 WY Tensor-Core."""
    b, seq_len, _ = qkv.shape
    if b * heads >= 32 and seq_len <= 512:
        return gated_delta_recurrent(qkv, ab_raw, a_log, dt_bias, heads)
    return gated_delta_chunk_tc(qkv, ab_raw, a_log, dt_bias, heads)
