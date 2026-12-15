"""Fused preparation, epilogue, and gating CUDA kernels for WSN layers."""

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


def _ops_src(DH: int, DW: int, is_bf16: bool) -> str:
    assert DH in (32, 64) and DW == 32
    DV = DH + 8
    return (
        f"#define DH {DH}\n#define DW {DW}\n#define DV {DV}\n#define DT 8\n"
        + _io_helpers(is_bf16)
        + r"""
__device__ __forceinline__ float sig_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

extern "C" __global__ void ab_l2n_split_fwd_kernel(
    const float* __restrict__ ab_raw,
    float* __restrict__ a_out,
    float* __restrict__ b_out,
    float* __restrict__ inv_save,
    int L, int H
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;

    float x = ab_raw[(((long long)b * L + t) * H + h) * 32 + tid];
    float s2 = x * x;
    s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
    float inv = rsqrtf(s2 + 1e-12f);
    float y = x * inv;

    int vec = tid >> 3;
    int p = vec >> 1;
    int is_b = vec & 1;
    int d = tid & 7;
    long long out_off = (long long)tok * 16 + p * 8 + d;
    if (is_b) b_out[out_off] = y;
    else      a_out[out_off] = y;
    if (d == 0) inv_save[(long long)tok * 4 + vec] = inv;
}

extern "C" __global__ void ab_l2n_split_bwd_kernel(
    const float* __restrict__ a_norm,
    const float* __restrict__ b_norm,
    const float* __restrict__ inv_save,
    const float* __restrict__ da,
    const float* __restrict__ db,
    float* __restrict__ dab_raw,
    int L, int H
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;

    int vec = tid >> 3;
    int p = vec >> 1;
    int is_b = vec & 1;
    int d = tid & 7;
    long long off = (long long)tok * 16 + p * 8 + d;
    float y = is_b ? b_norm[off] : a_norm[off];
    float dy = is_b ? db[off] : da[off];

    float dot = y * dy;
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    float inv = inv_save[(long long)tok * 4 + vec];
    dab_raw[(((long long)b * L + t) * H + h) * 32 + tid] = inv * (dy - y * dot);
}

extern "C" __global__ void ow_ledger_prep_fwd_kernel(
    const IO_T* __restrict__ z_qkv,
    const IO_T* __restrict__ w_raw,
    const IO_T* __restrict__ lam_raw,
    IO_T* __restrict__ q_out,
    IO_T* __restrict__ k_out,
    IO_T* __restrict__ v_out,
    float* __restrict__ w_norm_out,
    float* __restrict__ w_inv_save,
    float* __restrict__ logits_out,
    int L, int H
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;

    long long z_base = ((long long)b * L + t) * 3 * D + h * DH;
    long long dh_off = (long long)tok * DH + tid;
    q_out[dh_off] = z_qkv[z_base + tid];
    k_out[dh_off] = z_qkv[z_base + D + tid];
    v_out[dh_off] = z_qkv[z_base + 2 * D + tid];

    if (tid < 32) {
        float wv = io_to_f32(w_raw[(((long long)b * L + t) * H + h) * 32 + tid]);
        float s2 = wv * wv;
        s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
        float inv = rsqrtf(s2 + 1e-12f);
        w_norm_out[(long long)tok * 32 + tid] = wv * inv;
        if (tid == 0) {
            w_inv_save[tok] = inv;
            logits_out[tok] = io_to_f32(lam_raw[((long long)b * L + t) * H + h]);
        }
    }
}

extern "C" __global__ void ow_ledger_prep_bwd_kernel(
    const float* __restrict__ w_norm,
    const float* __restrict__ w_inv,
    const IO_T* __restrict__ dq,
    const IO_T* __restrict__ dk,
    const IO_T* __restrict__ dv,
    const float* __restrict__ dw_norm,
    const float* __restrict__ dlogits,
    IO_T* __restrict__ dz_qkv,
    IO_T* __restrict__ dw_raw,
    IO_T* __restrict__ dlam_raw,
    int L, int H
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;

    long long z_base = ((long long)b * L + t) * 3 * D + h * DH;
    long long dh_off = (long long)tok * DH + tid;
    dz_qkv[z_base + tid] = dq[dh_off];
    dz_qkv[z_base + D + tid] = dk[dh_off];
    dz_qkv[z_base + 2 * D + tid] = dv[dh_off];

    if (tid < 32) {
        float wn = w_norm[(long long)tok * 32 + tid];
        float dwn = dw_norm[(long long)tok * 32 + tid];
        float dot = wn * dwn;
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        float inv = w_inv[tok];
        dw_raw[(((long long)b * L + t) * H + h) * 32 + tid] = f32_to_io(inv * (dwn - wn * dot));
        if (tid == 0) dlam_raw[((long long)b * L + t) * H + h] = f32_to_io(dlogits[tok]);
    }
}

extern "C" __global__ void ledger_prep_fwd_kernel(
    const IO_T* __restrict__ z_qkv,
    const IO_T* __restrict__ w_raw,
    const IO_T* __restrict__ lam_raw,
    const float* __restrict__ P,
    IO_T* __restrict__ q_out,
    IO_T* __restrict__ k_out,
    IO_T* __restrict__ vals_out,
    float* __restrict__ w_norm_out,
    float* __restrict__ w_inv_save,
    float* __restrict__ logits_out,
    int L, int H
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;

    __shared__ float sv8[8];

    long long z_base = ((long long)b * L + t) * 3 * D + h * DH;
    if (tid < DH) {
        IO_T qv = z_qkv[z_base + tid];
        IO_T kv = z_qkv[z_base + D + tid];
        IO_T vv = z_qkv[z_base + 2 * D + tid];
        long long dh_off = (long long)tok * DH + tid;
        q_out[dh_off] = qv;
        k_out[dh_off] = kv;
        if (tid < 8) {
            sv8[tid] = io_to_f32(vv);
            vals_out[(long long)tok * DV + DH + tid] = vv;
        } else {
            vals_out[(long long)tok * DV + tid] = vv;
        }
    }
    if (tid < 32) {
        float wv = io_to_f32(w_raw[(((long long)b * L + t) * H + h) * 32 + tid]);
        float s2 = wv * wv;
        s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
        float inv = rsqrtf(s2 + 1e-12f);
        w_norm_out[(long long)tok * 32 + tid] = wv * inv;
        if (tid == 0) {
            w_inv_save[tok] = inv;
            logits_out[tok] = io_to_f32(lam_raw[((long long)b * L + t) * H + h]);
        }
    }
    __syncthreads();

    if (tid < 8) {
        const float* Pt = P + (long long)tok * 64;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(Pt[j * 8 + tid], sv8[j], acc);
        vals_out[(long long)tok * DV + tid] = f32_to_io(acc);
    }
}

extern "C" __global__ void ledger_prep_bwd_kernel(
    const IO_T* __restrict__ z_qkv,
    const float* __restrict__ P,
    const float* __restrict__ w_norm,
    const float* __restrict__ w_inv,
    const IO_T* __restrict__ dq,
    const IO_T* __restrict__ dk,
    const IO_T* __restrict__ dvals,
    const float* __restrict__ dw_norm,
    const float* __restrict__ dlogits,
    IO_T* __restrict__ dz_qkv,
    IO_T* __restrict__ dw_raw,
    IO_T* __restrict__ dlam_raw,
    float* __restrict__ dP,
    int L, int H
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;

    __shared__ float sv8[8];
    __shared__ float sdloc[8];

    long long z_base = ((long long)b * L + t) * 3 * D + h * DH;
    if (tid < DH) {
        long long dh_off = (long long)tok * DH + tid;
        dz_qkv[z_base + tid] = dq[dh_off];
        dz_qkv[z_base + D + tid] = dk[dh_off];
        if (tid < 8) {
            sv8[tid] = io_to_f32(z_qkv[z_base + 2 * D + tid]);
            sdloc[tid] = io_to_f32(dvals[(long long)tok * DV + tid]);
        } else {
            dz_qkv[z_base + 2 * D + tid] = dvals[(long long)tok * DV + tid];
        }
    }
    if (tid < 32) {
        float wn = w_norm[(long long)tok * 32 + tid];
        float dwn = dw_norm[(long long)tok * 32 + tid];
        float dot = wn * dwn;
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        float inv = w_inv[tok];
        dw_raw[(((long long)b * L + t) * H + h) * 32 + tid] = f32_to_io(inv * (dwn - wn * dot));
        if (tid == 0) dlam_raw[((long long)b * L + t) * H + h] = f32_to_io(dlogits[tok]);
    }
    __syncthreads();

    int r = tid >> 3, c = tid & 7;
    dP[(long long)tok * 64 + tid] = sv8[r] * sdloc[c];

    if (tid < 8) {
        const float* Pt = P + (long long)tok * 64;
        float acc = io_to_f32(dvals[(long long)tok * DV + DH + tid]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(Pt[tid * 8 + j], sdloc[j], acc);
        dz_qkv[z_base + 2 * D + tid] = f32_to_io(acc);
    }
}

extern "C" __global__ void ledger_epilogue_fwd_kernel(
    const IO_T* __restrict__ y,
    const float* __restrict__ P,
    const float* __restrict__ frame,
    const IO_T* __restrict__ tgate_raw,
    const IO_T* __restrict__ gate_raw,
    IO_T* __restrict__ out,
    int L, int H, int has_frame
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;

    __shared__ float sy8[8];
    if (tid < 8) {
        float v = io_to_f32(y[(long long)tok * DV + tid]);
        if (has_frame) v += frame[h * 8 + tid];
        sy8[tid] = v;
    }
    __syncthreads();

    if (tid < DH) {
        long long out_idx = ((long long)b * L + t) * D + h * DH + tid;
        float g = sig_f(io_to_f32(gate_raw[out_idx]));
        float val;
        if (tid < 8) {
            const float* Pt = P + (long long)tok * 64;
            float rot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) rot = fmaf(Pt[tid * 8 + j], sy8[j], rot);
            float plain = io_to_f32(y[(long long)tok * DV + DH + tid]);
            float tg = sig_f(io_to_f32(tgate_raw[((long long)b * L + t) * H + h]));
            val = plain + tg * (rot - plain);
        } else {
            val = io_to_f32(y[(long long)tok * DV + tid]);
        }
        out[out_idx] = f32_to_io(val * g);
    }
}

extern "C" __global__ void ledger_epilogue_bwd_kernel(
    const IO_T* __restrict__ y,
    const float* __restrict__ P,
    const float* __restrict__ frame,
    const IO_T* __restrict__ tgate_raw,
    const IO_T* __restrict__ gate_raw,
    const IO_T* __restrict__ dout,
    IO_T* __restrict__ dy,
    float* __restrict__ dP,
    float* __restrict__ dframe,
    IO_T* __restrict__ dtgate_raw,
    IO_T* __restrict__ dgate_raw,
    int L, int H, int has_frame
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;

    __shared__ float sy8[8];
    __shared__ float sdrot[8];

    if (tid < 8) {
        float v = io_to_f32(y[(long long)tok * DV + tid]);
        if (has_frame) v += frame[h * 8 + tid];
        sy8[tid] = v;
    }
    __syncthreads();

    if (tid < DH) {
        long long out_idx = ((long long)b * L + t) * D + h * DH + tid;
        float g = sig_f(io_to_f32(gate_raw[out_idx]));
        float go = io_to_f32(dout[out_idx]);
        if (tid < 8) {
            const float* Pt = P + (long long)tok * 64;
            float rot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) rot = fmaf(Pt[tid * 8 + j], sy8[j], rot);
            float plain = io_to_f32(y[(long long)tok * DV + DH + tid]);
            float tg = sig_f(io_to_f32(tgate_raw[((long long)b * L + t) * H + h]));
            float read = plain + tg * (rot - plain);

            dgate_raw[out_idx] = f32_to_io(go * read * g * (1.0f - g));
            float dread = go * g;
            dy[(long long)tok * DV + DH + tid] = f32_to_io(dread * (1.0f - tg));
            sdrot[tid] = dread * tg;

            float dtg = dread * (rot - plain) * tg * (1.0f - tg);
            dtg += __shfl_xor_sync(0x000000ffu, dtg, 1);
            dtg += __shfl_xor_sync(0x000000ffu, dtg, 2);
            dtg += __shfl_xor_sync(0x000000ffu, dtg, 4);
            if (tid == 0) dtgate_raw[((long long)b * L + t) * H + h] = f32_to_io(dtg);
        } else {
            float yv = io_to_f32(y[(long long)tok * DV + tid]);
            dy[(long long)tok * DV + tid] = f32_to_io(go * g);
            dgate_raw[out_idx] = f32_to_io(go * yv * g * (1.0f - g));
        }
    }
    __syncthreads();

    int r = tid >> 3, c = tid & 7;
    dP[(long long)tok * 64 + tid] = sdrot[r] * sy8[c];

    if (tid < 8) {
        const float* Pt = P + (long long)tok * 64;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(Pt[j * 8 + tid], sdrot[j], acc);
        dy[(long long)tok * DV + tid] = f32_to_io(acc);
        if (has_frame) atomicAdd(dframe + h * 8 + tid, acc);
    }
}

extern "C" __global__ void onorm_silu_gate_fwd_kernel(
    const IO_T* __restrict__ o,
    const float* __restrict__ w,
    const IO_T* __restrict__ gate_raw,
    IO_T* __restrict__ out,
    float* __restrict__ rstd_save,
    int N_rows
) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    int d = threadIdx.x;
    long long off = (long long)row * DH + d;
    float ov = io_to_f32(o[off]);
    float s2 = ov * ov;
    s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
#if DH == 64
    __shared__ float sm[2];
    if ((d & 31) == 0) sm[d >> 5] = s2;
    __syncthreads();
    s2 = sm[0] + sm[1];
#endif
    float rstd = rsqrtf(s2 * (1.0f / (float)DH) + 1e-6f);
    if (d == 0) rstd_save[row] = rstd;
    float gv = io_to_f32(gate_raw[off]);
    out[off] = f32_to_io((ov * rstd * w[d]) * silu_f(gv));
}

extern "C" __global__ void onorm_silu_gate_bwd_kernel(
    const IO_T* __restrict__ o,
    const float* __restrict__ w,
    const IO_T* __restrict__ gate_raw,
    const float* __restrict__ rstd_save,
    const IO_T* __restrict__ dout,
    IO_T* __restrict__ do_out,
    float* __restrict__ dw_out,
    IO_T* __restrict__ dgate_out,
    int N_rows
) {
    int d = threadIdx.x;
    float wd = w[d];
    float dw_acc = 0.0f;
#if DH == 64
    __shared__ float sm[2];
#endif

    for (int row = blockIdx.x; row < N_rows; row += gridDim.x) {
        long long off = (long long)row * DH + d;
        float ov = io_to_f32(o[off]);
        float rstd = rstd_save[row];
        float x_hat = ov * rstd;
        float gv = io_to_f32(gate_raw[off]);
        float sg = sig_f(gv);
        float silu_g = gv * sg;
        float dsilu_g = sg * (1.0f + gv * (1.0f - sg));
        float go = io_to_f32(dout[off]);

        dgate_out[off] = f32_to_io(go * (x_hat * wd) * dsilu_g);
        float dy = go * silu_g;
        dw_acc += dy * x_hat;

        float dyw = dy * wd;
        float dot = dyw * x_hat;
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
#if DH == 64
        if ((d & 31) == 0) sm[d >> 5] = dot;
        __syncthreads();
        dot = sm[0] + sm[1];
        __syncthreads();
#endif
        do_out[off] = f32_to_io(rstd * (dyw - x_hat * (dot * (1.0f / (float)DH))));
    }
    atomicAdd(dw_out + d, dw_acc);
}

extern "C" __global__ void transpose_mul_sig_fwd_kernel(
    const IO_T* __restrict__ y,
    const IO_T* __restrict__ gate_raw,
    IO_T* __restrict__ out,
    int L, int H
) {
    int tok = blockIdx.x;
    int d = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;
    long long out_off = ((long long)b * L + t) * (H * DH) + h * DH + d;
    float yv = io_to_f32(y[(long long)tok * DH + d]);
    float g = sig_f(io_to_f32(gate_raw[out_off]));
    out[out_off] = f32_to_io(yv * g);
}

extern "C" __global__ void transpose_mul_sig_bwd_kernel(
    const IO_T* __restrict__ y,
    const IO_T* __restrict__ gate_raw,
    const IO_T* __restrict__ dout,
    IO_T* __restrict__ dy,
    IO_T* __restrict__ dgate,
    int L, int H
) {
    int tok = blockIdx.x;
    int d = threadIdx.x;
    int bh = tok / L;
    int t = tok - bh * L;
    int b = bh / H;
    int h = bh - b * H;
    long long out_off = ((long long)b * L + t) * (H * DH) + h * DH + d;
    float yv = io_to_f32(y[(long long)tok * DH + d]);
    float g = sig_f(io_to_f32(gate_raw[out_off]));
    float go = io_to_f32(dout[out_off]);
    dy[(long long)tok * DH + d] = f32_to_io(go * g);
    dgate[out_off] = f32_to_io(go * yv * g * (1.0f - g));
}
"""
    )


def _get_mod(dh: int, dw: int, is_bf16: bool):
    return nr.compile_cuda(_ops_src(dh, dw, is_bf16), f"wsn_ops_d{dh}_w{dw}_{'bf16' if is_bf16 else 'f32'}.cu")


class _AbL2NSplitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ab_raw, heads: int):
        with torch.autocast(ab_raw.device.type, enabled=False):
            ab_c = ab_raw.float().contiguous()
            b, seq_len, _ = ab_c.shape
            a_out = torch.empty((b, heads, seq_len, 2, 8), device=ab_c.device, dtype=torch.float32)
            b_out = torch.empty((b, heads, seq_len, 2, 8), device=ab_c.device, dtype=torch.float32)
            inv_s = torch.empty((b, heads, seq_len, 4), device=ab_c.device, dtype=torch.float32)
            mod = _get_mod(64, 32, False)
            mod.launch("ab_l2n_split_fwd_kernel", b * heads * seq_len, 32, [ab_c, a_out, b_out, inv_s, seq_len, heads])
            ctx.save_for_backward(a_out, b_out, inv_s)
            ctx.meta = (b, seq_len, heads, ab_raw.dtype)
            return a_out, b_out

    @staticmethod
    def backward(ctx, da, db):
        with torch.autocast(da.device.type, enabled=False):
            a_out, b_out, inv_s = ctx.saved_tensors
            b, seq_len, heads, dt = ctx.meta
            dab = torch.empty((b, seq_len, heads * 32), device=da.device, dtype=torch.float32)
            mod = _get_mod(64, 32, False)
            mod.launch(
                "ab_l2n_split_bwd_kernel",
                b * heads * seq_len, 32,
                [a_out, b_out, inv_s, da.float().contiguous(), db.float().contiguous(), dab, seq_len, heads],
            )
            return dab.to(dt), None


def ab_l2n_split(ab_raw: torch.Tensor, heads: int):
    return _AbL2NSplitFn.apply(ab_raw, heads)


class _LedgerPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z_qkv, w_raw, lam_raw, p_mat, heads: int, dh: int, dw: int):
        with torch.autocast(z_qkv.device.type, enabled=False):
            is_bf16 = z_qkv.dtype == torch.bfloat16
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            z_c = z_qkv.to(io_dt).contiguous()
            w_c = w_raw.to(io_dt).contiguous()
            l_c = lam_raw.to(io_dt).contiguous()
            p_c = p_mat.float().contiguous()

            b, seq_len, _ = z_c.shape
            dv = dh + 8
            q_out = torch.empty((b, heads, seq_len, dh), device=z_c.device, dtype=io_dt)
            k_out = torch.empty((b, heads, seq_len, dh), device=z_c.device, dtype=io_dt)
            v_out = torch.empty((b, heads, seq_len, dv), device=z_c.device, dtype=io_dt)
            wn_out = torch.empty((b, heads, seq_len, dw), device=z_c.device, dtype=torch.float32)
            wi_save = torch.empty((b, heads, seq_len), device=z_c.device, dtype=torch.float32)
            lg_out = torch.empty((b, heads, seq_len), device=z_c.device, dtype=torch.float32)

            mod = _get_mod(dh, dw, is_bf16)
            mod.launch(
                "ledger_prep_fwd_kernel", b * heads * seq_len, 64,
                [z_c, w_c, l_c, p_c, q_out, k_out, v_out, wn_out, wi_save, lg_out, seq_len, heads],
            )
            ctx.save_for_backward(z_c, p_c, wn_out, wi_save)
            ctx.meta = (b, seq_len, heads, dh, dw, is_bf16, z_qkv.dtype, w_raw.dtype, lam_raw.dtype)
            return q_out, k_out, v_out, wn_out, lg_out

    @staticmethod
    def backward(ctx, dq, dk, dvals, dw_norm, dlogits):
        with torch.autocast(dq.device.type, enabled=False):
            z_c, p_c, wn_out, wi_save = ctx.saved_tensors
            b, seq_len, heads, dh, dw, is_bf16, z_dt, w_dt, l_dt = ctx.meta
            io_dt = torch.bfloat16 if is_bf16 else torch.float32

            dz = torch.empty_like(z_c)
            dw_r = torch.empty((b, seq_len, heads * dw), device=z_c.device, dtype=io_dt)
            dl_r = torch.empty((b, seq_len, heads), device=z_c.device, dtype=io_dt)
            dp = torch.empty_like(p_c)

            mod = _get_mod(dh, dw, is_bf16)
            mod.launch(
                "ledger_prep_bwd_kernel", b * heads * seq_len, 64,
                [
                    z_c, p_c, wn_out, wi_save,
                    dq.to(io_dt).contiguous(), dk.to(io_dt).contiguous(), dvals.to(io_dt).contiguous(),
                    dw_norm.float().contiguous(), dlogits.float().contiguous(),
                    dz, dw_r, dl_r, dp, seq_len, heads,
                ],
            )
            return dz.to(z_dt), dw_r.to(w_dt), dl_r.to(l_dt), dp, None, None, None


def ledger_prep(z_qkv, w_raw, lam_raw, p_mat, heads: int, dh: int, dw: int = 32):
    return _LedgerPrepFn.apply(z_qkv, w_raw, lam_raw, p_mat, heads, dh, dw)


class _OwLedgerPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z_qkv, w_raw, lam_raw, heads: int, dh: int, dw: int):
        with torch.autocast(z_qkv.device.type, enabled=False):
            is_bf16 = z_qkv.dtype == torch.bfloat16
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            z_c = z_qkv.to(io_dt).contiguous()
            w_c = w_raw.to(io_dt).contiguous()
            l_c = lam_raw.to(io_dt).contiguous()

            b, seq_len, _ = z_c.shape
            q_out = torch.empty((b, heads, seq_len, dh), device=z_c.device, dtype=io_dt)
            k_out = torch.empty((b, heads, seq_len, dh), device=z_c.device, dtype=io_dt)
            v_out = torch.empty((b, heads, seq_len, dh), device=z_c.device, dtype=io_dt)
            wn_out = torch.empty((b, heads, seq_len, dw), device=z_c.device, dtype=torch.float32)
            wi_save = torch.empty((b, heads, seq_len), device=z_c.device, dtype=torch.float32)
            lg_out = torch.empty((b, heads, seq_len), device=z_c.device, dtype=torch.float32)

            mod = _get_mod(dh, dw, is_bf16)
            mod.launch(
                "ow_ledger_prep_fwd_kernel", b * heads * seq_len, dh,
                [z_c, w_c, l_c, q_out, k_out, v_out, wn_out, wi_save, lg_out, seq_len, heads],
            )
            ctx.save_for_backward(wn_out, wi_save)
            ctx.meta = (b, seq_len, heads, dh, dw, is_bf16, z_qkv.dtype, w_raw.dtype, lam_raw.dtype)
            return q_out, k_out, v_out, wn_out, lg_out

    @staticmethod
    def backward(ctx, dq, dk, dv, dw_norm, dlogits):
        with torch.autocast(dq.device.type, enabled=False):
            wn_out, wi_save = ctx.saved_tensors
            b, seq_len, heads, dh, dw, is_bf16, z_dt, w_dt, l_dt = ctx.meta
            io_dt = torch.bfloat16 if is_bf16 else torch.float32

            dz = torch.empty((b, seq_len, 3 * heads * dh), device=dq.device, dtype=io_dt)
            dw_r = torch.empty((b, seq_len, heads * dw), device=dq.device, dtype=io_dt)
            dl_r = torch.empty((b, seq_len, heads), device=dq.device, dtype=io_dt)

            mod = _get_mod(dh, dw, is_bf16)
            mod.launch(
                "ow_ledger_prep_bwd_kernel", b * heads * seq_len, dh,
                [
                    wn_out, wi_save,
                    dq.to(io_dt).contiguous(), dk.to(io_dt).contiguous(), dv.to(io_dt).contiguous(),
                    dw_norm.float().contiguous(), dlogits.float().contiguous(),
                    dz, dw_r, dl_r, seq_len, heads,
                ],
            )
            return dz.to(z_dt), dw_r.to(w_dt), dl_r.to(l_dt), None, None, None


def ow_ledger_prep(z_qkv, w_raw, lam_raw, heads: int, dh: int, dw: int = 32):
    return _OwLedgerPrepFn.apply(z_qkv, w_raw, lam_raw, heads, dh, dw)


class _LedgerEpilogueFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, p_mat, frame, tgate_raw, gate_raw, heads: int, dh: int):
        with torch.autocast(y.device.type, enabled=False):
            is_bf16 = y.dtype == torch.bfloat16
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            y_c = y.to(io_dt).contiguous()
            p_c = p_mat.float().contiguous()
            has_frame = frame is not None
            fr_c = frame.float().contiguous() if has_frame else p_c
            tg_c = tgate_raw.to(io_dt).contiguous()
            g_c = gate_raw.to(io_dt).contiguous()

            b, _, seq_len, _ = y_c.shape
            out = torch.empty((b, seq_len, heads * dh), device=y_c.device, dtype=io_dt)
            mod = _get_mod(dh, 32, is_bf16)
            mod.launch(
                "ledger_epilogue_fwd_kernel", b * heads * seq_len, 64,
                [y_c, p_c, fr_c, tg_c, g_c, out, seq_len, heads, int(has_frame)],
            )
            ctx.save_for_backward(y_c, p_c, fr_c, tg_c, g_c)
            ctx.meta = (b, seq_len, heads, dh, is_bf16, has_frame, y.dtype, frame.dtype if has_frame else None, tgate_raw.dtype, gate_raw.dtype)
            return out

    @staticmethod
    def backward(ctx, dout):
        with torch.autocast(dout.device.type, enabled=False):
            y_c, p_c, fr_c, tg_c, g_c = ctx.saved_tensors
            b, seq_len, heads, dh, is_bf16, has_frame, y_dt, fr_dt, tg_dt, g_dt = ctx.meta
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            do_c = dout.to(io_dt).contiguous()

            dy = torch.empty_like(y_c)
            dp = torch.empty_like(p_c)
            dfr = torch.zeros((heads, 8), device=y_c.device, dtype=torch.float32) if has_frame else dp
            dtg = torch.empty_like(tg_c)
            dg = torch.empty_like(g_c)

            mod = _get_mod(dh, 32, is_bf16)
            mod.launch(
                "ledger_epilogue_bwd_kernel", b * heads * seq_len, 64,
                [y_c, p_c, fr_c, tg_c, g_c, do_c, dy, dp, dfr, dtg, dg, seq_len, heads, int(has_frame)],
            )
            return dy.to(y_dt), dp, (dfr.to(fr_dt) if has_frame else None), dtg.to(tg_dt), dg.to(g_dt), None, None


def ledger_epilogue(y, p_mat, frame, tgate_raw, gate_raw, heads: int, dh: int):
    return _LedgerEpilogueFn.apply(y, p_mat, frame, tgate_raw, gate_raw, heads, dh)


class _OnormSiluGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o, w, gate_raw):
        with torch.autocast(o.device.type, enabled=False):
            is_bf16 = o.dtype == torch.bfloat16
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            o_c = o.to(io_dt).contiguous()
            w_f = w.float().contiguous()
            g_c = gate_raw.to(io_dt).contiguous()

            b, seq_len, heads, dh = o_c.shape
            n_rows = b * seq_len * heads
            out = torch.empty((b, seq_len, heads * dh), device=o_c.device, dtype=io_dt)
            rstd = torch.empty((n_rows,), device=o_c.device, dtype=torch.float32)
            mod = _get_mod(dh, 32, is_bf16)
            mod.launch("onorm_silu_gate_fwd_kernel", n_rows, dh, [o_c, w_f, g_c, out, rstd, n_rows])
            ctx.save_for_backward(o_c, w_f, g_c, rstd)
            ctx.meta = (dh, n_rows, is_bf16, o.dtype, w.dtype, gate_raw.dtype)
            return out

    @staticmethod
    def backward(ctx, dout):
        with torch.autocast(dout.device.type, enabled=False):
            o_c, w_f, g_c, rstd = ctx.saved_tensors
            dh, n_rows, is_bf16, o_dt, w_dt, g_dt = ctx.meta
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            do_c = dout.to(io_dt).contiguous()

            do_in = torch.empty_like(o_c)
            dw = torch.zeros_like(w_f)
            dg = torch.empty_like(g_c)
            mod = _get_mod(dh, 32, is_bf16)
            mod.launch("onorm_silu_gate_bwd_kernel", min(n_rows, 256), dh, [o_c, w_f, g_c, rstd, do_c, do_in, dw, dg, n_rows])
            return do_in.to(o_dt), dw.to(w_dt), dg.to(g_dt)


def onorm_silu_gate(o, w, gate_raw):
    return _OnormSiluGateFn.apply(o, w, gate_raw)


class _TransposeMulSigFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, gate_raw):
        with torch.autocast(y.device.type, enabled=False):
            is_bf16 = y.dtype == torch.bfloat16
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            y_c = y.to(io_dt).contiguous()
            g_c = gate_raw.to(io_dt).contiguous()
            b, heads, seq_len, dh = y_c.shape
            out = torch.empty((b, seq_len, heads * dh), device=y_c.device, dtype=io_dt)
            mod = _get_mod(dh, 32, is_bf16)
            mod.launch("transpose_mul_sig_fwd_kernel", b * heads * seq_len, dh, [y_c, g_c, out, seq_len, heads])
            ctx.save_for_backward(y_c, g_c)
            ctx.meta = (b, seq_len, heads, dh, is_bf16, y.dtype, gate_raw.dtype)
            return out

    @staticmethod
    def backward(ctx, dout):
        with torch.autocast(dout.device.type, enabled=False):
            y_c, g_c = ctx.saved_tensors
            b, seq_len, heads, dh, is_bf16, y_dt, g_dt = ctx.meta
            io_dt = torch.bfloat16 if is_bf16 else torch.float32
            do_c = dout.to(io_dt).contiguous()
            dy = torch.empty_like(y_c)
            dg = torch.empty_like(g_c)
            mod = _get_mod(dh, 32, is_bf16)
            mod.launch("transpose_mul_sig_bwd_kernel", b * heads * seq_len, dh, [y_c, g_c, do_c, dy, dg, seq_len, heads])
            return dy.to(y_dt), dg.to(g_dt)


def transpose_mul_sigmoid(y, gate_raw):
    return _TransposeMulSigFn.apply(y, gate_raw)
