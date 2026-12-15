"""Native NVRTC CUDA kernels and in-place PyTorch model acceleration."""

import torch
import torch.nn.functional as F

from .conv import causal_conv4
from .decode import FastDecodeCache
from .flash_ledger import flash_ledger, flash_ledger_bf16, flash_ledger_fp32
from .flash_swa import flash_swa, sliding_window_attention_ref
from .gated_delta import (
    gated_delta_chunk_tc,
    gated_delta_cuda,
    gated_delta_fp32,
    gated_delta_recurrent,
)
from .householder import householder_scan_cuda
from .ops import (
    ab_l2n_split,
    ledger_epilogue,
    ledger_prep,
    onorm_silu_gate,
    ow_ledger_prep,
    transpose_mul_sigmoid,
)
from .runtime import compile_cuda

__all__ = [
    "FastDecodeCache",
    "ab_l2n_split",
    "causal_conv4",
    "compile_cuda",
    "flash_ledger",
    "flash_ledger_bf16",
    "flash_ledger_fp32",
    "flash_swa",
    "gated_delta_chunk_tc",
    "gated_delta_cuda",
    "gated_delta_fp32",
    "gated_delta_recurrent",
    "householder_scan_cuda",
    "ledger_epilogue",
    "ledger_prep",
    "onorm_silu_gate",
    "ow_ledger_prep",
    "patch_model",
    "sliding_window_attention_ref",
    "transpose_mul_sigmoid",
]


def patch_model(model):
    """Replace GatedDeltaNet, LedgerAttention, and SlidingWindowAttention with CUDA kernels.

    Preserves module parameters, state_dict keys, and wrapper modules (including PhraseEventModel).
    """
    from .. import ledger, models

    target = model.base if hasattr(model, "base") and isinstance(model.base, models.Model) else model
    for block in target.blocks:
        mix = block.mix
        if isinstance(mix, models.GatedDeltaNet):
            if mix.dh in (32, 64):
                def _gdn_fwd(x, m=mix):
                    qkv = causal_conv4(m.qkv(x), m.conv.weight, silu=True)
                    o = gated_delta_cuda(qkv, m.ab(x), m.A_log, m.dt_bias, m.H)
                    return m.out(onorm_silu_gate(o, m.onorm.w, m.gate(x)))
                mix.forward = _gdn_fwd
            else:
                def _gdn_fwd_fb(x, m=mix):
                    b, seq_len, d = x.shape
                    heads, dh = m.H, m.dh
                    qkv = causal_conv4(m.qkv(x), m.conv.weight, silu=True)
                    q, k, v = (t.reshape(b, seq_len, heads, dh).transpose(1, 2) for t in qkv.chunk(3, -1))
                    ab_out = m.ab(x)
                    with torch.autocast(x.device.type, enabled=False):
                        q_f, k_f = models.l2n(q.float()), models.l2n(k.float())
                        bl, al = ab_out.float().chunk(2, -1)
                        beta = torch.sigmoid(bl) * 2.0
                        log_alpha = -m.A_log.exp() * F.softplus(al + m.dt_bias)
                        o = gated_delta_fp32(q_f, k_f, v.float(), beta.transpose(1, 2), log_alpha.transpose(1, 2))
                    o = m.onorm(o.transpose(1, 2).to(x.dtype))
                    o = o * F.silu(m.gate(x)).view(b, seq_len, heads, dh)
                    return m.out(o.reshape(b, seq_len, d))
                mix.forward = _gdn_fwd_fb

        elif isinstance(mix, models.SlidingWindowAttention):
            def _swa_fwd(x, m=mix):
                b, seq_len, d = x.shape
                z = causal_conv4(m.qkv(x), m.conv.weight, silu=False)
                q_raw, k_raw, v_raw = z.split([d, m.kv_dim, m.kv_dim], dim=-1)
                q = q_raw.reshape(b, seq_len, m.heads, m.dh).transpose(1, 2)
                k = k_raw.reshape(b, seq_len, m.kv_heads, m.dh).transpose(1, 2)
                v = v_raw.reshape(b, seq_len, m.kv_heads, m.dh).transpose(1, 2)
                if m.q_norm is not None:
                    q, k = m.q_norm(q).to(v.dtype), m.k_norm(k).to(v.dtype)
                y = flash_swa(q, k, v, m.window)
                if m.dh in (32, 64):
                    return m.out(transpose_mul_sigmoid(y, m.gate(x)))
                return m.out(y.transpose(1, 2).reshape(b, seq_len, d) * m.gate(x).sigmoid())
            mix.forward = _swa_fwd

        elif isinstance(mix, ledger.LedgerAttention):
            if mix.overwrite_only and mix.dh in (32, 64) and mix.dw == 32:
                def _ow_fwd(x, events=None, m=mix):
                    z = causal_conv4(m.qkv(x), m.conv.weight, silu=False)
                    q, k, v, w_norm, logits = ow_ledger_prep(z, m.wk(x), m.lam(x), m.heads, m.dh, m.dw)
                    if m.q_norm is not None:
                        q, k = m.q_norm(q).to(v.dtype), m.k_norm(k).to(v.dtype)
                    y = flash_ledger(q, k, v, w_norm, logits)
                    return m.out(transpose_mul_sigmoid(y, m.gate(x)))
                mix.forward = _ow_fwd
            elif not mix.overwrite_only and mix.dh in (32, 64) and mix.dw == 32 and mix.dt == 8:
                def _led_fwd(x, events=None, m=mix):
                    z = causal_conv4(m.qkv(x), m.conv.weight, silu=False)
                    ab_in = events if events is not None else x
                    with torch.autocast(x.device.type, enabled=False):
                        ab = m.ab(ab_in.float())
                        a_n, b_n = ab_l2n_split(ab, m.heads)
                        p_mat = householder_scan_cuda(a_n, b_n)
                    q, k, vals, w_norm, logits = ledger_prep(z, m.wk(x), m.lam(x), p_mat, m.heads, m.dh, m.dw)
                    if m.q_norm is not None:
                        q, k = m.q_norm(q).to(vals.dtype), m.k_norm(k).to(vals.dtype)
                    y = flash_ledger(q, k, vals, w_norm, logits)
                    out_pre = ledger_epilogue(y, p_mat, m.frame, m.tgate(x), m.gate(x), m.heads, m.dh)
                    return m.out(out_pre)
                mix.forward = _led_fwd
            else:
                def _led_fwd_fb(x, events=None, m=mix):
                    b, seq_len, d = x.shape
                    heads, dh, dt = m.heads, m.dh, m.dt
                    z = causal_conv4(m.qkv(x), m.conv.weight, silu=False)
                    q, k, v = (t.reshape(b, seq_len, heads, dh).transpose(1, 2) for t in z.chunk(3, -1))
                    if m.q_norm is not None:
                        q, k = m.q_norm(q).to(v.dtype), m.k_norm(k).to(v.dtype)
                    w = m.wk(x).reshape(b, seq_len, heads, m.dw).transpose(1, 2)
                    logits = m.lam(x).transpose(1, 2)
                    ab = m.ab(x) if events is None and not m.overwrite_only else None
                    with torch.autocast(x.device.type, enabled=False):
                        w_norm = ledger.l2n(w.float())
                        logits_f = logits.float()
                        if m.overwrite_only:
                            y = flash_ledger(q, k, v, w_norm, logits_f)
                        else:
                            if events is not None:
                                ab = m.ab(events.float())
                            normals = ledger.l2n(ab.float().reshape(b, seq_len, heads, 2, 2, dt).transpose(1, 2))
                            p_mat = householder_scan_cuda(normals[..., 0, :], normals[..., 1, :])
                            local = (p_mat.transpose(-1, -2) @ v[..., :dt].float().unsqueeze(-1)).squeeze(-1)
                            values = torch.cat([local.to(v.dtype), v[..., dt:], v[..., :dt]], dim=-1)
                            y = flash_ledger(q, k, values, w_norm, logits_f)
                            rotated = y[..., :dt].float()
                            if m.frame is not None:
                                rotated = rotated + m.frame[None, :, None, :]
                            rotated = (p_mat @ rotated.unsqueeze(-1)).squeeze(-1)
                            gate = m.tgate(x).float().sigmoid().transpose(1, 2).unsqueeze(-1)
                            read = torch.lerp(y[..., dh:].float(), rotated, gate)
                            y = torch.cat([read.to(y.dtype), y[..., dt:dh]], dim=-1)
                    y = y.transpose(1, 2).reshape(b, seq_len, d)
                    return m.out(y * m.gate(x).sigmoid())
                mix.forward = _led_fwd_fb
    return model
