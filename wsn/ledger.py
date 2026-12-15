"""Coupled-overwrite Ledger attention, SO(8) Householder transport, and phrase-event wrappers."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def l2n(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def householder_pairs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compose paired Householder reflections into SO(d) matrices.

    Args:
        a, b: Unit vectors of shape (..., m, d).
    Returns:
        Matrices T = prod_p (I - 2 a_p a_p^T)(I - 2 b_p b_p^T) of shape (..., d, d).
    """
    *lead, m, d = a.shape
    t_mat = torch.eye(d, device=a.device, dtype=a.dtype).expand(*lead, d, d)
    for p in range(m):
        for u in (a[..., p, :], b[..., p, :]):
            t_mat = t_mat - 2 * (t_mat @ u[..., :, None]) * u[..., None, :]
    return t_mat


def prefix_product(t_mat: torch.Tensor, chunk_size: int = 16) -> torch.Tensor:
    """Inclusive matrix prefix product along dim -3: P_i = T_i @ ... @ T_0."""
    b, h, seq_len, d, _ = t_mat.shape
    pad = (-seq_len) % chunk_size
    if pad:
        eye = torch.eye(d, device=t_mat.device, dtype=t_mat.dtype).expand(b, h, pad, d, d)
        t_mat = torch.cat([t_mat, eye], 2)
    n_chunks = t_mat.shape[2] // chunk_size
    p_mat = t_mat.reshape(b, h, n_chunks, chunk_size, d, d)
    off = 1
    while off < chunk_size:
        p_mat = torch.cat([p_mat[..., :off, :, :], p_mat[..., off:, :, :] @ p_mat[..., :-off, :, :]], dim=-3)
        off *= 2
    tot = p_mat[..., -1, :, :]
    cur = torch.eye(d, device=t_mat.device, dtype=t_mat.dtype).expand(b, h, d, d)
    carries = [cur]
    for n in range(n_chunks - 1):
        cur = tot[:, :, n] @ cur
        carries.append(cur)
    p_mat = p_mat @ torch.stack(carries, 2)[:, :, :, None]
    return p_mat.reshape(b, h, n_chunks * chunk_size, d, d)[:, :, :seq_len]


def survival_bias(w: torch.Tensor, logits: torch.Tensor, power: int = 4) -> torch.Tensor:
    """Coupled write-survival log-prior. Rows are reads, columns are writes, diagonal survives."""
    sim = (w @ w.transpose(-1, -2)).clamp(0, 1).pow(power)
    alpha = logits.sigmoid().unsqueeze(-1)
    log_decay = torch.log1p(-(alpha * sim).clamp_max(1 - 1e-6)).tril(-1)
    return log_decay.cumsum(-2) + F.logsigmoid(logits).unsqueeze(-2)


class LedgerAttention(nn.Module):
    """Attention with coupled write-key overwriting and optional SO(dt) value transport."""

    def __init__(
        self,
        d: int,
        heads: int,
        *,
        frame: bool = True,
        dw: int = 32,
        dt: int = 8,
        overwrite_only: bool = False,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.heads, self.dh = heads, d // heads
        self.dt, self.dw = dt, dw
        self.overwrite_only = overwrite_only
        self.qk_norm = qk_norm
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(3 * d, 3 * d, 4, padding=3, groups=3 * d, bias=False)
        if qk_norm:
            from .models import RMSNorm

            self.q_norm = RMSNorm(self.dh)
            self.k_norm = RMSNorm(self.dh)
        else:
            self.q_norm = None
            self.k_norm = None
        self.wk = nn.Linear(d, heads * dw, bias=False)
        self.lam = nn.Linear(d, heads)
        if not overwrite_only:
            self.ab = nn.Linear(d, heads * 4 * dt, bias=False)
            self.frame = nn.Parameter(torch.randn(heads, dt) * 0.5) if frame else None
            self.tgate = nn.Linear(d, heads)
        self.gate = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    @torch.no_grad()
    def init_special(self):
        self.conv.weight[:, 0, -1].fill_(1)
        self.conv.weight[:, 0, :-1].normal_(0, 0.1)
        self.lam.bias.fill_(2)
        if self.overwrite_only:
            return
        pair = self.ab.weight.view(self.heads, 2, 2, self.dt, -1)
        pair[:, :, 1].copy_(pair[:, :, 0])

    def forward(self, x: torch.Tensor, events=None) -> torch.Tensor:
        b, seq_len, d = x.shape
        heads, dh = self.heads, self.dh
        z = self.conv(self.qkv(x).transpose(1, 2))[..., :seq_len].transpose(1, 2)
        q, k, v = (t.reshape(b, seq_len, heads, dh).transpose(1, 2) for t in z.chunk(3, -1))
        if self.q_norm is not None:
            q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        y = self._read(x, q, k, v, events)
        y = y.transpose(1, 2).reshape(b, seq_len, d)
        return self.out(y * self.gate(x).sigmoid())

    def _read(self, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, events=None) -> torch.Tensor:
        b, heads, seq_len, dh = q.shape
        dt = self.dt
        w = self.wk(x).reshape(b, seq_len, heads, self.dw).transpose(1, 2)
        logits = self.lam(x).transpose(1, 2)
        ab = self.ab(x) if events is None and not self.overwrite_only else None
        with torch.autocast(x.device.type, enabled=False):
            bias = survival_bias(l2n(w.float()), logits.float())
            future = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).triu(1)
            bias = bias.masked_fill(future, -torch.inf)
            if self.overwrite_only:
                return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
            if events is not None:
                ab = self.ab(events.float())
            normals = l2n(ab.float().reshape(b, seq_len, heads, 2, 2, dt).transpose(1, 2))
            p_mat = prefix_product(householder_pairs(normals[..., 0, :], normals[..., 1, :]))
            local = (p_mat.transpose(-1, -2) @ v[..., :dt].float().unsqueeze(-1)).squeeze(-1)
        values = torch.cat([local.to(v.dtype), v[..., dt:], v[..., :dt]], dim=-1)
        y = F.scaled_dot_product_attention(q, k, values, attn_mask=bias.to(q.dtype))
        with torch.autocast(x.device.type, enabled=False):
            rotated = y[..., :dt].float()
            if self.frame is not None:
                rotated = rotated + self.frame[None, :, None, :]
            rotated = (p_mat @ rotated.unsqueeze(-1)).squeeze(-1)
        gate = self.tgate(x).float().sigmoid().transpose(1, 2).unsqueeze(-1)
        read = torch.lerp(y[..., dh:].float(), rotated, gate)
        return torch.cat([read.to(y.dtype), y[..., dt:dh]], dim=-1)


class ConstantLerp(nn.Module):
    """Parameter-free Householder pair damping: b_eff = lerp(a, b, damp)."""

    def __init__(self, projection: nn.Module, heads: int, damp: float = 0.35):
        super().__init__()
        self.projection = projection
        self.heads = heads
        self.damp = float(damp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.projection(x)
        a, b = raw.view(*x.shape[:-1], self.heads, 2, 2, -1).unbind(-2)
        return torch.stack((a, torch.lerp(a, b, self.damp)), -2).reshape_as(raw)


class EventGatedLerp(nn.Module):
    """Per-head event-strength gate over Householder pairs: b_eff = lerp(a, b, c_max * sigmoid(gate(x)))."""

    def __init__(self, projection: nn.Module, d: int, heads: int, c_max: float = 0.70):
        super().__init__()
        self.projection = projection
        self.heads = heads
        self.c_max = float(c_max)
        self.gate = nn.Linear(d, heads)
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.projection(x)
        a, b = raw.view(*x.shape[:-1], self.heads, 2, 2, -1).unbind(-2)
        eff = self.c_max * torch.sigmoid(self.gate(x)).unsqueeze(-1).unsqueeze(-1)
        return torch.stack((a, torch.lerp(a, b, eff)), -2).reshape_as(raw)


class PhraseEncoder(nn.Module):
    """Finite-window causal SwiGLU W-gram encoder over raw input embeddings."""

    def __init__(self, d: int, window: int = 4, hidden=None):
        super().__init__()
        from .models import RMSNorm

        self.d = d
        self.window = window
        mid = hidden if hidden is not None else d
        self.in_norm = RMSNorm(d)
        self.conv = nn.Conv1d(d, 2 * mid, kernel_size=window, padding=window - 1, bias=True)
        self.proj = nn.Linear(mid, d, bias=False)
        self.out_norm = RMSNorm(d)
        nn.init.normal_(self.conv.weight, std=1.0 / math.sqrt(d * window))
        nn.init.zeros_(self.conv.bias)
        nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(mid))

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        seq_len = e.shape[1]
        h_norm = self.in_norm(e)
        u, v = self.conv(h_norm.transpose(1, 2))[..., :seq_len].transpose(1, 2).chunk(2, dim=-1)
        return self.out_norm(h_norm + self.proj(F.silu(u) * v))


class PhraseEventModel(nn.Module):
    """Wraps a WSN model to drive Ledger transport from a local W-gram phrase encoder."""

    def __init__(self, base, window: int = 4, hidden=None, c_max: float = 0.70, use_event_gate: bool = True):
        super().__init__()
        self.base = base
        self.arch = f"{base.arch}_phraseW{window}"
        self.d = base.d
        self.ff = base.ff
        self.phrase = PhraseEncoder(base.d, window=window, hidden=hidden)
        for block in self.base.blocks:
            if isinstance(block.mix, LedgerAttention) and hasattr(block.mix, "ab"):
                proj = block.mix.ab.projection if isinstance(block.mix.ab, ConstantLerp) else block.mix.ab
                if use_event_gate:
                    block.mix.ab = EventGatedLerp(proj, base.d, block.mix.heads, c_max=c_max)
                elif c_max < 1.0:
                    block.mix.ab = ConstantLerp(proj, block.mix.heads, damp=c_max)

    def forward(self, tokens=None, cont=None, *, return_hidden: bool = False, grad_ckpt: bool = False):
        x = self.base.emb(tokens) if tokens is not None else self.base.cin(cont)
        ev = self.phrase(x)
        sources = {"inputs": ev, "changes": ev}
        if tokens is None and any(b.source == "changes" for b in self.base.blocks):
            diff = self.base.cin(cont - torch.cat([cont[:, :1], cont[:, :-1]], 1))
            sources["changes"] = self.phrase(diff)
        if grad_ckpt and self.training:
            from torch.utils.checkpoint import checkpoint

            src_in, src_ch = sources["inputs"], sources["changes"]
            for block in self.base.blocks:
                def _run(h_in, s_in, s_ch, blk=block):
                    return blk(h_in, {"inputs": s_in, "changes": s_ch})

                x = checkpoint(_run, x, src_in, src_ch, use_reentrant=False)
        else:
            for block in self.base.blocks:
                x = block(x, sources)
        h = self.base.norm(x)
        if return_hidden:
            return {"hidden": h}
        if tokens is not None:
            return {"logits": F.linear(h, self.base.emb.weight)}
        return {"cont": self.base.cout(h)}

    @property
    def blocks(self):
        return self.base.blocks

    @property
    def emb(self):
        return self.base.emb


def count_non_emb_params(model: nn.Module) -> int:
    return sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith(("emb.", "cin.", "cout.", "base.emb.", "base.cin.", "base.cout."))
    )


def build_phrase_model(
    arch: str,
    d: int,
    heads: int,
    target: int,
    *,
    window: int = 4,
    hidden=None,
    damp: float = 0.35,
    use_event_gate: bool = True,
    swa_window: int = 8192,
    qk_norm_ledger: bool = False,
    **inputs,
):
    """Build PhraseEventModel with non-embedding parameters matched to target."""
    from . import models

    c_max = min(1.0, 2.0 * damp) if use_event_gate else damp
    layout_len = len(models.LAYOUTS.get(arch, arch))
    with torch.random.fork_rng(devices=[]):
        probe = PhraseEventModel(
            models.Model(
                arch, d, heads, 64, swa_window=swa_window, qk_norm_ledger=qk_norm_ledger, **inputs
            ),
            window=window,
            hidden=hidden,
            c_max=c_max,
            use_event_gate=use_event_gate,
        )
        small = count_non_emb_params(probe)
    per_unit = 3 * layout_len * d
    width = max(32, 4 * round((64 + (target - small) / per_unit) / 4))
    return PhraseEventModel(
        models.Model(
            arch, d, heads, width, swa_window=swa_window, qk_norm_ledger=qk_norm_ledger, **inputs
        ),
        window=window,
        hidden=hidden,
        c_max=c_max,
        use_event_gate=use_event_gate,
    )
