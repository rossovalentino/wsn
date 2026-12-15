"""WSN, Hybrid, GatedDeltaNet, and RoPE Transformer blocks and model builder."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ledger import LedgerAttention


def l2n(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def default_kv_heads(heads: int) -> int:
    """Return GQA KV-head count dividing heads (4:1 for H >= 8 and 4 | H, else 2:1 if even, else 1:1)."""
    if heads >= 8 and heads % 4 == 0:
        return heads // 4
    if heads % 2 == 0:
        return heads // 2
    return heads


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.w, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(a) * b)


def delta_rule_chunked(q, k, v, beta, log_alpha, C: int = 64, S0=None):
    """Chunkwise WY gated delta rule. Pads the final chunk with identity updates."""
    b, h, seq_len, dk = q.shape
    dv = v.shape[-1]
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v, beta, log_alpha = (t.to(dtype) for t in (q, k, v, beta, log_alpha))
    pad = (-seq_len) % C
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))
        log_alpha = F.pad(log_alpha, (0, pad))
    n_chunks = (seq_len + pad) // C
    q = q.view(b, h, n_chunks, C, dk)
    k = k.view(b, h, n_chunks, C, dk)
    v = v.view(b, h, n_chunks, C, dv)
    beta = beta.view(b, h, n_chunks, C)
    g = log_alpha.view(b, h, n_chunks, C).cumsum(-1)
    idx = torch.arange(C, device=q.device)
    incl = idx[:, None] >= idx[None, :]
    strict = idx[:, None] > idx[None, :]
    diff = g[..., :, None] - g[..., None, :]
    dec_incl = torch.exp(diff.masked_fill(~incl, float("-inf")))
    dec_strict = dec_incl.masked_fill(~strict, 0.0)
    a_mat = torch.eye(C, device=q.device, dtype=dtype) + beta[..., :, None] * (k @ k.transpose(-1, -2)) * dec_strict
    eg = torch.exp(g)
    rhs = torch.cat([beta[..., None] * v, (beta * eg)[..., None] * k], dim=-1)
    sol = torch.linalg.solve_triangular(a_mat, rhs, upper=False, unitriangular=True)
    ut, w = sol[..., :dv], sol[..., dv:]
    glast = g[..., -1]
    kdec = k * torch.exp(glast[..., None] - g)[..., None]
    state = q.new_zeros(b, h, dk, dv) if S0 is None else S0.to(dtype)
    outputs = []
    for n in range(n_chunks):
        u = ut[:, :, n] - w[:, :, n] @ state
        qn, kn = q[:, :, n], k[:, :, n]
        local = (qn @ kn.transpose(-1, -2)) * dec_incl[:, :, n]
        outputs.append(eg[:, :, n, :, None] * (qn @ state) + local @ u)
        state = glast[:, :, n, None, None].exp() * state + kdec[:, :, n].transpose(-1, -2) @ u
    return torch.stack(outputs, 2).reshape(b, h, n_chunks * C, dv)[:, :, :seq_len], state


class GatedDeltaNet(nn.Module):
    def __init__(self, d: int, n_heads: int, conv: int = 4, chunk: int = 64):
        super().__init__()
        self.H, self.dh, self.chunk = n_heads, d // n_heads, chunk
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(3 * d, 3 * d, conv, groups=3 * d, padding=conv - 1, bias=False)
        self.ab = nn.Linear(d, 2 * n_heads, bias=True)
        self.A_log = nn.Parameter(torch.empty(n_heads).uniform_(1, 16).log())
        dt = torch.exp(torch.empty(n_heads).uniform_(math.log(1e-3), math.log(1e-1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.gate = nn.Linear(d, d, bias=False)
        self.onorm = RMSNorm(self.dh)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        heads, dh = self.H, self.dh
        qkv = self.conv(self.qkv(x).transpose(1, 2))[..., :seq_len]
        qkv = F.silu(qkv).transpose(1, 2)
        q, k, v = (t.reshape(b, seq_len, heads, dh).transpose(1, 2) for t in qkv.chunk(3, -1))
        q, k = l2n(q.float()), l2n(k.float())
        bl, al = self.ab(x).float().chunk(2, -1)
        beta = torch.sigmoid(bl) * 2.0
        log_alpha = -self.A_log.exp() * F.softplus(al + self.dt_bias)
        o, _ = delta_rule_chunked(
            q, k, v, beta.transpose(1, 2), log_alpha.transpose(1, 2), self.chunk
        )
        o = self.onorm(o.transpose(1, 2).to(x.dtype))
        o = o * F.silu(self.gate(x)).view(b, seq_len, heads, dh)
        return self.out(o.reshape(b, seq_len, d))


class Rope(nn.Module):
    def __init__(self, dh: int, max_len: int = 8192, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / base ** (torch.arange(0, dh, 2).float() / dh)
        t = torch.arange(max_len).float()
        f = torch.outer(t, inv)
        self.register_buffer("cos", f.cos(), persistent=False)
        self.register_buffer("sin", f.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[2]
        c, s = self.cos[:seq_len].to(x.dtype), self.sin[:seq_len].to(x.dtype)
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class StandardAttention(nn.Module):
    def __init__(self, d: int, heads: int, rope: bool):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.rope = Rope(d // heads) if rope else None
        self.gate = None if rope else nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        q, k, v = (
            t.reshape(b, seq_len, self.heads, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, -1)
        )
        if self.rope is not None:
            q, k = self.rope(q), self.rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, seq_len, d)
        if self.gate is not None:
            y = y * self.gate(x).sigmoid()
        return self.out(y)


class SlidingWindowAttention(nn.Module):
    """Causal Sliding-Window (or global) Conv-NoPE attention with GQA and optional QK-RMSNorm."""

    def __init__(self, d: int, heads: int, window: int = 8192, kv_heads: int | None = None, qk_norm: bool = False):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.kv_heads = default_kv_heads(heads) if kv_heads is None else kv_heads
        if heads % self.kv_heads != 0:
            raise ValueError(f"heads ({heads}) must be divisible by kv_heads ({self.kv_heads})")
        self.window = int(window)
        self.kv_dim = self.kv_heads * self.dh
        self.qkv_dim = d + 2 * self.kv_dim
        self.qkv = nn.Linear(d, self.qkv_dim, bias=False)
        self.conv = nn.Conv1d(self.qkv_dim, self.qkv_dim, 4, padding=3, groups=self.qkv_dim, bias=False)
        self.q_norm = RMSNorm(self.dh) if qk_norm else None
        self.k_norm = RMSNorm(self.dh) if qk_norm else None
        self.gate = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    @torch.no_grad()
    def init_special(self):
        self.conv.weight[:, 0, -1].fill_(1)
        self.conv.weight[:, 0, :-1].normal_(0, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        z = self.conv(self.qkv(x).transpose(1, 2))[..., :seq_len].transpose(1, 2)
        q_raw, k_raw, v_raw = z.split([d, self.kv_dim, self.kv_dim], dim=-1)
        q = q_raw.reshape(b, seq_len, self.heads, self.dh).transpose(1, 2)
        k = k_raw.reshape(b, seq_len, self.kv_heads, self.dh).transpose(1, 2)
        v = v_raw.reshape(b, seq_len, self.kv_heads, self.dh).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        if seq_len <= self.window:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.kv_heads != self.heads))
        else:
            idx = torch.arange(seq_len, device=x.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff < self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=(self.kv_heads != self.heads))
        y = y.transpose(1, 2).reshape(b, seq_len, d)
        return self.out(y * self.gate(x).sigmoid())


# Block codes:
#   G = GatedDeltaNet
#   E = Coupled^4 Overwrite + SO(8) LedgerAttention (raw input events)
#   D = Coupled^4 Overwrite + SO(8) LedgerAttention (continuous delta events)
#   W = Coupled^4 Overwrite-Only LedgerAttention (no SO(8) transport)
#   S = Sliding-Window (or global) Conv-NoPE GQA Attention
#   H = Plain NoPE Attention (Hybrid GGGH)
#   T = RoPE Attention (Transformer TTTT)
VALID_BLOCKS = set("GEDWSHT")

LAYOUTS = {
    "wsn": "GGES",
    "delta": "GGDS",
    "hybrid": "GGGH",
    "transformer": "TTTT",
    "gdn": "GGGG",
}


def wsn_layout(repeats: int) -> str:
    """Multi-macro WSN layout: GGWS across outer macros with a middle GGES transport macro."""
    if repeats <= 1:
        return "GGES"
    mid = repeats // 2
    return "".join("GGES" if i == mid else "GGWS" for i in range(repeats))


class Block(nn.Module):
    def __init__(
        self,
        kind: str,
        d: int,
        heads: int,
        ff: int,
        *,
        swa_window: int = 8192,
        qk_norm_ledger: bool = False,
    ):
        super().__init__()
        self.kind = kind
        self.source = {"E": "inputs", "D": "changes"}.get(kind)
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.mlp = SwiGLU(d, ff)
        if kind == "G":
            self.mix = GatedDeltaNet(d, heads)
        elif kind in ("T", "H"):
            self.mix = StandardAttention(d, heads, rope=(kind == "T"))
        elif kind == "S":
            self.mix = SlidingWindowAttention(d, heads, window=swa_window)
        elif kind in ("E", "D", "W"):
            self.mix = LedgerAttention(
                d,
                heads,
                overwrite_only=(kind == "W"),
                qk_norm=qk_norm_ledger,
            )
        else:
            raise ValueError(f"Unknown block kind: {kind!r}")

    def forward(self, x: torch.Tensor, sources: dict) -> torch.Tensor:
        h = self.n1(x)
        if self.source:
            x = x + self.mix(h, events=sources[self.source])
        else:
            x = x + self.mix(h)
        return x + self.mlp(self.n2(x))


class Model(nn.Module):
    def __init__(
        self,
        arch: str,
        d: int,
        heads: int,
        ff: int,
        vocab=None,
        cont_dim=None,
        *,
        swa_window: int = 8192,
        qk_norm_ledger: bool = False,
    ):
        super().__init__()
        if (vocab is None) == (cont_dim is None):
            raise ValueError("Specify exactly one of vocab or cont_dim")
        if d % heads or d // heads < 8 or (d // heads) % 2:
            raise ValueError("Expected even head width >= 8")
        layout = LAYOUTS.get(arch, arch)
        if not layout or any(k not in VALID_BLOCKS for k in layout):
            raise ValueError(f"Invalid architecture or layout: {arch!r}")
        self.arch, self.layout, self.ff, self.d = arch, layout, ff, d
        self.swa_window = int(swa_window)
        self.qk_norm_ledger = bool(qk_norm_ledger)
        self.blocks = nn.ModuleList(
            Block(k, d, heads, ff, swa_window=swa_window, qk_norm_ledger=qk_norm_ledger) for k in layout
        )
        self.norm = RMSNorm(d)
        if vocab:
            self.emb = nn.Embedding(vocab, d)
        else:
            self.cin = nn.Linear(cont_dim, d)
            self.cout = nn.Linear(d, cont_dim)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            if isinstance(block.mix, (LedgerAttention, SlidingWindowAttention)):
                block.mix.init_special()
            for proj in (block.mix.out, block.mlp.w3):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * len(self.blocks)))

    def forward(self, tokens=None, cont=None, *, return_hidden: bool = False, grad_ckpt: bool = False) -> dict:
        x = self.emb(tokens) if tokens is not None else self.cin(cont)
        sources = {"inputs": x, "changes": x}
        if tokens is None and any(b.source == "changes" for b in self.blocks):
            sources["changes"] = self.cin(cont - torch.cat([cont[:, :1], cont[:, :-1]], 1))
        if grad_ckpt and self.training:
            from torch.utils.checkpoint import checkpoint

            src_in, src_ch = sources["inputs"], sources["changes"]
            for block in self.blocks:
                def _run(h_in, s_in, s_ch, blk=block):
                    return blk(h_in, {"inputs": s_in, "changes": s_ch})

                x = checkpoint(_run, x, src_in, src_ch, use_reentrant=False)
        else:
            for block in self.blocks:
                x = block(x, sources)
        h = self.norm(x)
        if return_hidden:
            return {"hidden": h}
        if tokens is not None:
            return {"logits": F.linear(h, self.emb.weight)}
        return {"cont": self.cout(h)}


def count_params(model: nn.Module) -> int:
    return sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith(("emb.", "cin.", "cout.", "base.emb.", "base.cin.", "base.cout."))
    )


def build(
    arch: str,
    d: int,
    heads: int,
    target: int,
    *,
    swa_window: int = 8192,
    qk_norm_ledger: bool = False,
    **inputs,
) -> Model:
    """Build a Model with non-embedding parameters matched to target."""
    layout = LAYOUTS.get(arch, arch)
    with torch.random.fork_rng(devices=[]):
        small = count_params(
            Model(arch, d, heads, 64, swa_window=swa_window, qk_norm_ledger=qk_norm_ledger, **inputs)
        )
    per_unit = 3 * len(layout) * d
    width = max(32, 4 * round((64 + (target - small) / per_unit) / 4))
    return Model(arch, d, heads, width, swa_window=swa_window, qk_norm_ledger=qk_norm_ledger, **inputs)
