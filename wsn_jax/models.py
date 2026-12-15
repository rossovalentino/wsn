"""Functional JAX implementation of WSN, Hybrid (GGGH), and RoPE Transformer (TTTT)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp

from .gated_delta import gated_delta_net, rms_norm
from .ledger import ledger_attention, sliding_window_attention


def default_kv_heads(heads: int) -> int:
    if heads >= 8 and heads % 4 == 0:
        return heads // 4
    if heads % 2 == 0:
        return heads // 2
    return heads


def wsn_layout(repeats: int) -> str:
    if repeats <= 1:
        return "GGES"
    mid = repeats // 2
    return "".join("GGES" if i == mid else "GGWS" for i in range(repeats))


@dataclass(frozen=True)
class ModelConfig:
    layout: str
    d: int
    heads: int
    ff: int
    vocab: int = 256
    damp: float = 0.35
    dw: int = 32
    dt: int = 8
    chunk_size: int = 64
    rope_base: float = 10000.0
    swa_window: int = 8192
    kv_heads: int | None = None
    use_tiled_ledger: bool = True

    @property
    def dh(self) -> int:
        return self.d // self.heads

    @property
    def eff_kv_heads(self) -> int:
        return default_kv_heads(self.heads) if self.kv_heads is None else self.kv_heads


def _init_linear(key: jax.Array, out_dim: int, in_dim: int, std: float = 0.02) -> jax.Array:
    return jax.random.normal(key, (out_dim, in_dim), dtype=jnp.float32) * std


def init_model(key: jax.Array, cfg: ModelConfig) -> dict[str, Any]:
    """Initialize functional parameter PyTree matching PyTorch WSN architecture."""
    keys = iter(jax.random.split(key, 4 + 16 * len(cfg.layout)))
    out_std = 0.02 / math.sqrt(2 * len(cfg.layout))

    blocks = []
    for kind in cfg.layout:
        blk: dict[str, Any] = {
            "n1": jnp.ones((cfg.d,), dtype=jnp.float32),
            "n2": jnp.ones((cfg.d,), dtype=jnp.float32),
            "mlp": {
                "w12": _init_linear(next(keys), 2 * cfg.ff, cfg.d),
                "w3": _init_linear(next(keys), cfg.d, cfg.ff, std=out_std),
            },
        }
        if kind == "G":
            a_log = jnp.log(jax.random.uniform(next(keys), (cfg.heads,), minval=1.0, maxval=16.0))
            dt = jnp.exp(jax.random.uniform(next(keys), (cfg.heads,), minval=math.log(1e-3), maxval=math.log(1e-1)))
            dt_bias = dt + jnp.log(-jnp.expm1(-dt))
            conv_bound = 1.0 / math.sqrt(4.0)
            blk["mix"] = {
                "qkv": _init_linear(next(keys), 3 * cfg.d, cfg.d),
                "conv": jax.random.uniform(next(keys), (3 * cfg.d, 4), minval=-conv_bound, maxval=conv_bound),
                "ab_w": _init_linear(next(keys), 2 * cfg.heads, cfg.d),
                "ab_b": jnp.zeros((2 * cfg.heads,), dtype=jnp.float32),
                "a_log": a_log,
                "dt_bias": dt_bias,
                "gate": _init_linear(next(keys), cfg.d, cfg.d),
                "onorm": jnp.ones((cfg.dh,), dtype=jnp.float32),
                "out": _init_linear(next(keys), cfg.d, cfg.d, std=out_std),
            }
        elif kind in ("T", "H"):
            mix = {
                "qkv": _init_linear(next(keys), 3 * cfg.d, cfg.d),
                "out": _init_linear(next(keys), cfg.d, cfg.d, std=out_std),
            }
            if kind == "H":
                mix["gate"] = _init_linear(next(keys), cfg.d, cfg.d)
            blk["mix"] = mix
        elif kind == "S":
            kv_dim = cfg.eff_kv_heads * cfg.dh
            qkv_dim = cfg.d + 2 * kv_dim
            conv_prefix = jax.random.normal(next(keys), (qkv_dim, 3), dtype=jnp.float32) * 0.1
            conv_w = jnp.concatenate([conv_prefix, jnp.ones((qkv_dim, 1), dtype=jnp.float32)], axis=-1)
            blk["mix"] = {
                "qkv": _init_linear(next(keys), qkv_dim, cfg.d),
                "conv": conv_w,
                "gate": _init_linear(next(keys), cfg.d, cfg.d),
                "out": _init_linear(next(keys), cfg.d, cfg.d, std=out_std),
            }
        elif kind in ("E", "W"):
            conv_prefix = jax.random.normal(next(keys), (3 * cfg.d, 3), dtype=jnp.float32) * 0.1
            conv_w = jnp.concatenate([conv_prefix, jnp.ones((3 * cfg.d, 1), dtype=jnp.float32)], axis=-1)
            mix = {
                "qkv": _init_linear(next(keys), 3 * cfg.d, cfg.d),
                "conv": conv_w,
                "gate": _init_linear(next(keys), cfg.d, cfg.d),
                "out": _init_linear(next(keys), cfg.d, cfg.d, std=out_std),
                "wk": _init_linear(next(keys), cfg.heads * cfg.dw, cfg.d),
                "lam_w": _init_linear(next(keys), cfg.heads, cfg.d),
                "lam_b": jnp.full((cfg.heads,), 2.0, dtype=jnp.float32),
            }
            if kind == "E":
                ab_w = jax.random.normal(next(keys), (cfg.heads * 4 * cfg.dt, cfg.d), dtype=jnp.float32) * 0.02
                # Couple Householder pairs at init so T_0 = I.
                ab_r = ab_w.reshape(cfg.heads, 2, 2, cfg.dt, cfg.d)
                ab_r = ab_r.at[:, :, 1].set(ab_r[:, :, 0])
                mix.update(
                    {
                        "ab": ab_r.reshape(-1, cfg.d),
                        "tgate_w": _init_linear(next(keys), cfg.heads, cfg.d),
                        "tgate_b": jnp.zeros((cfg.heads,), dtype=jnp.float32),
                        "frame": jax.random.normal(next(keys), (cfg.heads, cfg.dt), dtype=jnp.float32) * 0.5,
                    }
                )
            blk["mix"] = mix
        else:
            raise ValueError(f"Unsupported block kind: {kind}")
        blocks.append(blk)

    return {
        "emb": jax.random.normal(next(keys), (cfg.vocab, cfg.d), dtype=jnp.float32) * 0.02,
        "blocks": blocks,
        "norm": jnp.ones((cfg.d,), dtype=jnp.float32),
    }


def count_params(params: dict[str, Any], include_embedding: bool = False) -> int:
    leaves = jax.tree_util.tree_leaves(params if include_embedding else {k: v for k, v in params.items() if k != "emb"})
    return int(sum(int(x.size) for x in leaves))


def _apply_rope(x: jax.Array, base: float = 10000.0) -> jax.Array:
    seq_len, dh = x.shape[2], x.shape[3]
    inv = 1.0 / (base ** (jnp.arange(0, dh, 2, dtype=jnp.float32) / dh))
    angles = jnp.outer(jnp.arange(seq_len, dtype=jnp.float32), inv)
    cos = jnp.cos(angles).astype(x.dtype)[None, None, :, :]
    sin = jnp.sin(angles).astype(x.dtype)[None, None, :, :]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = jnp.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return out.reshape(x.shape)


def _standard_attention(params: dict, x: jax.Array, heads: int, rope: bool, base: float) -> jax.Array:
    b, seq_len, d = x.shape
    dh = d // heads
    q, k, v = jnp.split(jnp.matmul(x, params["qkv"].T), 3, axis=-1)
    q = jnp.swapaxes(q.reshape(b, seq_len, heads, dh), 1, 2)
    k = jnp.swapaxes(k.reshape(b, seq_len, heads, dh), 1, 2)
    v = jnp.swapaxes(v.reshape(b, seq_len, heads, dh), 1, 2)
    if rope:
        q = _apply_rope(q, base=base)
        k = _apply_rope(k, base=base)
    scale = 1.0 / math.sqrt(dh)
    causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    scores = jnp.einsum("bhid,bhjd->bhij", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
    scores = jnp.where(causal, scores, -1e30)
    y = jnp.einsum("bhij,bhjd->bhid", jax.nn.softmax(scores, axis=-1), v.astype(jnp.float32)).astype(x.dtype)
    y = jnp.swapaxes(y, 1, 2).reshape(b, seq_len, d)
    if not rope:
        y = y * jax.nn.sigmoid(jnp.matmul(x, params["gate"].T))
    return jnp.matmul(y, params["out"].T)


def _swiglu(params: dict, x: jax.Array) -> jax.Array:
    a, b = jnp.split(jnp.matmul(x, params["w12"].T), 2, axis=-1)
    return jnp.matmul(jax.nn.silu(a) * b, params["w3"].T)


def forward_model(
    params: dict[str, Any],
    tokens: jax.Array,
    cfg: ModelConfig,
    compute_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Forward pass returning float32 logits (B, L, vocab)."""
    x = jnp.take(params["emb"], tokens, axis=0).astype(compute_dtype)
    events = x
    for kind, blk in zip(cfg.layout, params["blocks"]):
        h = rms_norm(x, blk["n1"])
        mix_p = jax.tree_util.tree_map(lambda arr: arr.astype(compute_dtype), blk["mix"])
        if kind == "G":
            # Keep recurrence gate parameters in float32.
            mix_p["ab_w"] = blk["mix"]["ab_w"]
            mix_p["ab_b"] = blk["mix"]["ab_b"]
            mix_p["a_log"] = blk["mix"]["a_log"]
            mix_p["dt_bias"] = blk["mix"]["dt_bias"]
            mix_p["onorm"] = blk["mix"]["onorm"]
            x = x + gated_delta_net(mix_p, h, cfg.heads, chunk_size=cfg.chunk_size)
        elif kind in ("T", "H"):
            x = x + _standard_attention(mix_p, h, cfg.heads, rope=(kind == "T"), base=cfg.rope_base)
        elif kind == "S":
            x = x + sliding_window_attention(mix_p, h, cfg.heads, cfg.eff_kv_heads, window=cfg.swa_window)
        elif kind in ("E", "W"):
            mix_p["lam_w"] = blk["mix"]["lam_w"]
            mix_p["lam_b"] = blk["mix"]["lam_b"]
            if kind == "E":
                mix_p["ab"] = blk["mix"]["ab"]
                mix_p["tgate_w"] = blk["mix"]["tgate_w"]
                mix_p["tgate_b"] = blk["mix"]["tgate_b"]
                if "frame" in blk["mix"]:
                    mix_p["frame"] = blk["mix"]["frame"]
            ev = events if kind == "E" else None
            x = x + ledger_attention(
                mix_p,
                h,
                cfg.heads,
                events=ev,
                overwrite_only=(kind == "W"),
                damp=cfg.damp,
                dw=cfg.dw,
                dt=cfg.dt,
                use_tiled=cfg.use_tiled_ledger,
            )
        mlp_p = jax.tree_util.tree_map(lambda arr: arr.astype(compute_dtype), blk["mlp"])
        x = x + _swiglu(mlp_p, rms_norm(x, blk["n2"]))

    h_out = rms_norm(x, params["norm"])
    return jnp.matmul(h_out.astype(jnp.float32), params["emb"].astype(jnp.float32).T)


def from_torch_state_dict(state_dict: dict[str, Any], cfg: ModelConfig) -> dict[str, Any]:
    """Convert a PyTorch WSN Model state_dict (numpy/torch tensors) into a JAX parameter PyTree."""
    def _arr(k: str) -> jax.Array:
        v = state_dict[k]
        if hasattr(v, "detach"):
            v = v.detach().cpu().float().numpy()
        return jnp.asarray(v, dtype=jnp.float32)

    blocks = []
    for i, kind in enumerate(cfg.layout):
        p = f"blocks.{i}"
        blk: dict[str, Any] = {
            "n1": _arr(f"{p}.n1.w"),
            "n2": _arr(f"{p}.n2.w"),
            "mlp": {
                "w12": _arr(f"{p}.mlp.w12.weight"),
                "w3": _arr(f"{p}.mlp.w3.weight"),
            },
        }
        if kind == "G":
            blk["mix"] = {
                "qkv": _arr(f"{p}.mix.qkv.weight"),
                "conv": _arr(f"{p}.mix.conv.weight").squeeze(1),
                "ab_w": _arr(f"{p}.mix.ab.weight"),
                "ab_b": _arr(f"{p}.mix.ab.bias"),
                "a_log": _arr(f"{p}.mix.A_log"),
                "dt_bias": _arr(f"{p}.mix.dt_bias"),
                "gate": _arr(f"{p}.mix.gate.weight"),
                "onorm": _arr(f"{p}.mix.onorm.w"),
                "out": _arr(f"{p}.mix.out.weight"),
            }
        elif kind in ("T", "H"):
            mix = {
                "qkv": _arr(f"{p}.mix.qkv.weight"),
                "out": _arr(f"{p}.mix.out.weight"),
            }
            if kind == "H":
                mix["gate"] = _arr(f"{p}.mix.gate.weight")
            blk["mix"] = mix
        elif kind == "S":
            blk["mix"] = {
                "qkv": _arr(f"{p}.mix.qkv.weight"),
                "conv": _arr(f"{p}.mix.conv.weight").squeeze(1),
                "gate": _arr(f"{p}.mix.gate.weight"),
                "out": _arr(f"{p}.mix.out.weight"),
            }
        elif kind in ("E", "W"):
            mix = {
                "qkv": _arr(f"{p}.mix.qkv.weight"),
                "conv": _arr(f"{p}.mix.conv.weight").squeeze(1),
                "gate": _arr(f"{p}.mix.gate.weight"),
                "out": _arr(f"{p}.mix.out.weight"),
                "wk": _arr(f"{p}.mix.wk.weight"),
                "lam_w": _arr(f"{p}.mix.lam.weight"),
                "lam_b": _arr(f"{p}.mix.lam.bias"),
            }
            if kind == "E":
                ab_key = f"{p}.mix.ab.projection.weight" if f"{p}.mix.ab.projection.weight" in state_dict else f"{p}.mix.ab.weight"
                mix.update(
                    {
                        "ab": _arr(ab_key),
                        "tgate_w": _arr(f"{p}.mix.tgate.weight"),
                        "tgate_b": _arr(f"{p}.mix.tgate.bias"),
                    }
                )
                if f"{p}.mix.frame" in state_dict:
                    mix["frame"] = _arr(f"{p}.mix.frame")
            blk["mix"] = mix
        blocks.append(blk)

    return {
        "emb": _arr("emb.weight"),
        "blocks": blocks,
        "norm": _arr("norm.w"),
    }
