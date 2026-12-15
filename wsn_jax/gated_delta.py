"""Chunkwise WY Gated DeltaNet in JAX for TPU/XLA execution."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular


def l2_norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + eps)


def causal_depthwise_conv4(x: jax.Array, weight: jax.Array) -> jax.Array:
    """Channels-last causal depthwise conv1d with kernel size 4.

    x: (B, L, C), weight: (C, 4) ordered oldest-to-newest.
    """
    b, seq_len, c = x.shape
    padded = jnp.pad(x, ((0, 0), (3, 0), (0, 0)))
    w = weight.astype(x.dtype)
    return (
        padded[:, 0:seq_len, :] * w[:, 0]
        + padded[:, 1 : seq_len + 1, :] * w[:, 1]
        + padded[:, 2 : seq_len + 2, :] * w[:, 2]
        + padded[:, 3 : seq_len + 3, :] * w[:, 3]
    )


def delta_rule_chunked(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta: jax.Array,
    log_alpha: jax.Array,
    chunk_size: int = 64,
    s0: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Chunk-parallel WY gated delta recurrence.

    q, k: (B, H, L, dk), v: (B, H, L, dv), beta, log_alpha: (B, H, L).
    Accumulates state in float32 while keeping MXU matmuls XLA-fused.
    """
    b, h, seq_len, dk = q.shape
    dv = v.shape[-1]
    q = q.astype(jnp.float32)
    k = k.astype(jnp.float32)
    v = v.astype(jnp.float32)
    beta = beta.astype(jnp.float32)
    log_alpha = log_alpha.astype(jnp.float32)

    pad = (-seq_len) % chunk_size
    if pad:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, pad), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, 0), (0, pad), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, 0), (0, pad), (0, 0)))
        beta = jnp.pad(beta, ((0, 0), (0, 0), (0, pad)))
        log_alpha = jnp.pad(log_alpha, ((0, 0), (0, 0), (0, pad)))

    n_chunks = (seq_len + pad) // chunk_size
    q_c = q.reshape(b, h, n_chunks, chunk_size, dk)
    k_c = k.reshape(b, h, n_chunks, chunk_size, dk)
    v_c = v.reshape(b, h, n_chunks, chunk_size, dv)
    beta_c = beta.reshape(b, h, n_chunks, chunk_size)
    g_c = jnp.cumsum(log_alpha.reshape(b, h, n_chunks, chunk_size), axis=-1)

    idx = jnp.arange(chunk_size)
    incl = idx[:, None] >= idx[None, :]
    strict = idx[:, None] > idx[None, :]

    diff = g_c[..., :, None] - g_c[..., None, :]
    dec_incl = jnp.where(incl, jnp.exp(jnp.where(incl, diff, -1e30)), 0.0)
    dec_strict = jnp.where(strict, dec_incl, 0.0)

    kk = jnp.einsum("bhnid,bhnjd->bhnij", k_c, k_c)
    eye = jnp.eye(chunk_size, dtype=jnp.float32)
    a_mat = eye + beta_c[..., :, None] * kk * dec_strict

    eg = jnp.exp(g_c)
    rhs = jnp.concatenate(
        [beta_c[..., None] * v_c, (beta_c * eg)[..., None] * k_c],
        axis=-1,
    )
    sol = solve_triangular(a_mat, rhs, lower=True, unit_diagonal=True)
    ut = sol[..., :dv]
    w_mat = sol[..., dv:]

    g_last = g_c[..., -1]
    k_dec = k_c * jnp.exp(g_last[..., None] - g_c)[..., None]
    local_qk = jnp.einsum("bhnid,bhnjd->bhnij", q_c, k_c) * dec_incl

    init_s = jnp.zeros((b, h, dk, dv), dtype=jnp.float32) if s0 is None else s0.astype(jnp.float32)

    xs = (
        jnp.moveaxis(q_c, 2, 0),
        jnp.moveaxis(ut, 2, 0),
        jnp.moveaxis(w_mat, 2, 0),
        jnp.moveaxis(k_dec, 2, 0),
        jnp.moveaxis(eg, 2, 0),
        jnp.moveaxis(g_last, 2, 0),
        jnp.moveaxis(local_qk, 2, 0),
    )

    def _chunk_step(state, chunk):
        qn, utn, wn, kdn, egn, gln, lqk = chunk
        u = utn - jnp.matmul(wn, state)
        out = egn[..., :, None] * jnp.matmul(qn, state) + jnp.matmul(lqk, u)
        next_state = (
            jnp.exp(gln)[..., None, None] * state
            + jnp.matmul(jnp.swapaxes(kdn, -1, -2), u)
        )
        return next_state, out

    final_s, outs = jax.lax.scan(_chunk_step, init_s, xs)
    outs = jnp.moveaxis(outs, 0, 2).reshape(b, h, n_chunks * chunk_size, dv)[:, :, :seq_len, :]
    return outs, final_s


def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    x_f = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + eps)
    return (x_f * rstd * weight.astype(jnp.float32)).astype(x.dtype)


def gated_delta_net(params: dict, x: jax.Array, heads: int, chunk_size: int = 64) -> jax.Array:
    """Forward pass of a single GatedDeltaNet mixer block."""
    b, seq_len, d = x.shape
    dh = d // heads

    qkv = jnp.matmul(x, params["qkv"].T)
    qkv = jax.nn.silu(causal_depthwise_conv4(qkv, params["conv"]))
    q, k, v = jnp.split(qkv, 3, axis=-1)
    q = jnp.swapaxes(q.reshape(b, seq_len, heads, dh), 1, 2)
    k = jnp.swapaxes(k.reshape(b, seq_len, heads, dh), 1, 2)
    v = jnp.swapaxes(v.reshape(b, seq_len, heads, dh), 1, 2)

    q = l2_norm(q.astype(jnp.float32))
    k = l2_norm(k.astype(jnp.float32))

    ab = jnp.matmul(x.astype(jnp.float32), params["ab_w"].astype(jnp.float32).T) + params["ab_b"].astype(jnp.float32)
    bl, al = jnp.split(ab, 2, axis=-1)
    beta = jax.nn.sigmoid(bl) * 2.0
    log_alpha = -jnp.exp(params["a_log"].astype(jnp.float32)) * jax.nn.softplus(
        al + params["dt_bias"].astype(jnp.float32)
    )

    out, _ = delta_rule_chunked(
        q,
        k,
        v,
        jnp.swapaxes(beta, 1, 2),
        jnp.swapaxes(log_alpha, 1, 2),
        chunk_size=chunk_size,
    )
    out = rms_norm(jnp.swapaxes(out, 1, 2).astype(x.dtype), params["onorm"])
    gate = jax.nn.silu(jnp.matmul(x, params["gate"].T)).reshape(b, seq_len, heads, dh)
    out = (out * gate).reshape(b, seq_len, d)
    return jnp.matmul(out, params["out"].T)
