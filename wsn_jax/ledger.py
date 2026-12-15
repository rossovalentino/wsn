"""Coupled-overwrite SO(8) Ledger Attention in JAX."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .gated_delta import causal_depthwise_conv4


def ledger_l2n(x: jax.Array, eps: float = 1e-12) -> jax.Array:
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + eps)


def householder_pairs(a: jax.Array, b: jax.Array) -> jax.Array:
    """Build T = prod_p (I - 2 a_p a_p^T)(I - 2 b_p b_p^T) in SO(d).

    a, b: (..., m, d) unit vectors.
    """
    *lead, m, d = a.shape
    t_mat = jnp.broadcast_to(jnp.eye(d, dtype=a.dtype), (*lead, d, d))
    for p in range(m):
        for u in (a[..., p, :], b[..., p, :]):
            proj = jnp.einsum("...ij,...j->...i", t_mat, u)
            t_mat = t_mat - 2.0 * proj[..., :, None] * u[..., None, :]
    return t_mat


def prefix_product_so8(t_mats: jax.Array) -> jax.Array:
    """Inclusive left-prefix product P_i = T_i @ ... @ T_0 via associative scan.

    t_mats: (B, H, L, d, d).
    """
    return jax.lax.associative_scan(lambda prev, cur: jnp.matmul(cur, prev), t_mats, axis=2)


def coupled_survival_bias(w: jax.Array, logits: jax.Array, power: int = 4) -> jax.Array:
    """Exact dense Coupled^p survival log-bias matrix (B, H, L, L)."""
    sim = jnp.clip(jnp.einsum("bhid,bhjd->bhij", w, w), 0.0, 1.0) ** power
    alpha = jax.nn.sigmoid(logits)[..., :, None]
    u = jnp.clip(alpha * sim, max=1.0 - 1e-6)
    seq_len = w.shape[2]
    strict = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_), k=-1)
    log_decay = jnp.where(strict, jnp.log1p(-u), 0.0)
    return jnp.cumsum(log_decay, axis=-2) + jax.nn.log_sigmoid(logits)[..., None, :]


def flash_ledger_xla(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    w: jax.Array,
    logits: jax.Array,
    block_q: int = 128,
    block_k: int = 128,
    power: int = 4,
) -> jax.Array:
    """Memory-efficient block-tiled Coupled^p Ledger attention in pure XLA.

    Uses a 2-pass block-prefix survival scan + rematerialized online softmax so
    peak memory is O(B * H * L * (L/block_q + D)) rather than O(B * H * L^2).
    """
    b, h, seq_len, dh = q.shape
    dv = v.shape[-1]
    dw = w.shape[-1]
    scale = 1.0 / math.sqrt(dh)

    # For short sequences, dense XLA fusion is faster than tiling overhead.
    if seq_len <= block_q:
        bias = coupled_survival_bias(w.astype(jnp.float32), logits.astype(jnp.float32), power=power)
        causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
        scores = jnp.einsum("bhid,bhjd->bhij", q.astype(jnp.float32), k.astype(jnp.float32)) * scale + bias
        scores = jnp.where(causal, scores, -1e30)
        probs = jax.nn.softmax(scores, axis=-1)
        return jnp.einsum("bhij,bhjd->bhid", probs, v.astype(jnp.float32)).astype(q.dtype)

    pad = (-seq_len) % block_q
    if pad:
        q_p = jnp.pad(q, ((0, 0), (0, 0), (0, pad), (0, 0)))
        k_p = jnp.pad(k, ((0, 0), (0, 0), (0, pad), (0, 0)))
        v_p = jnp.pad(v, ((0, 0), (0, 0), (0, pad), (0, 0)))
        w_p = jnp.pad(w, ((0, 0), (0, 0), (0, pad), (0, 0)))
        l_p = jnp.pad(logits, ((0, 0), (0, 0), (0, pad)), constant_values=-1e9)
    else:
        q_p, k_p, v_p, w_p, l_p = q, k, v, w, logits

    l_pad = seq_len + pad
    nq = l_pad // block_q
    nk = l_pad // block_k
    assert l_pad % block_k == 0

    w_f = w_p.astype(jnp.float32)
    l_f = l_p.astype(jnp.float32)
    alpha = jax.nn.sigmoid(l_f)
    log_sig = jax.nn.log_sigmoid(l_f)

    # Pass 1: block-level survival sums per query block r, shape (B, H, nq, l_pad)
    w_qblk = w_f.reshape(b, h, nq, block_q, dw)
    a_qblk = alpha.reshape(b, h, nq, block_q)
    pos_all = jnp.arange(l_pad)

    def _block_decay_row(r):
        wq_r = w_qblk[:, :, r]
        al_r = a_qblk[:, :, r]
        gi = r * block_q + jnp.arange(block_q)[:, None]
        valid = (gi > pos_all[None, :]) & (gi < seq_len) & (pos_all[None, :] < seq_len)
        sim = jnp.clip(jnp.einsum("bhid,bhjd->bhij", wq_r, w_f), 0.0, 1.0) ** power
        u = jnp.clip(al_r[..., :, None] * sim, max=1.0 - 1e-6)
        ld = jnp.where(valid, jnp.log1p(-u), 0.0)
        return jnp.sum(ld, axis=-2)

    block_sum = jax.vmap(_block_decay_row)(jnp.arange(nq))
    block_sum = jnp.moveaxis(block_sum, 0, 2)
    block_cum = jnp.concatenate(
        [jnp.zeros((b, h, 1, l_pad), dtype=jnp.float32), jnp.cumsum(block_sum[:, :, :-1, :], axis=2)],
        axis=2,
    )

    q_blk = q_p.reshape(b, h, nq, block_q, dh)
    k_blk = k_p.reshape(b, h, nk, block_k, dh)
    v_blk = v_p.reshape(b, h, nk, block_k, dv)
    wk_blk = w_f.reshape(b, h, nk, block_k, dw)
    ls_blk = log_sig.reshape(b, h, nk, block_k)
    bc_blk = block_cum.reshape(b, h, nq, nk, block_k)

    # Pass 2: online softmax over key blocks with rematerialized inner scan
    @jax.checkpoint
    def _attend_query_block(r):
        qr = q_blk[:, :, r].astype(jnp.float32)
        wqr = w_qblk[:, :, r]
        alr = a_qblk[:, :, r]
        gi = r * block_q + jnp.arange(block_q)[:, None]

        def _kv_step(carry, c):
            m_prev, l_prev, o_prev = carry
            kc = k_blk[:, :, c].astype(jnp.float32)
            vc = v_blk[:, :, c].astype(jnp.float32)
            wkc = wk_blk[:, :, c]
            lsc = ls_blk[:, :, c]
            bcc = bc_blk[:, :, r, c]

            gj = c * block_k + jnp.arange(block_k)[None, :]
            strict = (gi > gj) & (gi < seq_len) & (gj < seq_len)
            causal = (gi >= gj) & (gi < seq_len) & (gj < seq_len)

            sim = jnp.clip(jnp.einsum("bhid,bhjd->bhij", wqr, wkc), 0.0, 1.0) ** power
            u = jnp.clip(alr[..., :, None] * sim, max=1.0 - 1e-6)
            ld = jnp.where(strict, jnp.log1p(-u), 0.0)
            bias = bcc[..., None, :] + lsc[..., None, :] + jnp.cumsum(ld, axis=-2)

            qk = jnp.einsum("bhid,bhjd->bhij", qr, kc) * scale + bias
            qk = jnp.where(causal, qk, -1e30)

            tile_m = jnp.max(qk, axis=-1)
            m_new = jnp.maximum(m_prev, tile_m)
            e_old = jnp.exp(jnp.where(m_prev > -1e29, m_prev - m_new, -1e30))
            p = jnp.where(causal, jnp.exp(qk - m_new[..., None]), 0.0)
            l_new = l_prev * e_old + jnp.sum(p, axis=-1)
            o_new = o_prev * e_old[..., None] + jnp.einsum("bhij,bhjd->bhid", p, vc)
            return (m_new, l_new, o_new), None

        init = (
            jnp.full((b, h, block_q), -1e30, dtype=jnp.float32),
            jnp.zeros((b, h, block_q), dtype=jnp.float32),
            jnp.zeros((b, h, block_q, dv), dtype=jnp.float32),
        )
        (_, l_fin, o_fin), _ = jax.lax.scan(_kv_step, init, jnp.arange(nk))
        return o_fin / jnp.maximum(l_fin[..., None], 1e-30)

    out = jax.vmap(_attend_query_block)(jnp.arange(nq))
    out = jnp.moveaxis(out, 0, 2).reshape(b, h, l_pad, dv)[:, :, :seq_len, :]
    return out.astype(q.dtype)


def sliding_window_attention(
    params: dict,
    x: jax.Array,
    heads: int,
    kv_heads: int,
    window: int = 8192,
) -> jax.Array:
    """Forward pass of causal Sliding-Window (or global) Conv-NoPE GQA Attention ('S')."""
    b, seq_len, d = x.shape
    dh = d // heads
    kv_dim = kv_heads * dh

    z = causal_depthwise_conv4(jnp.matmul(x, params["qkv"].T), params["conv"])
    q_raw = z[..., :d]
    k_raw = z[..., d : d + kv_dim]
    v_raw = z[..., d + kv_dim :]
    q = jnp.swapaxes(q_raw.reshape(b, seq_len, heads, dh), 1, 2)
    k = jnp.swapaxes(k_raw.reshape(b, seq_len, kv_heads, dh), 1, 2)
    v = jnp.swapaxes(v_raw.reshape(b, seq_len, kv_heads, dh), 1, 2)
    if kv_heads != heads:
        rep = heads // kv_heads
        k = jnp.repeat(k, rep, axis=1)
        v = jnp.repeat(v, rep, axis=1)

    scale = 1.0 / math.sqrt(dh)
    idx = jnp.arange(seq_len)
    diff = idx[:, None] - idx[None, :]
    mask = (diff >= 0) & (diff < window)
    scores = jnp.einsum("bhid,bhjd->bhij", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
    scores = jnp.where(mask, scores, -1e30)
    y = jnp.einsum("bhij,bhjd->bhid", jax.nn.softmax(scores, axis=-1), v.astype(jnp.float32)).astype(x.dtype)
    y = jnp.swapaxes(y, 1, 2).reshape(b, seq_len, d)
    gate = jax.nn.sigmoid(jnp.matmul(x, params["gate"].T))
    return jnp.matmul(y * gate, params["out"].T)


def ledger_attention(
    params: dict,
    x: jax.Array,
    heads: int,
    events: jax.Array | None = None,
    overwrite_only: bool = False,
    damp: float = 0.35,
    dw: int = 32,
    dt: int = 8,
    use_tiled: bool = True,
) -> jax.Array:
    """Forward pass of LedgerAttention ('E' or 'W')."""
    b, seq_len, d = x.shape
    dh = d // heads

    z = causal_depthwise_conv4(jnp.matmul(x, params["qkv"].T), params["conv"])
    q, k, v = jnp.split(z, 3, axis=-1)
    q = jnp.swapaxes(q.reshape(b, seq_len, heads, dh), 1, 2)
    k = jnp.swapaxes(k.reshape(b, seq_len, heads, dh), 1, 2)
    v = jnp.swapaxes(v.reshape(b, seq_len, heads, dh), 1, 2)

    w = jnp.matmul(x, params["wk"].T).reshape(b, seq_len, heads, dw)
    w = ledger_l2n(jnp.swapaxes(w, 1, 2).astype(jnp.float32))
    logits = jnp.swapaxes(
        jnp.matmul(x.astype(jnp.float32), params["lam_w"].astype(jnp.float32).T) + params["lam_b"].astype(jnp.float32),
        1,
        2,
    )

    if overwrite_only:
        if use_tiled:
            y = flash_ledger_xla(q, k, v, w, logits)
        else:
            bias = coupled_survival_bias(w, logits, power=4)
            causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
            scores = jnp.einsum("bhid,bhjd->bhij", q.astype(jnp.float32), k.astype(jnp.float32)) * (1.0 / math.sqrt(dh)) + bias
            scores = jnp.where(causal, scores, -1e30)
            y = jnp.einsum("bhij,bhjd->bhid", jax.nn.softmax(scores, axis=-1), v.astype(jnp.float32)).astype(x.dtype)
    else:
        ev_in = (x if events is None else events).astype(jnp.float32)
        ab_raw = jnp.matmul(ev_in, params["ab"].astype(jnp.float32).T)
        if damp < 1.0:
            ab_r = ab_raw.reshape(b, seq_len, heads, 2, 2, dt)
            a_v, b_v = ab_r[..., 0, :], ab_r[..., 1, :]
            b_eff = a_v + damp * (b_v - a_v)
            ab_raw = jnp.stack([a_v, b_eff], axis=-2).reshape(b, seq_len, -1)

        normals = ledger_l2n(jnp.swapaxes(ab_raw.reshape(b, seq_len, heads, 2, 2, dt), 1, 2))
        t_mats = householder_pairs(normals[..., 0, :], normals[..., 1, :])
        p_frames = prefix_product_so8(t_mats)

        local = jnp.einsum("bhlji,bhlj->bhli", p_frames, v[..., :dt].astype(jnp.float32))
        values = jnp.concatenate([local.astype(v.dtype), v[..., dt:], v[..., :dt]], axis=-1)

        if use_tiled:
            y_all = flash_ledger_xla(q, k, values, w, logits)
        else:
            bias = coupled_survival_bias(w, logits, power=4)
            causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
            scores = jnp.einsum("bhid,bhjd->bhij", q.astype(jnp.float32), k.astype(jnp.float32)) * (1.0 / math.sqrt(dh)) + bias
            scores = jnp.where(causal, scores, -1e30)
            y_all = jnp.einsum("bhij,bhjd->bhid", jax.nn.softmax(scores, axis=-1), values.astype(jnp.float32)).astype(x.dtype)

        rot_in = y_all[..., :dt].astype(jnp.float32)
        if params.get("frame") is not None:
            rot_in = rot_in + params["frame"][None, :, None, :].astype(jnp.float32)
        rotated = jnp.einsum("bhlij,bhlj->bhli", p_frames, rot_in)
        tgate = jax.nn.sigmoid(
            jnp.matmul(x.astype(jnp.float32), params["tgate_w"].astype(jnp.float32).T) + params["tgate_b"].astype(jnp.float32)
        )
        tgate = jnp.swapaxes(tgate, 1, 2)[..., None]
        read = y_all[..., dh:].astype(jnp.float32) + tgate * (rotated - y_all[..., dh:].astype(jnp.float32))
        y = jnp.concatenate([read.astype(x.dtype), y_all[..., dt:dh]], axis=-1)

    y = jnp.swapaxes(y, 1, 2).reshape(b, seq_len, d)
    gate = jax.nn.sigmoid(jnp.matmul(x, params["gate"].T))
    return jnp.matmul(y * gate, params["out"].T)
