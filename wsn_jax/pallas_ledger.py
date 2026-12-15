"""Experimental forward-only TPU Pallas kernel for Coupled^4 FlashLedger with XLA fallback.

On Cloud TPU (v4/v5e/v6e), runs the online-softmax tiled forward pass inside VMEM via
`jax.experimental.pallas` (inference/forward only; use `flash_ledger_xla` for training).
On CPU/GPU or unaligned sequence lengths, delegates to `flash_ledger_xla`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .ledger import flash_ledger_xla

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    _HAS_PALLAS_TPU = True
except Exception:
    pl = None
    pltpu = None
    _HAS_PALLAS_TPU = False


def _pallas_block_decay_kernel(wq_ref, wk_ref, al_ref, out_ref, *, block_q: int, block_k: int, power: int):
    r = pl.program_id(2)
    c = pl.program_id(3)
    wq = wq_ref[0, 0, :, :].astype(jnp.float32)
    wk = wk_ref[0, 0, :, :].astype(jnp.float32)
    al = al_ref[0, 0, :].astype(jnp.float32)

    sim = jnp.clip(jnp.dot(wq, wk.T), 0.0, 1.0) ** power
    u = jnp.clip(al[:, None] * sim, max=1.0 - 1e-6)
    gi = r * block_q + jnp.arange(block_q)[:, None]
    gj = c * block_k + jnp.arange(block_k)[None, :]
    ld = jnp.where(gi > gj, jnp.log1p(-u), 0.0)
    out_ref[0, 0, 0, :] = jnp.sum(ld, axis=0)


def _pallas_fwd_kernel(
    q_ref,
    k_ref,
    v_ref,
    wq_ref,
    wk_ref,
    al_ref,
    ls_ref,
    bc_ref,
    o_ref,
    m_scratch,
    l_scratch,
    o_scratch,
    *,
    block_q: int,
    block_k: int,
    scale: float,
    power: int,
    n_k: int,
):
    r = pl.program_id(2)
    c = pl.program_id(3)

    @pl.when(c == 0)
    def _init():
        m_scratch[...] = jnp.full(m_scratch.shape, -1e30, dtype=jnp.float32)
        l_scratch[...] = jnp.zeros(l_scratch.shape, dtype=jnp.float32)
        o_scratch[...] = jnp.zeros(o_scratch.shape, dtype=jnp.float32)

    @pl.when(c <= r)
    def _step():
        q = q_ref[0, 0, :, :].astype(jnp.float32)
        k = k_ref[0, 0, :, :].astype(jnp.float32)
        v = v_ref[0, 0, :, :].astype(jnp.float32)
        wq = wq_ref[0, 0, :, :].astype(jnp.float32)
        wk = wk_ref[0, 0, :, :].astype(jnp.float32)
        al = al_ref[0, 0, :].astype(jnp.float32)
        ls = ls_ref[0, 0, :].astype(jnp.float32)
        bc = bc_ref[0, 0, 0, :].astype(jnp.float32)

        gi = r * block_q + jnp.arange(block_q)[:, None]
        gj = c * block_k + jnp.arange(block_k)[None, :]
        strict = gi > gj
        causal = gi >= gj

        sim = jnp.clip(jnp.dot(wq, wk.T), 0.0, 1.0) ** power
        u = jnp.clip(al[:, None] * sim, max=1.0 - 1e-6)
        ld = jnp.where(strict, jnp.log1p(-u), 0.0)
        bias = bc[None, :] + ls[None, :] + jnp.cumsum(ld, axis=0)

        qk = jnp.dot(q, k.T) * scale + bias
        qk = jnp.where(causal, qk, -1e30)

        m_prev = m_scratch[...]
        l_prev = l_scratch[...]
        o_prev = o_scratch[...]

        tile_m = jnp.max(qk, axis=-1)
        m_new = jnp.maximum(m_prev, tile_m)
        e_old = jnp.exp(jnp.where(m_prev > -1e29, m_prev - m_new, -1e30))
        p = jnp.where(causal, jnp.exp(qk - m_new[:, None]), 0.0)

        m_scratch[...] = m_new
        l_scratch[...] = l_prev * e_old + jnp.sum(p, axis=-1)
        o_scratch[...] = o_prev * e_old[:, None] + jnp.dot(p, v)

    @pl.when(c == n_k - 1)
    def _finish():
        o_ref[0, 0, :, :] = (o_scratch[...] / jnp.maximum(l_scratch[...][:, None], 1e-30)).astype(o_ref.dtype)


def flash_ledger_tpu(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    w: jax.Array,
    logits: jax.Array,
    block_q: int = 128,
    block_k: int = 128,
    power: int = 4,
) -> jax.Array:
    """Dispatch to TPU Pallas kernel on TPU backends when tile-aligned, else XLA tiled kernel."""
    on_tpu = jax.default_backend() == "tpu"
    b, h, seq_len, dh = q.shape
    dv = v.shape[-1]
    dw = w.shape[-1]

    if not (_HAS_PALLAS_TPU and on_tpu and seq_len % block_q == 0 and seq_len % block_k == 0 and dv % 8 == 0):
        return flash_ledger_xla(q, k, v, w, logits, block_q=block_q, block_k=block_k, power=power)

    nq = seq_len // block_q
    nk = seq_len // block_k
    w_f = w.astype(jnp.float32)
    l_f = logits.astype(jnp.float32)
    alpha = jax.nn.sigmoid(l_f)
    log_sig = jax.nn.log_sigmoid(l_f)

    block_sum = pl.pallas_call(
        lambda wq_r, wk_r, al_r, o_r: _pallas_block_decay_kernel(
            wq_r, wk_r, al_r, o_r, block_q=block_q, block_k=block_k, power=power
        ),
        out_shape=jax.ShapeDtypeStruct((b, h, nq, seq_len), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(b, h, nq, nk),
            in_specs=[
                pl.BlockSpec((1, 1, block_q, dw), lambda bi, hi, r, c: (bi, hi, r, 0)),
                pl.BlockSpec((1, 1, block_k, dw), lambda bi, hi, r, c: (bi, hi, c, 0)),
                pl.BlockSpec((1, 1, block_q), lambda bi, hi, r, c: (bi, hi, r)),
            ],
            out_specs=pl.BlockSpec((1, 1, 1, block_k), lambda bi, hi, r, c: (bi, hi, r, c)),
        ),
    )(w_f, w_f, alpha)

    block_cum = jnp.concatenate(
        [jnp.zeros((b, h, 1, seq_len), dtype=jnp.float32), jnp.cumsum(block_sum[:, :, :-1, :], axis=2)],
        axis=2,
    )

    scale = 1.0 / math.sqrt(dh)
    return pl.pallas_call(
        lambda q_r, k_r, v_r, wq_r, wk_r, al_r, ls_r, bc_r, o_r, ms, ls, os_: _pallas_fwd_kernel(
            q_r, k_r, v_r, wq_r, wk_r, al_r, ls_r, bc_r, o_r, ms, ls, os_,
            block_q=block_q, block_k=block_k, scale=scale, power=power, n_k=nk,
        ),
        out_shape=jax.ShapeDtypeStruct((b, h, seq_len, dv), q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(b, h, nq, nk),
            in_specs=[
                pl.BlockSpec((1, 1, block_q, dh), lambda bi, hi, r, c: (bi, hi, r, 0)),
                pl.BlockSpec((1, 1, block_k, dh), lambda bi, hi, r, c: (bi, hi, c, 0)),
                pl.BlockSpec((1, 1, block_k, dv), lambda bi, hi, r, c: (bi, hi, c, 0)),
                pl.BlockSpec((1, 1, block_q, dw), lambda bi, hi, r, c: (bi, hi, r, 0)),
                pl.BlockSpec((1, 1, block_k, dw), lambda bi, hi, r, c: (bi, hi, c, 0)),
                pl.BlockSpec((1, 1, block_q), lambda bi, hi, r, c: (bi, hi, r)),
                pl.BlockSpec((1, 1, block_k), lambda bi, hi, r, c: (bi, hi, c)),
                pl.BlockSpec((1, 1, 1, block_k), lambda bi, hi, r, c: (bi, hi, r, c)),
            ],
            out_specs=pl.BlockSpec((1, 1, block_q, dv), lambda bi, hi, r, c: (bi, hi, r, 0)),
            scratch_shapes=[
                pltpu.VMEM((block_q,), jnp.float32),
                pltpu.VMEM((block_q,), jnp.float32),
                pltpu.VMEM((block_q, dv), jnp.float32),
            ],
        ),
    )(q, k, v, w_f, w_f, alpha, log_sig, block_cum)
