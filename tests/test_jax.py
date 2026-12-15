"""Parity tests for wsn_jax against the PyTorch reference implementation."""

import unittest

import numpy as np
import torch

try:
    import jax.numpy as jnp
    HAS_JAX = True
except ImportError:
    HAS_JAX = False


@unittest.skipUnless(HAS_JAX, "jax not installed")
class TestJAXParity(unittest.TestCase):
    def test_delta_rule_chunked_matches_torch(self):
        from wsn import models as pt_models
        from wsn_jax.gated_delta import delta_rule_chunked as jax_delta

        torch.manual_seed(0)
        b, h, seq_len, dh = 2, 3, 75, 32
        q = pt_models.l2n(torch.randn(b, h, seq_len, dh))
        k = pt_models.l2n(torch.randn(b, h, seq_len, dh))
        v = torch.randn(b, h, seq_len, dh)
        beta = torch.sigmoid(torch.randn(b, h, seq_len)) * 2.0
        la = -torch.nn.functional.softplus(torch.randn(b, h, seq_len) - 1.0)

        o_pt, s_pt = pt_models.delta_rule_chunked(q, k, v, beta, la, C=64)
        o_jx, s_jx = jax_delta(
            jnp.asarray(q.numpy()),
            jnp.asarray(k.numpy()),
            jnp.asarray(v.numpy()),
            jnp.asarray(beta.numpy()),
            jnp.asarray(la.numpy()),
            chunk_size=64,
        )
        self.assertLess(float(np.max(np.abs(o_pt.numpy() - np.asarray(o_jx)))), 1e-4)
        self.assertLess(float(np.max(np.abs(s_pt.numpy() - np.asarray(s_jx)))), 1e-4)

    def test_so8_associative_scan_and_flash_ledger_xla(self):
        from wsn import ledger as pt_ledger
        from wsn_jax.ledger import coupled_survival_bias, flash_ledger_xla, householder_pairs, prefix_product_so8
        from wsn_jax.pallas_ledger import flash_ledger_tpu

        torch.manual_seed(1)
        b, h, seq_len, dh, dv, dw = 2, 2, 140, 32, 40, 32
        a = pt_ledger.l2n(torch.randn(b, h, seq_len, 2, 8))
        bv = pt_ledger.l2n(torch.randn(b, h, seq_len, 2, 8))
        p_pt = pt_ledger.prefix_product(pt_ledger.householder_pairs(a, bv))
        p_jx = prefix_product_so8(householder_pairs(jnp.asarray(a.numpy()), jnp.asarray(bv.numpy())))
        self.assertLess(float(np.max(np.abs(p_pt.numpy() - np.asarray(p_jx)))), 1e-4)

        q = torch.randn(b, h, seq_len, dh)
        k = torch.randn(b, h, seq_len, dh)
        v = torch.randn(b, h, seq_len, dv)
        w = pt_ledger.l2n(torch.randn(b, h, seq_len, dw))
        logits = torch.randn(b, h, seq_len)

        bias_pt = pt_ledger.survival_bias(w, logits, power=4)
        bias_jx = coupled_survival_bias(jnp.asarray(w.numpy()), jnp.asarray(logits.numpy()), power=4)
        self.assertLess(float(np.max(np.abs(bias_pt.numpy() - np.asarray(bias_jx)))), 1e-5)

        mask = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1)
        o_pt = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias_pt.masked_fill(mask, float("-inf")))
        o_jx = flash_ledger_xla(
            jnp.asarray(q.numpy()),
            jnp.asarray(k.numpy()),
            jnp.asarray(v.numpy()),
            jnp.asarray(w.numpy()),
            jnp.asarray(logits.numpy()),
            block_q=64,
            block_k=64,
        )
        self.assertLess(float(np.max(np.abs(o_pt.numpy() - np.asarray(o_jx)))), 1e-4)
        o_tpu_fb = flash_ledger_tpu(
            jnp.asarray(q.numpy()),
            jnp.asarray(k.numpy()),
            jnp.asarray(v.numpy()),
            jnp.asarray(w.numpy()),
            jnp.asarray(logits.numpy()),
            block_q=64,
            block_k=64,
        )
        self.assertLess(float(np.max(np.abs(o_pt.numpy() - np.asarray(o_tpu_fb)))), 1e-4)

    def test_full_model_conversion_and_logits_parity(self):
        from wsn import ledger as pt_ledger, models as pt_models
        from wsn_jax.models import ModelConfig, forward_model, from_torch_state_dict

        torch.manual_seed(2)
        for arch, layout, use_damp, swa_win in (
            ("wsn", "GGES", True, 8192),
            ("GGWS", "GGWS", False, 8192),
            ("GGWSGGES", "GGWSGGES", True, 8192),
            ("GGWSGGES", "GGWSGGES", True, 24),
            ("hybrid", "GGGH", False, 8192),
            ("transformer", "TTTT", False, 8192),
        ):
            m_pt = pt_models.build(arch, 128, 4, 400_000, swa_window=swa_win, vocab=64)
            if use_damp:
                for blk in m_pt.blocks:
                    if isinstance(blk.mix, pt_ledger.LedgerAttention) and hasattr(blk.mix, "ab"):
                        blk.mix.ab = pt_ledger.ConstantLerp(blk.mix.ab, blk.mix.heads, 0.35)
            m_pt.eval()
            toks = torch.randint(0, 64, (2, 70))
            with torch.no_grad():
                logits_pt = m_pt(tokens=toks)["logits"].numpy()

            cfg = ModelConfig(
                layout=layout,
                d=128,
                heads=4,
                ff=m_pt.ff,
                vocab=64,
                damp=0.35 if use_damp else 1.0,
                swa_window=swa_win,
                use_tiled_ledger=True,
            )
            params_jx = from_torch_state_dict(m_pt.state_dict(), cfg)
            logits_jx = np.asarray(forward_model(params_jx, jnp.asarray(toks.numpy()), cfg, compute_dtype=jnp.float32))
            self.assertLess(float(np.max(np.abs(logits_pt - logits_jx))), 2e-4, f"mismatch for {arch} (W={swa_win})")


if __name__ == "__main__":
    unittest.main()
