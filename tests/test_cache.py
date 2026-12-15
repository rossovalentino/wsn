"""Unit tests for PyTorch and CUDA-graphed incremental decode caches."""

import unittest

import torch

from wsn import cache, ledger, models


class TestDecodeCache(unittest.TestCase):
    def _check_parity(self, arch: str, device: torch.device, use_lerp: bool = False, cont: bool = False):
        torch.manual_seed(123)
        seq_len, batch_size = 40, 2
        if cont:
            model = models.build(arch, 64, 2, 100_000, cont_dim=6).to(device).eval()
            x = torch.randn(batch_size, seq_len, 6, device=device)
            with torch.inference_mode():
                ref = model(cont=x)["cont"]
        else:
            model = models.build(arch, 64, 2, 100_000, vocab=32).to(device).eval()
            if use_lerp and hasattr(model.blocks[2].mix, "ab"):
                m = model.blocks[2].mix
                m.ab = ledger.ConstantLerp(m.ab, m.heads, 0.35)
            x = torch.randint(0, 32, (batch_size, seq_len), device=device)
            with torch.inference_mode():
                ref = model(tokens=x)["logits"]

        c_batch = cache.ModelCache(model, batch_size, seq_len, device, torch.float32, tau=0.0, compact=False)
        outs = [c_batch.step(cont=x[:, t]) if cont else c_batch.step(token=x[:, t]) for t in range(seq_len)]
        got = torch.stack(outs, dim=1)
        self.assertLess((ref - got).abs().max().item(), 2e-4, f"{arch} batched cache mismatch")

        c_comp = cache.ModelCache(model, 1, seq_len, device, torch.float32, tau=0.0, compact=True)
        outs1 = [c_comp.step(cont=x[:1, t]) if cont else c_comp.step(token=x[:1, t]) for t in range(seq_len)]
        got1 = torch.stack(outs1, dim=1)
        self.assertLess((ref[:1] - got1).abs().max().item(), 2e-4, f"{arch} compact cache mismatch")

    def test_all_architectures_cpu(self):
        dev = torch.device("cpu")
        for arch in ("wsn", "GGWS", "transformer", "gdn", "hybrid"):
            self._check_parity(arch, dev)
        self._check_parity("wsn", dev, use_lerp=True)
        self._check_parity("wsn", dev, cont=True)
        self._check_parity("delta", dev, cont=True)

        # Verify bounded SlidingWindowKVState ring buffer wrap-around (seq_len > window)
        # and PhraseEventModel + QK-Norm incremental parity.
        torch.manual_seed(77)
        m_wsn = ledger.build_phrase_model(
            "GGWSGGES", 64, 4, 220_000, window=4, damp=0.35, swa_window=12, qk_norm_ledger=True, vocab=32
        ).eval()
        x = torch.randint(0, 32, (2, 36))
        with torch.inference_mode():
            ref = m_wsn(tokens=x)["logits"]
        c_wsn = cache.ModelCache(m_wsn, 2, 36, dev, torch.float32, tau=0.0)
        got = torch.stack([c_wsn.step(token=x[:, t]) for t in range(36)], dim=1)
        self.assertLess((ref - got).abs().max().item(), 2e-4, "WSN ring-buffer + phrase cache mismatch")
        swa_states = [s for s in c_wsn.states if isinstance(s, cache.SlidingWindowKVState)]
        self.assertEqual(len(swa_states), 2)
        for st in swa_states:
            self.assertEqual(st.k.shape[2], 12)

    def test_eviction_compact_vs_masked_equivalence(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(9)
        seq_len = 80
        model = models.build("wsn", 64, 4, 120_000, vocab=32).to(dev).eval()
        with torch.no_grad():
            model.blocks[2].mix.lam.bias.fill_(4.0)
        x = torch.randint(0, 32, (1, seq_len), device=dev)

        for tau in (1e-3, 1e-2, 1e-1):
            c_mask = cache.ModelCache(model, 1, seq_len, dev, torch.float32, tau=tau, compact=False)
            c_comp = cache.ModelCache(model, 1, seq_len, dev, torch.float32, tau=tau, compact=True)
            o_mask = [c_mask.step(token=x[:, t]) for t in range(seq_len)]
            o_comp = [c_comp.step(token=x[:, t]) for t in range(seq_len)]
            diff = (torch.stack(o_mask, 1) - torch.stack(o_comp, 1)).abs().max().item()
            self.assertLess(diff, 2e-4, f"compact vs mask mismatch at tau={tau}")
            s_m = c_mask.ledger_retention_stats()
            s_c = c_comp.ledger_retention_stats()
            self.assertAlmostEqual(s_m["final_retention"], s_c["final_retention"], places=6)
            self.assertAlmostEqual(s_m["mean_retention"], s_c["mean_retention"], places=6)

    def test_fast_decode_cuda_graph_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from wsn.kernels import FastDecodeCache

        dev = torch.device("cuda")
        torch.manual_seed(17)
        for arch in ("wsn", "GGWS", "GGWSGGES", "hybrid", "transformer"):
            swa_win = 16 if arch == "GGWSGGES" else 8192
            model = models.build(arch, 128, 4, 300_000, swa_window=swa_win, vocab=64).to(dev).eval()
            for blk in model.blocks:
                if isinstance(blk.mix, ledger.LedgerAttention) and hasattr(blk.mix, "ab"):
                    blk.mix.ab = ledger.ConstantLerp(blk.mix.ab, blk.mix.heads, 0.35)
            x = torch.randint(0, 64, (2, 48), device=dev)
            with torch.inference_mode():
                ref = model(tokens=x)["logits"]
            dec = FastDecodeCache(model, 2, 48, dev, tau=0.0).capture_graph(dtype=torch.float32)
            got = torch.stack([dec.step(x[:, t], use_graph=True, dtype=torch.float32).clone() for t in range(48)], dim=1)
            self.assertLess((ref - got).abs().max().item(), 5e-4, f"FastDecodeCache mismatch for {arch}")

        # Verify FastDecodeCache eviction + ring buffer on multi-macro WSN against ModelCache
        m_wsn = models.build("GGWSGGES", 128, 4, 300_000, swa_window=20, vocab=64).to(dev).eval()
        with torch.no_grad():
            for blk in m_wsn.blocks:
                if isinstance(blk.mix, ledger.LedgerAttention):
                    blk.mix.lam.bias.fill_(3.5)
        x_ev = torch.randint(0, 64, (2, 64), device=dev)
        ref_cache = cache.ModelCache(m_wsn, 2, 64, dev, torch.float32, tau=1e-2, compact=False)
        ref_out = torch.stack([ref_cache.step(token=x_ev[:, t]) for t in range(64)], dim=1)
        fast_cache = FastDecodeCache(m_wsn, 2, 64, dev, tau=1e-2).capture_graph(dtype=torch.float32)
        fast_out = torch.stack(
            [fast_cache.step(x_ev[:, t], use_graph=True, dtype=torch.float32).clone() for t in range(64)], dim=1
        )
        self.assertLess((ref_out - fast_out).abs().max().item(), 1e-3, "FastDecodeCache WSN eviction mismatch")
        self.assertAlmostEqual(
            ref_cache.ledger_retention_stats()["final_retention"],
            fast_cache.live_ledger_retention(),
            places=3,
        )


if __name__ == "__main__":
    unittest.main()
