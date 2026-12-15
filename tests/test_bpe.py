"""Unit tests for BPE sharded data loading, chunked CE, activation checkpointing, and WSN CUDA parity."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_bpe import chunked_cross_entropy, lr_at_step
from wsn import models
from wsn.data import ResumableTokenLoader, ShardedTokenDataset
from wsn.kernels import patch_model


def _make_dummy_shards(root: Path, vocab: int = 512) -> Path:
    rng = np.random.default_rng(7)
    train_a = rng.integers(0, vocab, size=4096, dtype=np.uint16)
    train_b = rng.integers(0, vocab, size=4096, dtype=np.uint16)
    val_a = rng.integers(0, vocab, size=2048, dtype=np.uint16)
    (root / "train_0000.bin").write_bytes(train_a.tobytes())
    (root / "train_0001.bin").write_bytes(train_b.tobytes())
    (root / "val_0000.bin").write_bytes(val_a.tobytes())
    meta = {
        "source": "unit_test",
        "tokenizer": "test",
        "vocab_size": vocab,
        "padded_vocab_size": vocab,
        "dtype": "uint16",
        "train_tokens": len(train_a) + len(train_b),
        "val_tokens": len(val_a),
        "train_shards": [
            {"file": "train_0000.bin", "tokens": len(train_a)},
            {"file": "train_0001.bin", "tokens": len(train_b)},
        ],
        "val_shards": [{"file": "val_0000.bin", "tokens": len(val_a)}],
    }
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


class TestBPEPipeline(unittest.TestCase):
    def test_sharded_loader_resume_and_ddp_partition(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = _make_dummy_shards(Path(td))
            with ShardedTokenDataset(data_dir, split="train") as ds:
                self.assertEqual(ds.total_tokens, 8192)

                # Single-rank resume equivalence across epoch wrap
                l1 = ResumableTokenLoader(ds, seq_len=64, micro_batch=4, seed=42)
                for _ in range(5):
                    l1.next_batch()
                saved = l1.state_dict()
                ref_batches = [l1.next_batch() for _ in range(40)]

                l2 = ResumableTokenLoader(ds, seq_len=64, micro_batch=4, seed=999)
                l2.load_state_dict(saved)
                for (rx, ry), (tx, ty) in zip(ref_batches, [l2.next_batch() for _ in range(40)]):
                    self.assertTrue(torch.equal(rx, tx))
                    self.assertTrue(torch.equal(ry, ty))

                # Two-rank DDP partition covers the exact same blocks as single-rank 2x batch
                la = ResumableTokenLoader(ds, seq_len=64, micro_batch=4, seed=11, rank=0, world_size=1)
                lr0 = ResumableTokenLoader(ds, seq_len=64, micro_batch=2, seed=11, rank=0, world_size=2)
                lr1 = ResumableTokenLoader(ds, seq_len=64, micro_batch=2, seed=11, rank=1, world_size=2)
                xa, _ = la.next_batch()
                x0, _ = lr0.next_batch()
                x1, _ = lr1.next_batch()
                self.assertTrue(torch.equal(xa[0::2], x0))
                self.assertTrue(torch.equal(xa[1::2], x1))

    def test_wsd_schedule_phases(self):
        # Warmup -> flat peak -> linear cooldown
        self.assertAlmostEqual(lr_at_step(0, 100, 1e-3, 10, "wsd", 0.1, 0.05, False), 1e-4)
        self.assertAlmostEqual(lr_at_step(9, 100, 1e-3, 10, "wsd", 0.1, 0.05, False), 1e-3)
        self.assertAlmostEqual(lr_at_step(50, 100, 1e-3, 10, "wsd", 0.1, 0.05, False), 1e-3)
        self.assertAlmostEqual(lr_at_step(89, 100, 1e-3, 10, "wsd", 0.1, 0.05, False), 1e-3)
        self.assertLess(lr_at_step(95, 100, 1e-3, 10, "wsd", 0.1, 0.05, False), 1e-3)
        self.assertAlmostEqual(lr_at_step(100, 100, 1e-3, 10, "wsd", 0.1, 0.05, False), 5e-5)
        self.assertAlmostEqual(lr_at_step(99, 100, 1e-3, 10, "wsd", 0.1, 0.05, True), 1e-3)

    def test_chunked_ce_and_grad_ckpt_match_standard(self):
        torch.manual_seed(0)
        m_ref = models.Model("wsn", d=64, heads=2, ff=96, vocab=256)
        m_chk = copy.deepcopy(m_ref)
        x = torch.randint(0, 256, (2, 32))
        y = torch.randint(0, 256, (2, 32))

        logits = m_ref(tokens=x)["logits"]
        loss_ref = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        loss_ref.backward()

        h = m_chk(tokens=x, return_hidden=True, grad_ckpt=True)["hidden"]
        loss_chk = chunked_cross_entropy(h, m_chk.emb.weight, y, chunk_size=16, use_ckpt=True)
        loss_chk.backward()

        self.assertAlmostEqual(loss_ref.item(), loss_chk.item(), places=6)
        for (n, p1), (_, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters()):
            self.assertLess((p1.grad - p2.grad).abs().max().item(), 1e-5, msg=f"grad mismatch on {n}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_overwrite_ledger_cuda_parity(self):
        torch.manual_seed(1)
        dev = torch.device("cuda")
        x = torch.randint(0, 256, (2, 64), device=dev)
        y = torch.randint(0, 256, (2, 64), device=dev)

        m_ref = models.Model("GGWS", d=128, heads=2, ff=192, vocab=256).to(dev)
        m_cuda = copy.deepcopy(m_ref)
        patch_model(m_cuda)
        l_ref = F.cross_entropy(m_ref(tokens=x)["logits"].float().flatten(0, 1), y.flatten())
        l_cuda = F.cross_entropy(m_cuda(tokens=x)["logits"].float().flatten(0, 1), y.flatten())
        l_ref.backward()
        l_cuda.backward()
        self.assertLess(abs(l_ref.item() - l_cuda.item()), 1e-4)
        for (n, p1), (_, p2) in zip(m_ref.named_parameters(), m_cuda.named_parameters()):
            diff = (p1.grad - p2.grad).abs().max().item()
            self.assertLess(diff, 2e-3, msg=f"GGWS FP32 grad mismatch on {n}: diff={diff}")

        m_ref.zero_grad()
        m_cuda.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l_ref_bf = F.cross_entropy(m_ref(tokens=x)["logits"].float().flatten(0, 1), y.flatten())
            l_cuda_bf = F.cross_entropy(m_cuda(tokens=x)["logits"].float().flatten(0, 1), y.flatten())
        l_ref_bf.backward()
        l_cuda_bf.backward()
        self.assertLess(abs(l_ref_bf.item() - l_cuda_bf.item()), 1e-2)
        for (n, p1), (_, p2) in zip(m_ref.named_parameters(), m_cuda.named_parameters()):
            err = (p1.grad.float() - p2.grad.float()).abs().max().item()
            rel = err / (p1.grad.float().abs().max().item() + 1e-4)
            self.assertTrue(err < 5e-2 or rel < 5e-2, msg=f"GGWS BF16 grad mismatch on {n}: err={err:.4f} rel={rel:.4f}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_wsn_chunked_ce_cuda_graph(self):
        torch.manual_seed(3)
        dev = torch.device("cuda")
        m_eager = models.Model("GGWSGGES", d=128, heads=4, ff=192, vocab=512).to(dev)
        patch_model(m_eager)
        m_graph = copy.deepcopy(m_eager)
        patch_model(m_graph)

        x = torch.randint(0, 512, (2, 128), device=dev)
        y = torch.randint(0, 512, (2, 128), device=dev)
        bx = torch.zeros_like(x)
        by = torch.zeros_like(y)
        loss_acc = torch.zeros((), device=dev, dtype=torch.float32)

        def _micro():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = m_graph(tokens=bx, return_hidden=True)["hidden"]
                loss = chunked_cross_entropy(h, m_graph.emb.weight, by, chunk_size=64, use_ckpt=True)
            loss.backward()
            loss_acc.add_(loss.detach())

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                m_graph.zero_grad(set_to_none=False)
                _micro()
        torch.cuda.current_stream().wait_stream(stream)
        m_graph.zero_grad(set_to_none=False)
        loss_acc.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _micro()

        m_graph.zero_grad(set_to_none=False)
        loss_acc.zero_()
        bx.copy_(x)
        by.copy_(y)
        graph.replay()
        torch.cuda.synchronize()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_e = m_eager(tokens=x, return_hidden=True)["hidden"]
            l_e = chunked_cross_entropy(h_e, m_eager.emb.weight, y, chunk_size=64, use_ckpt=True)
        l_e.backward()

        self.assertLess(abs(l_e.item() - loss_acc.item()), 1e-4)
        for (n, p1), (_, p2) in zip(m_eager.named_parameters(), m_graph.named_parameters()):
            self.assertLess((p1.grad - p2.grad).abs().max().item(), 1e-3, msg=f"graph grad mismatch on {n}")


if __name__ == "__main__":
    unittest.main()
