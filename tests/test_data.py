"""Unit tests for synthetic, compositional, and occluded 3D physics data generators."""

import unittest

import torch

from wsn import data as D


class TestDataGenerators(unittest.TestCase):
    def test_mqar_and_perm_supervision(self):
        x, y = D.mqar_batch(4, 128, 16, dev="cpu")
        self.assertEqual((y != -100).sum().item(), 64)
        for row, labels in zip(x, y):
            facts = dict(zip(row[:32:2].tolist(), row[1:32:2].tolist()))
            for i in torch.where(labels != -100)[0]:
                self.assertEqual(facts[row[i].item()], labels[i].item())
        x, y = D.perm_batch(3, 4, 8, "cpu")
        torch.testing.assert_close(x[:, 1], y[:, 1])

    def test_joint_against_sequential_oracle(self):
        mul = D._group(3)[0].tolist()
        g = torch.Generator().manual_seed(87)
        x, y, hard = D.joint_batch(8, 127, "cpu", g, swap=True)
        self.assertTrue((y[:8, -1] != y[8:, -1]).all())
        for row, labels, mask in zip(x.tolist(), y.tolist(), hard.tolist()):
            state, raw, age, count = {}, {}, {}, {}
            for t, label, difficult in zip(row, labels, mask):
                if t < D.WRITE:
                    for k in state:
                        state[k] = mul[t][state[k]]
                        age[k] += 1
                elif t < D.CURRENT:
                    k, v = divmod(t - D.WRITE, 6)
                    state[k] = raw[k] = v
                    age[k] = 0
                    count[k] = count.get(k, 0) + 1
                else:
                    k = (t - D.CURRENT) % D.KEYS
                    self.assertEqual(label, (state if t < D.ORIGINAL else raw)[k])
                    self.assertEqual(difficult, count[k] >= 2 and age[k] >= 2)
                    continue
                self.assertEqual(label, -100)

    def test_compositional_and_occluded_3d_generators(self):
        g = torch.Generator().manual_seed(42)

        x, y, meta = D.multi_joint_batch(16, 96, dev="cpu", gen=g, swap=False)
        self.assertEqual(x.shape, (16, 96))
        self.assertGreater(meta["hard"].sum().item(), 15)
        self.assertTrue((y[meta["current"]] >= 0).all() and (y[meta["current"]] < 6).all())
        xs, ys, _ = D.multi_joint_batch(16, 96, dev="cpu", gen=g, swap=True)
        self.assertEqual(xs.shape, (32, 96))
        self.assertTrue((ys[:16, -1] != ys[16:, -1]).all())

        x, y, meta = D.code_trace_batch(16, 128, dev="cpu", gen=g, swap=False)
        self.assertEqual(x.shape, (16, 128))
        self.assertGreater(meta["hard"].sum().item(), 10)
        xs, ys, _ = D.code_trace_batch(16, 128, dev="cpu", gen=g, swap=True)
        self.assertEqual(xs.shape, (32, 128))
        self.assertTrue((ys[:16, -2] != ys[16:, -2]).all())

        x, y, meta = D.occluded_3d_batch(16, 64, dev="cpu", gen=g, swap=False)
        self.assertEqual(x.shape, (16, 64, D.OCC3D_DIM))
        self.assertEqual(y.shape, (16, 64, 3))
        self.assertGreater(meta["hard"].sum().item(), 10)
        xs, ys, _ = D.occluded_3d_batch(16, 64, dev="cpu", gen=g, swap=True)
        self.assertEqual(xs.shape, (32, 64, D.OCC3D_DIM))
        diff = (ys[:16, -1] - ys[16:, -1]).norm(dim=-1)
        self.assertGreater(diff.mean().item(), 0.5)


if __name__ == "__main__":
    unittest.main()
