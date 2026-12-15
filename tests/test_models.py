"""Unit tests for core WSN models, Ledger attention, and phrase-event transport."""

import unittest

import torch
import torch.nn.functional as F

from wsn import ledger, models


class TestModels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        original = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, original)

    def test_delta_with_tail_and_initial_state(self):
        q, k = F.normalize(torch.randn(2, 2, 3, 19, 4, dtype=torch.double), dim=-1)
        v = torch.randn(2, 3, 19, 6, dtype=torch.double)
        beta, decay = torch.rand(2, 2, 3, 19, dtype=torch.double)
        beta = beta * 2
        state = torch.randn(2, 3, 4, 6, dtype=torch.double)
        out, last = models.delta_rule_chunked(q, k, v, beta, -decay, C=8, S0=state)
        outputs = []
        for i in range(19):
            state = state * (-decay[:, :, i, None, None]).exp()
            key = k[:, :, i, :, None]
            error = v[:, :, i, None, :] - key.transpose(-1, -2) @ state
            state = state + beta[:, :, i, None, None] * (key @ error)
            outputs.append(q[:, :, i, None, :] @ state)
        torch.testing.assert_close(out, torch.cat(outputs, dim=2))
        torch.testing.assert_close(last, state)

    def test_coupled_survival_bias_and_gradients(self):
        raw = torch.randn(2, 6, 5, dtype=torch.double, requires_grad=True)
        z = torch.randn(2, 6, dtype=torch.double, requires_grad=True)
        w = F.normalize(raw, dim=-1)
        bias = ledger.survival_bias(w, z)
        a = z.sigmoid()
        expected = []
        for i in range(6):
            for j in range(i + 1):
                mass = a[:, j]
                for l in range(j + 1, i + 1):
                    cosine = (w[:, l] * w[:, j]).sum(-1)
                    mass = mass * (1 - a[:, l] * cosine.relu() ** 4)
                expected.append(mass.log())
        ref = torch.stack(expected, dim=1)
        rows, cols = torch.tril_indices(6, 6)
        result = bias[:, rows, cols]
        torch.testing.assert_close(result, ref)
        for actual, expected_grad in zip(
            torch.autograd.grad(result.sum(), (raw, z), retain_graph=True),
            torch.autograd.grad(ref.sum(), (raw, z)),
        ):
            torch.testing.assert_close(actual, expected_grad)

    def test_frame_order_and_so8_orthogonality(self):
        a, b = F.normalize(torch.randn(2, 1, 3, 37, 2, 8, dtype=torch.double), dim=-1)
        t_mat = ledger.householder_pairs(a, b)
        p_mat = ledger.prefix_product(t_mat)
        cur = torch.eye(8, dtype=t_mat.dtype)
        for i in range(37):
            cur = t_mat[:, :, i] @ cur
            torch.testing.assert_close(p_mat[:, :, i], cur)
        torch.testing.assert_close(
            p_mat.transpose(-1, -2) @ p_mat, torch.eye(8, dtype=t_mat.dtype).expand_as(p_mat)
        )
        torch.testing.assert_close(torch.linalg.det(t_mat), torch.ones_like(t_mat[..., 0, 0]))

    def test_gated_read_matches_explicit_intervals(self):
        layer = ledger.LedgerAttention(32, 2)
        x = torch.randn(1, 8, 32)
        q, k, v = torch.randn(3, 1, 2, 8, 16)
        actual = layer._read(x, q, k, v)
        ab = ledger.l2n(layer.ab(x).view(1, 8, 2, 2, 2, 8)).transpose(1, 2)
        t_mat = ledger.householder_pairs(ab[..., 0, :], ab[..., 1, :])
        w = ledger.l2n(layer.wk(x).reshape(1, 8, 2, 32)).transpose(1, 2)
        bias = ledger.survival_bias(w, layer.lam(x).transpose(1, 2))
        gates = layer.tgate(x).sigmoid()
        probe = layer.frame[None]
        for i in range(8):
            probe = (t_mat[:, :, i] @ probe[..., None]).squeeze(-1)
            p = (
                (q[:, :, i, None] * k[:, :, : i + 1]).sum(-1) / 4 + bias[:, :, i, : i + 1]
            ).softmax(-1)
            ordinary = (p[..., None] * v[:, :, : i + 1]).sum(-2)
            transported = probe
            for j in range(i + 1):
                value = v[:, :, j, :8]
                for l in range(j + 1, i + 1):
                    value = (t_mat[:, :, l] @ value[..., None]).squeeze(-1)
                transported = transported + p[:, :, j, None] * value
            first = torch.lerp(ordinary[..., :8], transported, gates[:, i, :, None])
            torch.testing.assert_close(actual[:, :, i], torch.cat([first, ordinary[..., 8:]], -1))

    def test_all_layouts_causal_and_trainable(self):
        budget = 933_994
        for arch in models.LAYOUTS:
            with self.subTest(arch=arch):
                m = models.build(arch, 128, 2, budget, vocab=64)
                self.assertLess(abs(models.count_params(m) / budget - 1), 0.01)
                x = torch.randint(0, 64, (2, 19))
                y = m(tokens=x)["logits"]
                y[..., 0].sum().backward()
                for name, p in m.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                x[:, 10:] = 0
                with torch.no_grad():
                    torch.testing.assert_close(y[:, :10], m(tokens=x)["logits"][:, :10])

    def test_wsn_and_delta_sources(self):
        wsn_m = models.build("wsn", 128, 4, 923_452, vocab=7)
        delta = models.build("delta", 128, 4, 923_452, vocab=7)
        delta.load_state_dict(wsn_m.state_dict())
        x = torch.randint(0, 7, (2, 12))
        with torch.no_grad():
            torch.testing.assert_close(delta(tokens=x)["logits"], wsn_m(tokens=x)["logits"])

        model = models.build("delta", 128, 2, 933_994, cont_dim=6)
        cont = torch.randn(2, 16, 6)
        captured = []
        hook = model.blocks[2].mix.ab.register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach())
        )
        try:
            with torch.no_grad():
                out = model(cont=cont)["cont"]
        finally:
            hook.remove()
        change = cont - torch.cat([cont[:, :1], cont[:, :-1]], 1)
        torch.testing.assert_close(captured[0], model.cin(change).detach())
        cont[:, 10:] = torch.randn(2, 6, 6)
        with torch.no_grad():
            torch.testing.assert_close(out[:, :10], model(cont=cont)["cont"][:, :10])

    def test_constant_lerp_and_phrase_event_causality(self):
        base = models.build("wsn", 64, 2, 120_000, vocab=16).eval()
        base.blocks[2].mix.ab = ledger.ConstantLerp(base.blocks[2].mix.ab, 2, 0.35)
        model = ledger.PhraseEventModel(base, window=4).eval()
        seq_len = 64
        x1 = torch.randint(0, 16, (2, seq_len))
        x2 = x1.clone()
        x2[:, :47] = (x2[:, :47] + 1) % 16
        x2[:, 51:] = (x2[:, 51:] + 3) % 16

        with torch.no_grad():
            e1 = model.phrase(model.base.emb(x1))
            e2 = model.phrase(model.base.emb(x2))
            self.assertEqual((e1[:, 50] - e2[:, 50]).abs().max().item(), 0.0)

            model.base.blocks[2].mix.ab.projection.weight.add_(
                torch.randn_like(model.base.blocks[2].mix.ab.projection.weight) * 0.1
            )
            x3 = x1.clone()
            x3[:, 47] = (x3[:, 47] + 1) % 16
            e3 = model.phrase(model.base.emb(x3))
            self.assertGreater((e1[:, 50] - e3[:, 50]).abs().max().item(), 1e-3)

            x_fut = x1.clone()
            x_fut[:, 51:] = (x_fut[:, 51:] + 5) % 16
            y_a = model(tokens=x1)["logits"]
            y_b = model(tokens=x_fut)["logits"]
            self.assertLess((y_a[:, :51] - y_b[:, :51]).abs().max().item(), 1e-5)

    def test_event_gated_lerp_endpoints(self):
        proj = torch.nn.Linear(32, 4 * 32, bias=False)
        ab = ledger.EventGatedLerp(proj, 32, 4)
        x = torch.randn(8, 32)

        def rotations():
            a, b = F.normalize(ab(x).view(8, 4, 2, 2, 8), dim=-1).unbind(-2)
            return ledger.householder_pairs(a, b)

        eye = torch.eye(8).expand(8, 4, 8, 8)
        with torch.no_grad():
            ab.projection.weight.normal_()
            ab.gate.bias.fill_(-1000)
            torch.testing.assert_close(rotations(), eye, atol=2e-6, rtol=1e-5)
            ab.gate.bias.zero_()
            t_mat = rotations()
            torch.testing.assert_close(t_mat @ t_mat.transpose(-1, -2), eye, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(torch.linalg.det(t_mat), torch.ones(8, 4))


if __name__ == "__main__":
    unittest.main()
