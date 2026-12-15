"""Unit tests for native NVRTC CUDA kernels and in-place model patching."""

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from wsn import kernels as K, ledger, models


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class TestCUDAKernels(unittest.TestCase):
    def test_runtime_eager_and_cudagraph(self):
        src = r'''
        extern "C" __global__ void vadd(const float* a, const float* b, float* c, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) c[i] = a[i] + b[i];
        }
        '''
        mod = K.compile_cuda(src, "vadd.cu")
        a = torch.randn(1024, device="cuda")
        b = torch.randn(1024, device="cuda")
        c = torch.empty_like(a)
        mod.launch("vadd", 4, 256, [a, b, c, 1024])
        self.assertEqual((c - (a + b)).abs().max().item(), 0.0)

        stream = torch.cuda.Stream()
        c2 = torch.zeros_like(a)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mod.launch("vadd", 4, 256, [a, b, c2, 1024])
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            mod.launch("vadd", 4, 256, [a, b, c2, 1024])
        a.fill_(3.25)
        b.fill_(4.75)
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual((c2 - 8.0).abs().max().item(), 0.0)

    def test_causal_conv4_fp32_and_bf16(self):
        dev = torch.device("cuda")
        torch.manual_seed(0)
        for silu in (False, True):
            for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
                bs, seq_len, channels = 3, 137, 192
                conv = nn.Conv1d(channels, channels, 4, padding=3, groups=channels, bias=False).to(dev)
                x1 = torch.randn(bs, seq_len, channels, device=dev, dtype=dtype, requires_grad=True)
                x2 = x1.detach().clone().requires_grad_(True)
                w1 = conv.weight.detach().clone().requires_grad_(True)
                w2 = conv.weight.detach().clone().requires_grad_(True)

                y1 = F.conv1d(x1.float().transpose(1, 2), w1.float(), padding=3, groups=channels)[..., :seq_len].transpose(1, 2)
                if silu:
                    y1 = F.silu(y1)
                y1 = y1.to(dtype)
                y2 = K.causal_conv4(x2, w2, silu=silu)
                self.assertTrue(y2.is_contiguous())
                self.assertLess((y1 - y2).abs().max().item(), atol)

                grad_out = torch.randn_like(y1)
                (y1.float() * grad_out.float()).sum().backward()
                (y2.float() * grad_out.float()).sum().backward()
                self.assertLess((x1.grad - x2.grad).abs().max().item(), atol * 5)
                self.assertTrue(torch.allclose(w1.grad, w2.grad, atol=atol * 10, rtol=1e-2))

    def test_gated_delta_fp32_exact(self):
        dev = torch.device("cuda")
        torch.manual_seed(42)
        for dh in (32, 64):
            for seq_len in (17, 64, 150):
                bs, heads = 2, 3
                q = models.l2n(torch.randn(bs, heads, seq_len, dh, device=dev)).detach()
                k = models.l2n(torch.randn(bs, heads, seq_len, dh, device=dev)).detach()
                v = torch.randn(bs, heads, seq_len, dh, device=dev)
                beta = torch.sigmoid(torch.randn(bs, heads, seq_len, device=dev)) * 2.0
                la = -F.softplus(torch.randn(bs, heads, seq_len, device=dev) - 1.0)

                args1 = [t.clone().requires_grad_(True) for t in (q, k, v, beta, la)]
                args2 = [t.clone().requires_grad_(True) for t in (q, k, v, beta, la)]
                o1, _ = models.delta_rule_chunked(*args1, C=64)
                o2 = K.gated_delta_fp32(*args2)
                self.assertLess((o1 - o2).abs().max().item(), 2e-5)

                grad_out = torch.randn_like(o1)
                (o1 * grad_out).sum().backward()
                (o2 * grad_out).sum().backward()
                for t1, t2 in zip(args1, args2):
                    self.assertTrue(torch.allclose(t1.grad, t2.grad, atol=5e-4, rtol=1e-3))

    def test_gated_delta_recurrent_and_chunk_tc(self):
        dev = torch.device("cuda")
        torch.manual_seed(303)
        for fn, f32_tol, f32_bwd in (
            (K.gated_delta_recurrent, 3e-5, (8e-4, 2e-3)),
            (K.gated_delta_chunk_tc, 4e-3, (1.5e-2, 1.5e-2)),
        ):
            for dh in (32, 64):
                for seq_len in (17, 64, 150):
                    for dtype, fwd_tol, bwd_atol, bwd_rtol in (
                        (torch.float32, f32_tol, f32_bwd[0], f32_bwd[1]),
                        (torch.bfloat16, 4e-2, 1.5e-1, 4e-2),
                    ):
                        bs, heads = 2, 3
                        d = heads * dh
                        qkv0 = torch.randn(bs, seq_len, 3 * d, device=dev, dtype=dtype)
                        ab0 = torch.randn(bs, seq_len, 2 * heads, device=dev, dtype=dtype)
                        a_log0 = torch.empty(heads, device=dev).uniform_(1.0, 8.0).log()
                        dt_b0 = torch.randn(heads, device=dev) * 0.5 - 2.0

                        a1 = [t.clone().requires_grad_(True) for t in (qkv0, ab0, a_log0, dt_b0)]
                        a2 = [t.clone().requires_grad_(True) for t in (qkv0, ab0, a_log0, dt_b0)]

                        q, k, v = (t.reshape(bs, seq_len, heads, dh).transpose(1, 2) for t in a1[0].float().chunk(3, -1))
                        q, k = models.l2n(q), models.l2n(k)
                        bl, al = a1[1].float().chunk(2, -1)
                        beta = torch.sigmoid(bl) * 2.0
                        la = -a1[2].exp() * F.softplus(al + a1[3])
                        o1, _ = models.delta_rule_chunked(q, k, v, beta.transpose(1, 2), la.transpose(1, 2), C=64)
                        o1 = o1.transpose(1, 2).to(dtype)

                        o2 = fn(*a2, heads)
                        self.assertEqual(o2.shape, o1.shape)
                        self.assertEqual(o2.dtype, dtype)
                        self.assertLess((o1.float() - o2.float()).abs().max().item(), fwd_tol)

                        grad_out = torch.randn_like(o1)
                        (o1.float() * grad_out.float()).sum().backward()
                        (o2.float() * grad_out.float()).sum().backward()
                        for t1, t2 in zip(a1, a2):
                            err = (t1.grad.float() - t2.grad.float()).abs().max().item()
                            rel = err / (t1.grad.float().abs().max().item() + 1e-6)
                            self.assertTrue(err < bwd_atol or rel < bwd_rtol)

    def test_flash_ledger_fp32_and_bf16_and_graph(self):
        dev = torch.device("cuda")
        torch.manual_seed(77)
        for dh, dv in ((32, 32), (32, 40), (64, 64), (64, 72)):
            for seq_len in (13, 64, 150):
                bs, heads, dw = 2, 2, 32
                q = torch.randn(bs, heads, seq_len, dh, device=dev)
                k = torch.randn(bs, heads, seq_len, dh, device=dev)
                v = torch.randn(bs, heads, seq_len, dv, device=dev)
                w = ledger.l2n(torch.randn(bs, heads, seq_len, dw, device=dev)).detach()
                logits = (torch.randn(bs, heads, seq_len, device=dev) * 2.0 + 1.0).detach()

                a1 = [t.clone().requires_grad_(True) for t in (q, k, v, w, logits)]
                a2 = [t.clone().requires_grad_(True) for t in (q, k, v, w, logits)]
                bias = ledger.survival_bias(a1[3], a1[4], power=4)
                bias = bias.masked_fill(torch.ones(seq_len, seq_len, dtype=torch.bool, device=dev).triu(1), float("-inf"))
                o1 = F.scaled_dot_product_attention(a1[0], a1[1], a1[2], attn_mask=bias)
                o2 = K.flash_ledger_fp32(*a2)
                self.assertLess((o1 - o2).abs().max().item(), 2e-5)

                grad_out = torch.randn_like(o1)
                (o1 * grad_out).sum().backward()
                (o2 * grad_out).sum().backward()
                for t1, t2 in zip(a1, a2):
                    self.assertTrue(torch.allclose(t1.grad, t2.grad, atol=5e-4, rtol=2e-3))

                b1 = [t.to(torch.bfloat16).clone().requires_grad_(True) if i < 3 else t.clone().requires_grad_(True) for i, t in enumerate((q, k, v, w, logits))]
                b2 = [t.clone().detach().requires_grad_(True) for t in b1]
                bias_b = ledger.survival_bias(b1[3], b1[4], power=4)
                bias_b = bias_b.masked_fill(torch.ones(seq_len, seq_len, dtype=torch.bool, device=dev).triu(1), float("-inf"))
                ob1 = F.scaled_dot_product_attention(b1[0], b1[1], b1[2], attn_mask=bias_b.to(torch.bfloat16))
                ob2 = K.flash_ledger_bf16(*b2)
                self.assertLess((ob1.float() - ob2.float()).abs().max().item(), 3.5e-2)
                gb = torch.randn_like(ob1)
                (ob1.float() * gb.float()).sum().backward()
                (ob2.float() * gb.float()).sum().backward()
                for t1, t2, tol in zip(b1, b2, (1.5e-1, 1.5e-1, 1.5e-1, 1e-1, 1e-1)):
                    err = (t1.grad.float() - t2.grad.float()).abs().max().item()
                    rel = err / (t1.grad.float().abs().max().item() + 1e-6)
                    self.assertTrue(err < tol or rel < 3e-2)

    def test_householder_scan_exact(self):
        dev = torch.device("cuda")
        torch.manual_seed(99)
        for seq_len in (1, 13, 32, 70, 260):
            bs, heads = 2, 3
            a0 = ledger.l2n(torch.randn(bs, heads, seq_len, 2, 8, device=dev)).detach()
            b0 = ledger.l2n(torch.randn(bs, heads, seq_len, 2, 8, device=dev)).detach()
            a1, b1 = a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
            a2, b2 = a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)

            p1 = ledger.prefix_product(ledger.householder_pairs(a1, b1))
            p2 = K.householder_scan_cuda(a2, b2)
            self.assertLess((p1 - p2).abs().max().item(), 5e-5)

            grad_out = torch.randn_like(p1)
            (p1 * grad_out).sum().backward()
            (p2 * grad_out).sum().backward()
            self.assertTrue(torch.allclose(a1.grad, a2.grad, atol=5e-4, rtol=2e-3))
            self.assertTrue(torch.allclose(b1.grad, b2.grad, atol=5e-4, rtol=2e-3))

    def test_fused_ops_exact(self):
        dev = torch.device("cuda")
        torch.manual_seed(555)
        for dh in (32, 64):
            for dtype, tol, btol in ((torch.float32, 2e-5, 5e-4), (torch.bfloat16, 3e-2, 1e-1)):
                bs, seq_len, heads, dw = 2, 70, 3, 32
                d = heads * dh

                ab0 = torch.randn(bs, seq_len, heads * 32, device=dev)
                ab1, ab2 = ab0.clone().requires_grad_(True), ab0.clone().requires_grad_(True)
                n1 = ledger.l2n(ab1.reshape(bs, seq_len, heads, 2, 2, 8).transpose(1, 2))
                a1, b1 = n1[..., 0, :], n1[..., 1, :]
                a2, b2 = K.ab_l2n_split(ab2, heads)
                self.assertLess((a1 - a2).abs().max().item(), 1e-5)
                self.assertLess((b1 - b2).abs().max().item(), 1e-5)
                ga, gb = torch.randn_like(a1), torch.randn_like(b1)
                (a1 * ga + b1 * gb).sum().backward()
                (a2 * ga + b2 * gb).sum().backward()
                self.assertLess((ab1.grad - ab2.grad).abs().max().item(), 2e-5)

                z0 = torch.randn(bs, seq_len, 3 * d, device=dev, dtype=dtype)
                w0 = torch.randn(bs, seq_len, heads * dw, device=dev, dtype=dtype)
                l0 = torch.randn(bs, seq_len, heads, device=dev, dtype=dtype)
                p0 = torch.randn(bs, heads, seq_len, 8, 8, device=dev) * 0.3
                p1 = [t.clone().requires_grad_(True) for t in (z0, w0, l0, p0)]
                p2 = [t.clone().requires_grad_(True) for t in (z0, w0, l0, p0)]
                q1, k1, v1 = (t.reshape(bs, seq_len, heads, dh).transpose(1, 2) for t in p1[0].chunk(3, -1))
                loc1 = (p1[3].transpose(-1, -2) @ v1[..., :8].float().unsqueeze(-1)).squeeze(-1)
                vals1 = torch.cat([loc1.to(dtype), v1[..., 8:], v1[..., :8]], dim=-1)
                wn1 = ledger.l2n(p1[1].float().reshape(bs, seq_len, heads, dw).transpose(1, 2))
                lg1 = p1[2].float().transpose(1, 2)
                q2, k2, vals2, wn2, lg2 = K.ledger_prep(*p2, heads, dh, dw)
                for x1, x2 in zip((q1, k1, vals1, wn1, lg1), (q2, k2, vals2, wn2, lg2)):
                    self.assertLess((x1.float() - x2.float()).abs().max().item(), tol)
                gs = [torch.randn_like(t) for t in (q1, k1, vals1, wn1, lg1)]
                sum((x.float() * g.float()).sum() for x, g in zip((q1, k1, vals1, wn1, lg1), gs)).backward()
                sum((x.float() * g.float()).sum() for x, g in zip((q2, k2, vals2, wn2, lg2), gs)).backward()
                for t1, t2 in zip(p1, p2):
                    self.assertLess((t1.grad.float() - t2.grad.float()).abs().max().item(), btol)

                ow1 = [t.clone().requires_grad_(True) for t in (z0, w0, l0)]
                ow2 = [t.clone().requires_grad_(True) for t in (z0, w0, l0)]
                oq1, ok1, ov1 = (t.reshape(bs, seq_len, heads, dh).transpose(1, 2) for t in ow1[0].chunk(3, -1))
                own1 = ledger.l2n(ow1[1].float().reshape(bs, seq_len, heads, dw).transpose(1, 2))
                olg1 = ow1[2].float().transpose(1, 2)
                oq2, ok2, ov2, own2, olg2 = K.ow_ledger_prep(*ow2, heads, dh, dw)
                for x1, x2 in zip((oq1, ok1, ov1, own1, olg1), (oq2, ok2, ov2, own2, olg2)):
                    self.assertLess((x1.float() - x2.float()).abs().max().item(), tol)
                ogs = [torch.randn_like(t) for t in (oq1, ok1, ov1, own1, olg1)]
                sum((x.float() * g.float()).sum() for x, g in zip((oq1, ok1, ov1, own1, olg1), ogs)).backward()
                sum((x.float() * g.float()).sum() for x, g in zip((oq2, ok2, ov2, own2, olg2), ogs)).backward()
                for t1, t2 in zip(ow1, ow2):
                    self.assertLess((t1.grad.float() - t2.grad.float()).abs().max().item(), btol)

                for has_fr in (True, False):
                    y0 = torch.randn(bs, heads, seq_len, dh + 8, device=dev, dtype=dtype)
                    fr0 = torch.randn(heads, 8, device=dev) if has_fr else None
                    tg0 = torch.randn(bs, seq_len, heads, device=dev, dtype=dtype)
                    g0 = torch.randn(bs, seq_len, d, device=dev, dtype=dtype)
                    e1 = [t.clone().requires_grad_(True) if t is not None else None for t in (y0, p0, fr0, tg0, g0)]
                    e2 = [t.clone().requires_grad_(True) if t is not None else None for t in (y0, p0, fr0, tg0, g0)]
                    rot1 = e1[0][..., :8].float()
                    if has_fr:
                        rot1 = rot1 + e1[2][None, :, None, :]
                    rot1 = (e1[1] @ rot1.unsqueeze(-1)).squeeze(-1)
                    tg1 = e1[3].float().sigmoid().transpose(1, 2).unsqueeze(-1)
                    rd1 = torch.lerp(e1[0][..., dh:].float(), rot1, tg1)
                    ym1 = torch.cat([rd1.to(dtype), e1[0][..., 8:dh]], dim=-1).transpose(1, 2).reshape(bs, seq_len, d)
                    o1 = (ym1.float() * e1[4].float().sigmoid()).to(dtype)
                    o2 = K.ledger_epilogue(*e2, heads, dh)
                    self.assertLess((o1.float() - o2.float()).abs().max().item(), tol)
                    go = torch.randn_like(o1)
                    (o1.float() * go.float()).sum().backward()
                    (o2.float() * go.float()).sum().backward()
                    for t1, t2 in zip(e1, e2):
                        if t1 is None:
                            continue
                        err = (t1.grad.float() - t2.grad.float()).abs().max().item()
                        rel = err / (t1.grad.float().abs().max().item() + 1e-6)
                        self.assertTrue(err < btol or rel < 3e-2)

                o0 = torch.randn(bs, seq_len, heads, dh, device=dev, dtype=dtype)
                ow0 = torch.randn(dh, device=dev) + 1.0
                gg0 = torch.randn(bs, seq_len, d, device=dev, dtype=dtype)
                s1 = [t.clone().requires_grad_(True) for t in (o0, ow0, gg0)]
                s2 = [t.clone().requires_grad_(True) for t in (o0, ow0, gg0)]
                y1 = (F.rms_norm(s1[0].float(), (dh,), s1[1].float(), 1e-6) * F.silu(s1[2].float()).view(bs, seq_len, heads, dh)).reshape(bs, seq_len, d).to(dtype)
                y2 = K.onorm_silu_gate(*s2)
                self.assertLess((y1.float() - y2.float()).abs().max().item(), tol * 2)
                go = torch.randn_like(y1)
                (y1.float() * go.float()).sum().backward()
                (y2.float() * go.float()).sum().backward()
                for t1, t2 in zip(s1, s2):
                    err = (t1.grad.float() - t2.grad.float()).abs().max().item()
                    rel = err / (t1.grad.float().abs().max().item() + 1e-6)
                    self.assertTrue(err < btol * 2 or rel < 3e-2)

                yt0 = torch.randn(bs, heads, seq_len, dh, device=dev, dtype=dtype)
                gt0 = torch.randn(bs, seq_len, d, device=dev, dtype=dtype)
                m1 = [t.clone().requires_grad_(True) for t in (yt0, gt0)]
                m2 = [t.clone().requires_grad_(True) for t in (yt0, gt0)]
                r1 = (m1[0].transpose(1, 2).reshape(bs, seq_len, d).float() * m1[1].float().sigmoid()).to(dtype)
                r2 = K.transpose_mul_sigmoid(*m2)
                self.assertLess((r1.float() - r2.float()).abs().max().item(), tol)
                go = torch.randn_like(r1)
                (r1.float() * go.float()).sum().backward()
                (r2.float() * go.float()).sum().backward()
                for t1, t2 in zip(m1, m2):
                    self.assertLess((t1.grad.float() - t2.grad.float()).abs().max().item(), btol)

    def test_patch_model_end_to_end_parity_and_graph(self):
        dev = torch.device("cuda")
        torch.manual_seed(909)
        for arch in ("wsn", "GGWSGGES", "hybrid"):
            for seq_len, batch_size in ((64, 2), (128, 4)):
                m_ref = models.build(arch, 256, 4, 1_500_000, vocab=64).to(dev)
                m_fast = models.build(arch, 256, 4, 1_500_000, vocab=64).to(dev)
                if arch in ("wsn", "GGWSGGES"):
                    for m in (m_ref, m_fast):
                        for blk in m.blocks:
                            if isinstance(blk.mix, ledger.LedgerAttention) and hasattr(blk.mix, "ab"):
                                blk.mix.ab = ledger.ConstantLerp(blk.mix.ab, blk.mix.heads, 0.35)
                m_fast.load_state_dict(m_ref.state_dict())
                K.patch_model(m_fast)

                toks = torch.randint(0, 64, (batch_size, seq_len), device=dev)
                tgts = torch.randint(0, 64, (batch_size, seq_len), device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss1 = F.cross_entropy(m_ref(tokens=toks)["logits"].float().view(-1, 64), tgts.view(-1))
                    loss2 = F.cross_entropy(m_fast(tokens=toks)["logits"].float().view(-1, 64), tgts.view(-1))
                self.assertLess(abs(loss1.item() - loss2.item()), 1e-2)
                loss1.backward()
                loss2.backward()
                for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_fast.named_parameters()):
                    self.assertEqual(n1, n2)
                    self.assertIsNotNone(p2.grad, n2)
                    err = (p1.grad.float() - p2.grad.float()).abs().max().item()
                    rel = err / (p1.grad.float().abs().max().item() + 1e-4)
                    self.assertTrue(err < 5e-2 or rel < 6e-2, f"{arch} {n1}: err={err:.4f} rel={rel:.4f}")

        m_g = models.build("GGWSGGES", 256, 4, 1_500_000, vocab=64).to(dev)
        for blk in m_g.blocks:
            if isinstance(blk.mix, ledger.LedgerAttention) and hasattr(blk.mix, "ab"):
                blk.mix.ab = ledger.ConstantLerp(blk.mix.ab, blk.mix.heads, 0.35)
        K.patch_model(m_g)
        toks = torch.randint(0, 64, (8, 128), device=dev)
        tgts = torch.randint(0, 64, (8, 128), device=dev)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                m_g.zero_grad(set_to_none=False)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(m_g(tokens=toks)["logits"].view(-1, 64), tgts.view(-1))
                loss.backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            m_g.zero_grad(set_to_none=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss_g = F.cross_entropy(m_g(tokens=toks)["logits"].view(-1, 64), tgts.view(-1))
            loss_g.backward()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(loss_g).item())

    def test_flash_swa_fp32_bf16_gqa_and_phrase_wsn(self):
        dev = torch.device("cuda")
        torch.manual_seed(4242)

        for dtype, ftol, btol in ((torch.float32, 2e-5, 2e-4), (torch.bfloat16, 2e-2, 4e-2)):
            for hq, hkv, dh, seq_len, window in ((4, 4, 32, 137, 48), (8, 2, 64, 193, 64), (8, 2, 64, 128, 512)):
                q1 = torch.randn(2, hq, seq_len, dh, device=dev, dtype=dtype, requires_grad=True)
                k1 = torch.randn(2, hkv, seq_len, dh, device=dev, dtype=dtype, requires_grad=True)
                v1 = torch.randn(2, hkv, seq_len, dh, device=dev, dtype=dtype, requires_grad=True)
                q2 = q1.detach().clone().requires_grad_(True)
                k2 = k1.detach().clone().requires_grad_(True)
                v2 = v1.detach().clone().requires_grad_(True)
                dout = torch.randn_like(q1)

                o_ref = K.sliding_window_attention_ref(q1, k1, v1, window)
                o_cuda = K.flash_swa(q2, k2, v2, window)
                self.assertLess((o_ref.float() - o_cuda.float()).abs().max().item(), ftol)

                o_ref.backward(dout)
                o_cuda.backward(dout)
                for g1, g2 in ((q1.grad, q2.grad), (k1.grad, k2.grad), (v1.grad, v2.grad)):
                    self.assertLess((g1.float() - g2.float()).abs().max().item(), btol)

        m_ref = ledger.build_phrase_model(
            "GGWSGGES", 256, 4, 2_000_000, window=4, damp=0.35, swa_window=64, qk_norm_ledger=True, vocab=64
        ).to(dev)
        m_fast = ledger.build_phrase_model(
            "GGWSGGES", 256, 4, 2_000_000, window=4, damp=0.35, swa_window=64, qk_norm_ledger=True, vocab=64
        ).to(dev)
        m_fast.load_state_dict(m_ref.state_dict())
        K.patch_model(m_fast)

        toks = torch.randint(0, 64, (2, 130), device=dev)
        tgts = torch.randint(0, 64, (2, 130), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l1 = F.cross_entropy(m_ref(tokens=toks)["logits"].float().view(-1, 64), tgts.view(-1))
            l2 = F.cross_entropy(m_fast(tokens=toks)["logits"].float().view(-1, 64), tgts.view(-1))
        self.assertLess(abs(l1.item() - l2.item()), 1e-2)
        l1.backward()
        l2.backward()
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_fast.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertIsNotNone(p2.grad, n2)
            err = (p1.grad.float() - p2.grad.float()).abs().max().item()
            rel = err / (p1.grad.float().abs().max().item() + 1e-4)
            self.assertTrue(err < 5e-2 or rel < 6e-2, f"phrase_wsn {n1}: err={err:.4f} rel={rel:.4f}")

        m_g = ledger.build_phrase_model(
            "GGWSGGES", 256, 4, 2_000_000, window=4, damp=0.35, swa_window=64, qk_norm_ledger=True, vocab=64
        ).to(dev)
        K.patch_model(m_g)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                m_g.zero_grad(set_to_none=False)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = F.cross_entropy(m_g(tokens=toks)["logits"].view(-1, 64), tgts.view(-1))
                lg.backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            m_g.zero_grad(set_to_none=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = F.cross_entropy(m_g(tokens=toks)["logits"].view(-1, 64), tgts.view(-1))
            lg.backward()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(lg).item())


if __name__ == "__main__":
    unittest.main()
