"""Autoregressive incremental inference cache with O(1) Ledger frame updates and KV eviction."""

import math

import torch
import torch.nn.functional as F

from . import ledger, models


class GDNState:
    def __init__(self, batch_size: int, heads: int, dh: int, device, dtype):
        d = heads * dh
        self.conv_buf = torch.zeros((batch_size, 3 * d, 3), device=device, dtype=dtype)
        self.S = torch.zeros((batch_size, heads, dh, dh), device=device, dtype=torch.float32)

    def nbytes(self) -> int:
        return self.conv_buf.numel() * self.conv_buf.element_size() + self.S.numel() * self.S.element_size()


class PlainKVState:
    """Incremental KV cache for standard attention blocks."""

    def __init__(self, batch_size: int, heads: int, dh: int, max_len: int, device, dtype):
        self.k = torch.empty((batch_size, heads, max_len, dh), device=device, dtype=dtype)
        self.v = torch.empty((batch_size, heads, max_len, dh), device=device, dtype=dtype)
        self.length = 0

    def nbytes(self) -> int:
        return 2 * self.k[:, :, : self.length].numel() * self.k.element_size()


class SlidingWindowKVState:
    """Fixed-size O(window * kv_heads) circular ring buffer for SlidingWindowAttention."""

    def __init__(self, batch_size: int, qkv_dim: int, kv_heads: int, dh: int, window: int, device, dtype):
        self.window = int(window)
        self.conv_buf = torch.zeros((batch_size, qkv_dim, 3), device=device, dtype=dtype)
        self.k = torch.empty((batch_size, kv_heads, self.window, dh), device=device, dtype=dtype)
        self.v = torch.empty((batch_size, kv_heads, self.window, dh), device=device, dtype=dtype)
        self.length = 0
        self.write_pos = 0

    def nbytes(self) -> int:
        live = min(self.length, self.window)
        c = self.conv_buf.numel() * self.conv_buf.element_size()
        kv = 2 * self.k[:, :, :live].numel() * self.k.element_size()
        return c + kv


class LedgerKVState:
    """O(1)-frame and survival-evicting KV cache for LedgerAttention."""

    def __init__(
        self,
        batch_size: int,
        heads: int,
        dh: int,
        dw: int,
        dt: int,
        max_len: int,
        device,
        dtype,
        *,
        overwrite_only: bool = False,
        tau: float = 0.0,
        compact: bool = False,
    ):
        if compact and batch_size != 1:
            raise ValueError("compact=True requires batch_size=1")
        d = heads * dh
        self.B, self.H, self.dh, self.dw, self.dt = batch_size, heads, dh, dw, dt
        self.dv = dh if overwrite_only else dh + dt
        self.overwrite_only = overwrite_only
        self.tau = float(tau)
        self.log_tau = math.log(tau) if tau > 0.0 else float("-inf")
        self.compact = compact
        self.conv_buf = torch.zeros((batch_size, 3 * d, 3), device=device, dtype=dtype)
        self.P = (
            None
            if overwrite_only
            else torch.eye(dt, device=device, dtype=torch.float32).expand(batch_size, heads, dt, dt).clone()
        )
        self.step = 0
        self.total_live_steps = 0
        self.total_possible_steps = 0

        if compact:
            self.k_h = [torch.empty((0, dh), device=device, dtype=dtype) for _ in range(heads)]
            self.v_h = [torch.empty((0, self.dv), device=device, dtype=dtype) for _ in range(heads)]
            self.w_h = [torch.empty((0, dw), device=device, dtype=torch.float32) for _ in range(heads)]
            self.s_h = [torch.empty((0,), device=device, dtype=torch.float32) for _ in range(heads)]
        else:
            self.k = torch.empty((batch_size, heads, max_len, dh), device=device, dtype=dtype)
            self.v = torch.empty((batch_size, heads, max_len, self.dv), device=device, dtype=dtype)
            self.w = torch.empty((batch_size, heads, max_len, dw), device=device, dtype=torch.float32)
            self.log_surv = torch.full((batch_size, heads, max_len), float("-inf"), device=device, dtype=torch.float32)
            self.alive = torch.zeros((batch_size, heads, max_len), device=device, dtype=torch.bool)

    def current_live_count(self) -> int:
        if self.compact:
            return sum(t.shape[0] for t in self.s_h)
        return int(self.alive[:, :, : self.step].sum().item())

    def current_retention(self) -> float:
        denom = self.B * self.H * max(1, self.step)
        return self.current_live_count() / denom

    def mean_retention(self) -> float:
        if self.total_possible_steps == 0:
            return 1.0
        return self.total_live_steps / self.total_possible_steps

    def nbytes(self) -> int:
        base = self.conv_buf.numel() * self.conv_buf.element_size()
        if self.P is not None:
            base += self.P.numel() * self.P.element_size()
        if self.compact:
            kv = sum(
                t.numel() * t.element_size()
                for lst in (self.k_h, self.v_h, self.w_h, self.s_h)
                for t in lst
            )
            return base + kv
        live = self.current_live_count()
        es_kv = self.k.element_size()
        per_entry = (self.dh + self.dv) * es_kv + (self.dw + 1) * 4
        return base + live * per_entry


def _step_gdn(mix: models.GatedDeltaNet, x_t: torch.Tensor, state: GDNState) -> torch.Tensor:
    b, _, d = x_t.shape
    heads, dh = mix.H, mix.dh
    proj = mix.qkv(x_t).transpose(1, 2)
    window = torch.cat([state.conv_buf, proj.to(state.conv_buf.dtype)], dim=-1)
    state.conv_buf = window[..., 1:]
    qkv_t = F.silu((window * mix.conv.weight.squeeze(1).to(window.dtype)).sum(dim=-1))
    q, k, v = (t.reshape(b, heads, dh) for t in qkv_t.chunk(3, -1))
    with torch.autocast(x_t.device.type, enabled=False):
        q_f = models.l2n(q.float())
        k_f = models.l2n(k.float())
        v_f = v.float()
        bl, al = mix.ab(x_t[:, 0]).float().chunk(2, -1)
        beta = torch.sigmoid(bl) * 2.0
        alpha = torch.exp(-mix.A_log.exp() * F.softplus(al + mix.dt_bias))
        s_mat = state.S
        k_s = torch.einsum("bhd,bhde->bhe", k_f, s_mat)
        u = beta.unsqueeze(-1) * (v_f - alpha.unsqueeze(-1) * k_s)
        s_new = alpha[:, :, None, None] * s_mat + torch.einsum("bhd,bhe->bhde", k_f, u)
        state.S = s_new
        o = torch.einsum("bhd,bhde->bhe", q_f, s_new)
    o = mix.onorm(o.to(x_t.dtype))
    o = o * F.silu(mix.gate(x_t[:, 0])).view(b, heads, dh)
    return mix.out(o.reshape(b, 1, d))


def _step_std_attn(mix: models.StandardAttention, x_t: torch.Tensor, state: PlainKVState) -> torch.Tensor:
    b, _, d = x_t.shape
    heads = mix.heads
    dh = d // heads
    q, k, v = (t.reshape(b, heads, 1, dh) for t in mix.qkv(x_t[:, 0]).chunk(3, -1))
    pos = state.length
    if mix.rope is not None:
        c = mix.rope.cos[pos : pos + 1].to(q.dtype)
        s = mix.rope.sin[pos : pos + 1].to(q.dtype)
        q1, q2 = q[..., ::2], q[..., 1::2]
        q = torch.stack([q1 * c - q2 * s, q1 * s + q2 * c], -1).flatten(-2)
        k1, k2 = k[..., ::2], k[..., 1::2]
        k = torch.stack([k1 * c - k2 * s, k1 * s + k2 * c], -1).flatten(-2)
    state.k[:, :, pos : pos + 1] = k
    state.v[:, :, pos : pos + 1] = v
    state.length = pos + 1
    y = F.scaled_dot_product_attention(
        q, state.k[:, :, : state.length], state.v[:, :, : state.length], is_causal=False
    )
    y = y.transpose(1, 2).reshape(b, 1, d)
    if mix.gate is not None:
        y = y * mix.gate(x_t).sigmoid()
    return mix.out(y)


def _step_swa(mix: models.SlidingWindowAttention, x_t: torch.Tensor, state: SlidingWindowKVState) -> torch.Tensor:
    b, _, d = x_t.shape
    proj = mix.qkv(x_t).transpose(1, 2)
    win = torch.cat([state.conv_buf, proj.to(state.conv_buf.dtype)], dim=-1)
    state.conv_buf = win[..., 1:]
    z_t = (win * mix.conv.weight.squeeze(1).to(win.dtype)).sum(dim=-1)
    q_raw, k_raw, v_raw = z_t.split([d, mix.kv_dim, mix.kv_dim], dim=-1)
    q = q_raw.reshape(b, mix.heads, 1, mix.dh)
    k = k_raw.reshape(b, mix.kv_heads, 1, mix.dh)
    v = v_raw.reshape(b, mix.kv_heads, 1, mix.dh)
    if mix.q_norm is not None:
        q, k = mix.q_norm(q).to(v.dtype), mix.k_norm(k).to(v.dtype)

    slot = state.write_pos
    state.k[:, :, slot : slot + 1] = k.to(state.k.dtype)
    state.v[:, :, slot : slot + 1] = v.to(state.v.dtype)
    state.write_pos = (slot + 1) % state.window
    state.length += 1
    live = min(state.length, state.window)
    y = F.scaled_dot_product_attention(
        q.to(state.k.dtype),
        state.k[:, :, :live],
        state.v[:, :, :live],
        is_causal=False,
        enable_gqa=(mix.kv_heads != mix.heads),
    )
    y = y.transpose(1, 2).reshape(b, 1, d)
    return mix.out(y.to(x_t.dtype) * mix.gate(x_t).sigmoid())


def _step_ledger_full(mix: ledger.LedgerAttention, x_t: torch.Tensor, events_t, state: LedgerKVState) -> torch.Tensor:
    b, _, d = x_t.shape
    heads, dh, dt, dw = mix.heads, mix.dh, mix.dt, mix.dw
    scale = 1.0 / math.sqrt(dh)

    proj = mix.qkv(x_t).transpose(1, 2)
    window = torch.cat([state.conv_buf, proj.to(state.conv_buf.dtype)], dim=-1)
    state.conv_buf = window[..., 1:]
    z_t = (window * mix.conv.weight.squeeze(1).to(window.dtype)).sum(dim=-1)
    q_t, k_t, v_t = (t.reshape(b, heads, dh) for t in z_t.chunk(3, -1))
    if mix.q_norm is not None:
        q_t = mix.q_norm(q_t)
        k_t = mix.k_norm(k_t)

    w_raw = mix.wk(x_t[:, 0]).reshape(b, heads, dw)
    lam_raw = mix.lam(x_t[:, 0])
    ab_ctx = mix.ab(x_t[:, 0]) if (events_t is None and not mix.overwrite_only) else None

    with torch.autocast(x_t.device.type, enabled=False):
        w_t = ledger.l2n(w_raw.float())
        logits_t = lam_raw.float()
        alpha_t = torch.sigmoid(logits_t)
        log_sig_t = F.logsigmoid(logits_t)

        if mix.overwrite_only:
            val_t = v_t
        else:
            ab_t = mix.ab(events_t[:, 0].float()) if events_t is not None else ab_ctx.float()
            normals = ledger.l2n(ab_t.reshape(b, heads, 2, 2, dt))
            t_mat = ledger.householder_pairs(normals[..., 0, :], normals[..., 1, :])
            p_t = t_mat @ state.P
            state.P = p_t
            local_t = (p_t.transpose(-1, -2) @ v_t[..., :dt].float().unsqueeze(-1)).squeeze(-1)
            val_t = torch.cat([local_t.to(v_t.dtype), v_t[..., dt:], v_t[..., :dt]], dim=-1)

        if state.compact:
            y_heads = []
            for h in range(heads):
                kh, vh, wh, sh = state.k_h[h], state.v_h[h], state.w_h[h], state.s_h[h]
                if sh.numel() > 0:
                    sim = (wh @ w_t[0, h]).clamp(0.0, 1.0).pow(4)
                    ld = torch.log1p(-(alpha_t[0, h] * sim).clamp_max(1.0 - 1e-6))
                    sh = sh + ld
                    if state.tau > 0.0:
                        keep = sh >= state.log_tau
                        if not keep.all():
                            kh, vh, wh, sh = kh[keep], vh[keep], wh[keep], sh[keep]
                kh = torch.cat([kh, k_t[0, h : h + 1]], dim=0)
                vh = torch.cat([vh, val_t[0, h : h + 1]], dim=0)
                wh = torch.cat([wh, w_t[0, h : h + 1]], dim=0)
                sh = torch.cat([sh, log_sig_t[0, h : h + 1]], dim=0)

                scores = (kh @ q_t[0, h]).float() * scale + sh
                probs = F.softmax(scores, dim=0).to(vh.dtype)
                y_heads.append(probs @ vh)

                if state.tau > 0.0 and sh[-1] < state.log_tau and sh.numel() > 1:
                    kh, vh, wh, sh = kh[:-1], vh[:-1], wh[:-1], sh[:-1]
                state.k_h[h], state.v_h[h], state.w_h[h], state.s_h[h] = kh, vh, wh, sh

            y = torch.stack(y_heads, dim=0).unsqueeze(0)
            state.step += 1
            state.total_live_steps += state.current_live_count()
            state.total_possible_steps += heads * state.step
        else:
            pos = state.step
            if pos > 0:
                w_prev = state.w[:, :, :pos]
                sim = torch.einsum("bhnd,bhd->bhn", w_prev, w_t).clamp(0.0, 1.0).pow(4)
                ld = torch.log1p(-(alpha_t.unsqueeze(-1) * sim).clamp_max(1.0 - 1e-6))
                s_prev = state.log_surv[:, :, :pos] + ld
                if state.tau > 0.0:
                    dead = s_prev < state.log_tau
                    s_prev = s_prev.masked_fill(dead, float("-inf"))
                    state.alive[:, :, :pos] &= ~dead
                state.log_surv[:, :, :pos] = s_prev

            state.k[:, :, pos] = k_t
            state.v[:, :, pos] = val_t
            state.w[:, :, pos] = w_t
            state.log_surv[:, :, pos] = log_sig_t
            state.alive[:, :, pos] = True
            state.step = pos + 1

            k_all = state.k[:, :, : state.step]
            v_all = state.v[:, :, : state.step]
            bias = state.log_surv[:, :, : state.step]
            q_dtype = state.k.dtype
            y = F.scaled_dot_product_attention(
                q_t.to(q_dtype).unsqueeze(2),
                k_all,
                v_all,
                attn_mask=bias.unsqueeze(2).to(q_dtype),
                is_causal=False,
            ).squeeze(2)

            if state.tau > 0.0:
                dead_cur = (log_sig_t < state.log_tau) & (state.alive[:, :, : state.step].sum(-1) > 1)
                if dead_cur.any():
                    state.log_surv[:, :, pos] = torch.where(
                        dead_cur, torch.full_like(log_sig_t, float("-inf")), log_sig_t
                    )
                    state.alive[:, :, pos] = ~dead_cur

            state.total_live_steps += state.current_live_count()
            state.total_possible_steps += b * heads * state.step

        if mix.overwrite_only:
            out_y = y
        else:
            rotated = y[..., :dt].float()
            if mix.frame is not None:
                rotated = rotated + mix.frame[None, :, :]
            rotated = (p_t @ rotated.unsqueeze(-1)).squeeze(-1)
            gate = mix.tgate(x_t[:, 0]).float().sigmoid().unsqueeze(-1)
            read = torch.lerp(y[..., dh:].float(), rotated, gate)
            out_y = torch.cat([read.to(y.dtype), y[..., dt:dh]], dim=-1)

    return mix.out(out_y.reshape(b, 1, d) * mix.gate(x_t).sigmoid())


class ModelCache:
    """Reference PyTorch incremental inference cache for Model or PhraseEventModel."""

    def __init__(self, model, batch_size: int, max_len: int, device, dtype, *, tau: float = 0.0, compact: bool = False):
        self.wrapper = model if isinstance(model, ledger.PhraseEventModel) else None
        self.model = model.base if self.wrapper is not None else model
        self.B = batch_size
        self.max_len = max_len
        self.pos = 0
        self.tau = tau
        self.compact = compact
        self.prev_cont = None
        if self.wrapper is not None:
            w = self.wrapper.phrase.window
            self.phrase_buf = torch.zeros((batch_size, self.model.d, w - 1), device=device, dtype=dtype)
            self.phrase_diff_buf = torch.zeros((batch_size, self.model.d, w - 1), device=device, dtype=dtype)
        else:
            self.phrase_buf = None
            self.phrase_diff_buf = None
        self.states = []
        for block in self.model.blocks:
            mix = block.mix
            if isinstance(mix, models.GatedDeltaNet):
                self.states.append(GDNState(batch_size, mix.H, mix.dh, device, dtype))
            elif isinstance(mix, models.StandardAttention):
                self.states.append(PlainKVState(batch_size, mix.heads, self.model.d // mix.heads, max_len, device, dtype))
            elif isinstance(mix, models.SlidingWindowAttention):
                self.states.append(
                    SlidingWindowKVState(batch_size, mix.qkv_dim, mix.kv_heads, mix.dh, mix.window, device, dtype)
                )
            elif isinstance(mix, ledger.LedgerAttention):
                self.states.append(
                    LedgerKVState(
                        batch_size, mix.heads, mix.dh, mix.dw, mix.dt, max_len, device, dtype,
                        overwrite_only=mix.overwrite_only, tau=tau, compact=compact,
                    )
                )
            else:
                raise ValueError(f"Unsupported mixer {type(mix)}")

    def _step_phrase(self, e_t: torch.Tensor, buf_attr: str) -> torch.Tensor:
        pe = self.wrapper.phrase
        h_norm = pe.in_norm(e_t)
        buf = getattr(self, buf_attr)
        win = torch.cat([buf, h_norm.transpose(1, 2).to(buf.dtype)], dim=-1)
        setattr(self, buf_attr, win[..., 1:])
        conv_out = F.conv1d(win, pe.conv.weight.to(win.dtype), pe.conv.bias.to(win.dtype)).transpose(1, 2)
        u, v = conv_out.chunk(2, dim=-1)
        return pe.out_norm(h_norm + pe.proj(F.silu(u) * v).to(h_norm.dtype))

    def ledger_states(self):
        return [s for s in self.states if isinstance(s, LedgerKVState)]

    def total_cache_bytes(self) -> int:
        extra = 0
        if self.phrase_buf is not None:
            extra = self.phrase_buf.numel() * self.phrase_buf.element_size()
        return extra + sum(s.nbytes() for s in self.states)

    def ledger_retention_stats(self) -> dict:
        ls = self.ledger_states()
        if not ls:
            return {"final_retention": 1.0, "mean_retention": 1.0}
        return {
            "final_retention": sum(s.current_retention() for s in ls) / len(ls),
            "mean_retention": sum(s.mean_retention() for s in ls) / len(ls),
        }

    @torch.inference_mode()
    def step(self, token=None, cont=None) -> torch.Tensor:
        if self.pos >= self.max_len:
            raise IndexError(f"Decode position {self.pos} exceeds max_len={self.max_len}")
        self.pos += 1
        if token is not None:
            if token.dim() == 1:
                token = token.unsqueeze(1)
            x = self.model.emb(token)
            ev = self._step_phrase(x, "phrase_buf") if self.wrapper is not None else x
            sources = {"inputs": ev, "changes": ev}
        else:
            if cont.dim() == 2:
                cont = cont.unsqueeze(1)
            x = self.model.cin(cont)
            diff = torch.zeros_like(cont) if self.prev_cont is None else (cont - self.prev_cont)
            self.prev_cont = cont
            ev = self._step_phrase(x, "phrase_buf") if self.wrapper is not None else x
            ev_diff = self.model.cin(diff)
            if self.wrapper is not None and any(b.source == "changes" for b in self.model.blocks):
                ev_diff = self._step_phrase(ev_diff, "phrase_diff_buf")
            sources = {"inputs": ev, "changes": ev_diff}

        for block, state in zip(self.model.blocks, self.states):
            h = block.n1(x)
            mix = block.mix
            if isinstance(mix, models.GatedDeltaNet):
                delta = _step_gdn(mix, h, state)
            elif isinstance(mix, models.StandardAttention):
                delta = _step_std_attn(mix, h, state)
            elif isinstance(mix, models.SlidingWindowAttention):
                delta = _step_swa(mix, h, state)
            elif isinstance(mix, ledger.LedgerAttention):
                events_t = sources[block.source] if block.source else None
                delta = _step_ledger_full(mix, h, events_t, state)
            else:
                raise ValueError(type(mix))
            x = x + delta
            x = x + block.mlp(block.n2(x))

        h = self.model.norm(x)
        if token is not None:
            return F.linear(h, self.model.emb.weight)[:, 0]
        return self.model.cout(h)[:, 0]
