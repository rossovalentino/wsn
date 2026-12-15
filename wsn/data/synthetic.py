"""Synthetic sequence benchmarks: MQAR, S_n word problems, Joint, TextWorld-lite, and 2D physics."""

import itertools
import os
import random

import numpy as np
import torch

from .code_lm import CACHE


def _group(n: int):
    perms = list(itertools.permutations(range(n)))
    idx = {p: i for i, p in enumerate(perms)}
    mul = torch.tensor([[idx[tuple(a[b[i]] for i in range(n))] for b in perms] for a in perms])
    return mul, idx[tuple(range(n))], len(perms)


_GROUPS = {}


def perm_batch(n: int, batch_size: int, seq_len: int, dev="cuda", gen=None):
    """S_n word problem: x = [BOS, g_1..g_L], y_t = g_t o ... o g_1."""
    if n not in _GROUPS:
        _GROUPS[n] = _group(n)
    mul, identity, order = _GROUPS[n]
    g = torch.randint(0, order, (batch_size, seq_len), generator=gen)
    st = torch.zeros(batch_size, seq_len, dtype=torch.long)
    cur = torch.full((batch_size,), identity, dtype=torch.long)
    for t in range(seq_len):
        cur = mul[g[:, t], cur]
        st[:, t] = cur
    x = torch.cat([torch.full((batch_size, 1), order), g], 1)
    y = torch.cat([torch.full((batch_size, 1), -100), st], 1)
    return x.to(dev), y.to(dev)


def mqar_batch(batch_size: int, seq_len: int, n_pairs: int, vocab: int = 1024, dev="cuda", gen=None):
    """Multi-query associative recall."""
    half = vocab // 2
    keys = torch.stack([torch.randperm(half - 1, generator=gen)[:n_pairs] + 1 for _ in range(batch_size)])
    vals = torch.randint(half, vocab, (batch_size, n_pairs), generator=gen)
    x = torch.zeros(batch_size, seq_len, dtype=torch.long)
    x[:, 0 : 2 * n_pairs : 2] = keys
    x[:, 1 : 2 * n_pairs : 2] = vals
    nslots = (seq_len - 2 * n_pairs) // 2
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    for b in range(batch_size):
        slots = torch.randperm(nslots, generator=gen)[:n_pairs] * 2 + 2 * n_pairs
        order = torch.randperm(n_pairs, generator=gen)
        x[b, slots] = keys[b, order]
        x[b, slots + 1] = vals[b, order]
        y[b, slots] = vals[b, order]
    return x.to(dev), y.to(dev)


KEYS = 6
WRITE = 6
CURRENT = WRITE + 6 * KEYS
ORIGINAL = CURRENT + KEYS
JOINT_VOCAB = ORIGINAL + KEYS


def joint_labels(x: torch.Tensor):
    """Exact CPU oracle tracking current transformed state and last raw write per key."""
    if 3 not in _GROUPS:
        _GROUPS[3] = _group(3)
    mul, _, _ = _GROUPS[3]
    length = x.shape[1]
    event = x < WRITE
    key = ((x - CURRENT) % KEYS).unsqueeze(-1)
    writes = ((x - WRITE) // 6).unsqueeze(-1) == torch.arange(KEYS)
    idx = (writes * torch.arange(length)[:, None]).cummax(1).values
    last = idx.gather(2, key).squeeze(-1)
    count = writes.cumsum(1).gather(2, key).squeeze(-1)
    nevents = event.cumsum(1)
    age = nevents - nevents.gather(1, last)

    prefix = torch.where(event, x, 0)
    offset = 1
    while offset < length:
        suffix = mul[prefix[:, offset:], prefix[:, :-offset]]
        prefix = torch.cat((prefix[:, :offset], suffix), 1)
        offset *= 2
    inverse = mul.argmin(1)
    relative = mul[prefix, inverse[prefix.gather(1, last)]]
    raw = x.gather(1, last) % 6
    target = torch.where(x < ORIGINAL, mul[relative, raw], raw)
    y = torch.where(x >= CURRENT, target, -100)
    return y, (count >= 2) & (age >= 2)


def joint_batch(batch_size: int, seq_len: int, dev, gen, swap: bool = False):
    """Interleaved S3 events, key overwrites, and current/original state queries."""
    if seq_len < KEYS:
        raise ValueError("Sequence length must be >= KEYS")
    kind = torch.rand(batch_size, seq_len, generator=gen)
    k = torch.randint(KEYS, (batch_size, seq_len), generator=gen)
    value = torch.randint(6, (batch_size, seq_len), generator=gen)
    k[:, :KEYS] = torch.rand(batch_size, KEYS, generator=gen).argsort(-1)
    kind[:, :KEYS] = 0.5
    x = torch.where(kind < 0.4, value, WRITE + 6 * k + value)
    x = torch.where(kind >= 0.65, CURRENT + k, x)
    x = torch.where(kind >= 0.9, ORIGINAL + k, x)
    if swap:
        x[:, -3:] = torch.stack(
            [torch.ones(batch_size, dtype=torch.long), torch.full((batch_size,), 2), CURRENT + k[:, -1]], 1
        )
        other = x.clone()
        other[:, -3:-1] = x[:, -3:-1].flip(1)
        x = torch.cat([x, other])
    y, multiple = joint_labels(x)
    return x.to(dev), y.to(dev), multiple.to(dev)


AGENTS = ["alice", "bob", "carol", "dave"]
ROOMS = ["kitchen", "hall", "garden", "attic", "cellar", "office"]
OBJS = ["apple", "key", "book", "coin", "lamp", "ring", "cup", "pen"]
CONTS = ["box", "bag", "crate"]
WORDS = ["<pad>", ".", "?", "go", "take", "drop", "put", "in", "give", "to", "at"]
TW_VOCAB = WORDS + AGENTS + ROOMS + OBJS + CONTS
TOK = {w: i for i, w in enumerate(TW_VOCAB)}


def tw_story(n_events: int, rng: random.Random, q_prob: float = 0.3):
    aloc = {a: rng.choice(ROOMS) for a in AGENTS}
    where = {c: ("room", rng.choice(ROOMS)) for c in CONTS}
    for o in OBJS:
        where[o] = ("room", rng.choice(ROOMS))
    toks = []
    for a in AGENTS:
        toks += [a, "at", aloc[a], "."]
    items = CONTS + OBJS
    order = items[:]
    rng.shuffle(order)
    for it in order:
        toks += [it, "at", where[it][1], "."]

    def resolve(it):
        d, w = 1, where[it]
        while w[0] != "room":
            d += 1
            w = ("room", aloc[w[1]]) if w[0] == "agent" else where[w[1]]
        return w[1], d

    ans, depths = [], []
    for _ in range(n_events):
        while True:
            a = rng.choice(AGENTS)
            r = aloc[a]
            act = rng.choice(["go", "go", "take", "take", "drop", "put", "put", "give"])
            held = [it for it in items if where[it] == ("agent", a)]
            if act == "go":
                nr = rng.choice([x for x in ROOMS if x != r])
                aloc[a] = nr
                toks += [a, "go", nr, "."]
                break
            if act == "take":
                cand = [it for it in items if where[it] == ("room", r)]
                if not cand:
                    continue
                it = rng.choice(cand)
                where[it] = ("agent", a)
                toks += [a, "take", it, "."]
                break
            if act == "drop":
                if not held:
                    continue
                it = rng.choice(held)
                where[it] = ("room", r)
                toks += [a, "drop", it, "."]
                break
            if act == "put":
                ho = [o for o in held if o in OBJS]
                cs = [c for c in CONTS if where[c] == ("room", r) or where[c] == ("agent", a)]
                if not ho or not cs:
                    continue
                o, c = rng.choice(ho), rng.choice(cs)
                where[o] = ("cont", c)
                toks += [a, "put", o, "in", c, "."]
                break
            if act == "give":
                others = [b for b in AGENTS if b != a and aloc[b] == r]
                if not held or not others:
                    continue
                it, b = rng.choice(held), rng.choice(others)
                where[it] = ("agent", b)
                toks += [a, "give", it, "to", b, "."]
                break
        if rng.random() < q_prob:
            it = rng.choice(items)
            room, d = resolve(it)
            toks += ["?", it]
            ans.append(len(toks) - 1)
            depths.append(d)
            toks += [room, "."]
    for _ in range(2):
        it = rng.choice(items)
        room, d = resolve(it)
        toks += ["?", it]
        ans.append(len(toks) - 1)
        depths.append(d)
        toks += [room, "."]
    return [TOK[t] for t in toks], ans, depths


def _gen_chunk(args):
    seed, n, lo, hi = args
    rng = random.Random(seed)
    return [tw_story(rng.randint(lo, hi), rng) for _ in range(n)]


def tw_dataset(name: str, n: int, lo: int, hi: int, seed: int) -> dict:
    cache_dir = os.environ.get("WSN_CACHE", CACHE)
    path = os.path.join(cache_dir, f"tw_{name}.pt")
    if os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    chunks = [(seed * 1000 + i, n // 48 + (i < n % 48), lo, hi) for i in range(48)]
    stories = [s for chunk in chunks for s in _gen_chunk(chunk)]
    max_len = max(len(t) for t, _, _ in stories)
    x = torch.zeros(len(stories), max_len, dtype=torch.long)
    y = torch.full((len(stories), max_len), -100, dtype=torch.long)
    dep = torch.zeros(len(stories), max_len, dtype=torch.long)
    for i, (t, a, d) in enumerate(stories):
        x[i, : len(t)] = torch.tensor(t)
        for pos, depth in zip(a, d):
            y[i, pos] = t[pos + 1]
            dep[i, pos] = depth
    data = {"x": x, "y": y, "depth": dep}
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(data, path)
    return data


def balls(n: int, steps: int = 64, k_balls: int = 3, r: float = 0.07, seed: int = 0, sub: int = 4, dt: float = 0.04):
    rng = np.random.default_rng(seed)
    pos = np.zeros((n, k_balls, 2))
    for i in range(k_balls):
        pos[:, i] = rng.uniform(r, 1 - r, (n, 2))
    for _ in range(50):
        dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1) + np.eye(k_balls) * 9
        bad = (dist < 2 * r).any(-1).any(-1)
        if not bad.any():
            break
        pos[bad] = rng.uniform(r, 1 - r, (bad.sum(), k_balls, 2))
    vel = rng.normal(0, 1, (n, k_balls, 2))
    vel = vel / np.linalg.norm(vel, axis=-1, keepdims=True) * rng.uniform(0.5, 1.5, (n, k_balls, 1))
    out = np.zeros((n, steps, k_balls, 2), dtype=np.float32)
    h = dt / sub
    for t in range(steps):
        out[:, t] = pos
        for _ in range(sub):
            pos = pos + vel * h
            lo, hi = pos < r, pos > 1 - r
            vel = np.where(lo | hi, -vel, vel)
            pos = np.clip(pos, r, 1 - r)
            for i in range(k_balls):
                for j in range(i + 1, k_balls):
                    dvec = pos[:, i] - pos[:, j]
                    dist = np.linalg.norm(dvec, axis=-1, keepdims=True) + 1e-9
                    nrm = dvec / dist
                    rel = ((vel[:, i] - vel[:, j]) * nrm).sum(-1, keepdims=True)
                    hit = (dist < 2 * r) & (rel < 0)
                    dv = np.where(hit, rel * nrm, 0)
                    vel[:, i] -= dv
                    vel[:, j] += dv
    return torch.from_numpy(out.reshape(n, steps, k_balls * 2) * 2 - 1)


def physics_dataset(name: str, n: int, seed: int) -> torch.Tensor:
    cache_dir = os.environ.get("WSN_CACHE", CACHE)
    path = os.path.join(cache_dir, f"phys_{name}.pt")
    if os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    x = balls(n, seed=seed)
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(x, path)
    return x
