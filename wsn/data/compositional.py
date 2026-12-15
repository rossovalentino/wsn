"""Compositional multi-token and partially observable 3D SO(3) spatial tracking benchmarks."""

import itertools
import random

import numpy as np
import torch

_S3_PERMS = list(itertools.permutations(range(3)))
_S3_IDX = {p: i for i, p in enumerate(_S3_PERMS)}
S3_MUL = torch.tensor(
    [[_S3_IDX[tuple(a[b[i]] for i in range(3))] for b in _S3_PERMS] for a in _S3_PERMS],
    dtype=torch.long,
)
S3_INV = S3_MUL.argmin(1)
_S3_MUL_LIST = S3_MUL.tolist()


def _batch_seed(gen) -> int:
    if gen is None:
        return random.randrange(2**31)
    return int(torch.randint(0, 2**31 - 1, (), generator=gen).item())


MJ_SET, MJ_MOVE, MJ_CUR, MJ_RAW = 6, 7, 8, 9
MULTI_JOINT_VOCAB = 10


def multi_joint_batch(batch_size: int, seq_len: int, dev="cuda", gen=None, swap: bool = False):
    """Multi-token compositional overwrite + non-abelian S3 benchmark over a 10-token vocabulary."""
    assert seq_len >= 30, "seq_len must be >= 30"
    rng = random.Random(_batch_seed(gen))
    rr, ri = rng.random, rng.randrange
    mul = _S3_MUL_LIST

    xs = np.zeros((batch_size, seq_len), dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    cur_m = np.zeros((batch_size, seq_len), dtype=np.bool_)
    raw_m = np.zeros((batch_size, seq_len), dtype=np.bool_)
    hard_m = np.zeros((batch_size, seq_len), dtype=np.bool_)

    reserve_tail = 6 if swap else 0
    limit = seq_len - reserve_tail

    for b in range(batch_size):
        order = [0, 1, 2, 3, 4, 5]
        rng.shuffle(order)
        raw_val = [0] * 6
        cur_val = [0] * 6
        w_cnt = [0] * 6
        m_age = [0] * 6
        xb, yb, cb, rb, hb = xs[b], ys[b], cur_m[b], raw_m[b], hard_m[b]

        pos = 0
        for k in order:
            v = ri(6)
            xb[pos : pos + 3] = (MJ_SET, k, v)
            pos += 3
            raw_val[k] = cur_val[k] = v
            w_cnt[k] = 1

        while pos < limit:
            rem = limit - pos
            if rem == 1:
                xb[pos] = MJ_SET
                pos += 1
                break
            r = rr()
            if rem == 2:
                k = ri(6)
                if r < 0.3:
                    xb[pos : pos + 2] = (MJ_RAW, k)
                    yb[pos + 1] = raw_val[k]
                    rb[pos + 1] = True
                else:
                    xb[pos : pos + 2] = (MJ_CUR, k)
                    yb[pos + 1] = cur_val[k]
                    cb[pos + 1] = True
                    if w_cnt[k] >= 2 and m_age[k] >= 2:
                        hb[pos + 1] = True
                pos += 2
            elif r < 0.45:
                g = ri(6)
                mg = mul[g]
                xb[pos : pos + 2] = (MJ_MOVE, g)
                pos += 2
                for j in range(6):
                    cur_val[j] = mg[cur_val[j]]
                    m_age[j] += 1
            elif r < 0.70 and rem >= 3:
                k, v = ri(6), ri(6)
                xb[pos : pos + 3] = (MJ_SET, k, v)
                pos += 3
                raw_val[k] = cur_val[k] = v
                w_cnt[k] += 1
                m_age[k] = 0
            elif r < 0.90:
                k = ri(6)
                xb[pos : pos + 2] = (MJ_CUR, k)
                yb[pos + 1] = cur_val[k]
                cb[pos + 1] = True
                if w_cnt[k] >= 2 and m_age[k] >= 2:
                    hb[pos + 1] = True
                pos += 2
            else:
                k = ri(6)
                xb[pos : pos + 2] = (MJ_RAW, k)
                yb[pos + 1] = raw_val[k]
                rb[pos + 1] = True
                pos += 2

        if swap:
            k = ri(6)
            xb[pos : pos + 6] = (MJ_MOVE, 1, MJ_MOVE, 2, MJ_CUR, k)
            yb[pos + 5] = mul[2][mul[1][cur_val[k]]]
            cb[pos + 5] = True
            hb[pos + 5] = True

    xt, yt = torch.from_numpy(xs), torch.from_numpy(ys)
    ct, rt, ht = torch.from_numpy(cur_m), torch.from_numpy(raw_m), torch.from_numpy(hard_m)

    if swap:
        xs2 = xt.clone()
        xs2[:, -6:-4] = xt[:, -4:-2]
        xs2[:, -4:-2] = xt[:, -6:-4]
        ys2 = yt.clone()
        c_prev = S3_MUL[S3_INV[1], S3_MUL[S3_INV[2], yt[:, -1]]]
        ys2[:, -1] = S3_MUL[1, S3_MUL[2, c_prev]]
        xt = torch.cat([xt, xs2], dim=0)
        yt = torch.cat([yt, ys2], dim=0)
        ct = torch.cat([ct, ct], dim=0)
        rt = torch.cat([rt, rt], dim=0)
        ht = torch.cat([ht, ht], dim=0)

    return xt.to(dev), yt.to(dev), {"current": ct.to(dev), "raw": rt.to(dev), "hard": ht.to(dev)}


CT_VAR0 = 6
CT_EQ, CT_SEMI, CT_ALL, CT_ADDEQ, CT_FLIP, CT_PRINT, CT_ORIG = 12, 13, 14, 15, 16, 17, 18
CODE_VOCAB = 19


def code_trace_batch(batch_size: int, seq_len: int, dev="cuda", gen=None, swap: bool = False):
    """Multi-token imperative register execution trace with non-abelian D6 global transforms."""
    assert seq_len >= 40, "seq_len must be >= 40"
    rng = random.Random(_batch_seed(gen))
    rr, ri = rng.random, rng.randrange

    xs = np.full((batch_size, seq_len), CT_SEMI, dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    cur_m = np.zeros((batch_size, seq_len), dtype=np.bool_)
    raw_m = np.zeros((batch_size, seq_len), dtype=np.bool_)
    hard_m = np.zeros((batch_size, seq_len), dtype=np.bool_)

    reserve_tail = 10 if swap else 0
    limit = seq_len - reserve_tail

    for b in range(batch_size):
        order = [0, 1, 2, 3, 4, 5]
        rng.shuffle(order)
        raw_val = [0] * 6
        cur_val = [0] * 6
        w_cnt = [0] * 6
        op_age = [0] * 6
        xb, yb, cb, rb, hb = xs[b], ys[b], cur_m[b], raw_m[b], hard_m[b]

        pos = 0
        for v_id in order:
            val = ri(6)
            xb[pos : pos + 4] = (CT_VAR0 + v_id, CT_EQ, val, CT_SEMI)
            pos += 4
            raw_val[v_id] = cur_val[v_id] = val
            w_cnt[v_id] = 1

        while pos < limit:
            rem = limit - pos
            if rem < 3:
                break
            r = rr()
            if rem == 3:
                if r < 0.35:
                    xb[pos : pos + 3] = (CT_ALL, CT_FLIP, CT_SEMI)
                    for j in range(6):
                        cur_val[j] = (5 - cur_val[j]) % 6
                        op_age[j] += 1
                elif r < 0.80:
                    v_id = ri(6)
                    xb[pos : pos + 3] = (CT_PRINT, CT_VAR0 + v_id, CT_SEMI)
                    yb[pos + 1] = cur_val[v_id]
                    cb[pos + 1] = True
                    if w_cnt[v_id] >= 2 and op_age[v_id] >= 2:
                        hb[pos + 1] = True
                else:
                    v_id = ri(6)
                    xb[pos : pos + 3] = (CT_ORIG, CT_VAR0 + v_id, CT_SEMI)
                    yb[pos + 1] = raw_val[v_id]
                    rb[pos + 1] = True
                pos += 3
            elif r < 0.25:
                k = ri(1, 6)
                xb[pos : pos + 4] = (CT_ALL, CT_ADDEQ, k, CT_SEMI)
                for j in range(6):
                    cur_val[j] = (cur_val[j] + k) % 6
                    op_age[j] += 1
                pos += 4
            elif r < 0.42:
                xb[pos : pos + 3] = (CT_ALL, CT_FLIP, CT_SEMI)
                for j in range(6):
                    cur_val[j] = (5 - cur_val[j]) % 6
                    op_age[j] += 1
                pos += 3
            elif r < 0.67:
                v_id, val = ri(6), ri(6)
                xb[pos : pos + 4] = (CT_VAR0 + v_id, CT_EQ, val, CT_SEMI)
                raw_val[v_id] = cur_val[v_id] = val
                w_cnt[v_id] += 1
                op_age[v_id] = 0
                pos += 4
            elif r < 0.90:
                v_id = ri(6)
                xb[pos : pos + 3] = (CT_PRINT, CT_VAR0 + v_id, CT_SEMI)
                yb[pos + 1] = cur_val[v_id]
                cb[pos + 1] = True
                if w_cnt[v_id] >= 2 and op_age[v_id] >= 2:
                    hb[pos + 1] = True
                pos += 3
            else:
                v_id = ri(6)
                xb[pos : pos + 3] = (CT_ORIG, CT_VAR0 + v_id, CT_SEMI)
                yb[pos + 1] = raw_val[v_id]
                rb[pos + 1] = True
                pos += 3

        if swap:
            v_id = ri(6)
            ans1 = (5 - ((cur_val[v_id] + 1) % 6)) % 6
            xb[limit : limit + 10] = (
                CT_ALL, CT_ADDEQ, 1, CT_SEMI, CT_ALL, CT_FLIP, CT_SEMI, CT_PRINT, CT_VAR0 + v_id, CT_SEMI
            )
            yb[limit + 8] = ans1
            cb[limit + 8] = True
            hb[limit + 8] = True

    xt, yt = torch.from_numpy(xs), torch.from_numpy(ys)
    ct, rt, ht = torch.from_numpy(cur_m), torch.from_numpy(raw_m), torch.from_numpy(hard_m)

    if swap:
        xs2 = xt.clone()
        xs2[:, -10:-7] = xt[:, -6:-3]
        xs2[:, -7:-3] = xt[:, -10:-6]
        ys2 = yt.clone()
        ys2[:, -2] = (yt[:, -2] + 2) % 6
        xt = torch.cat([xt, xs2], dim=0)
        yt = torch.cat([yt, ys2], dim=0)
        ct = torch.cat([ct, ct], dim=0)
        rt = torch.cat([rt, rt], dim=0)
        ht = torch.cat([ht, ht], dim=0)

    return xt.to(dev), yt.to(dev), {"current": ct.to(dev), "raw": rt.to(dev), "hard": ht.to(dev)}


OCC3D_DIM = 13

_ROT3D_NP = np.array(
    [
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
        [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    ],
    dtype=np.float32,
)
_ROT3D_VEC_NP = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float32,
)


def occluded_3d_batch(batch_size: int, seq_len: int, dev="cuda", gen=None, swap: bool = False):
    """Partially observable 3D spatial tracking under non-abelian SO(3) camera rotations."""
    assert seq_len >= 12
    rng = np.random.default_rng(_batch_seed(gen))

    x = np.zeros((batch_size, seq_len, OCC3D_DIM), dtype=np.float32)
    y = np.zeros((batch_size, seq_len, 3), dtype=np.float32)
    q_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    hard_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)

    def sample_pts(shape):
        v = rng.standard_normal((*shape, 3), dtype=np.float32)
        v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
        r = 0.4 + 0.6 * rng.random((*shape, 1), dtype=np.float32)
        return v * r

    pos = np.zeros((batch_size, 4, 3), dtype=np.float32)
    w_cnt = np.zeros((batch_size, 4), dtype=np.int32)
    rot_age = np.zeros((batch_size, 4), dtype=np.int32)

    init_p = sample_pts((batch_size, 4))
    ar = np.arange(batch_size)
    perms = np.argsort(rng.random((batch_size, 4)), axis=1)
    for t in range(4):
        obj = perms[:, t]
        pos[ar, obj] = init_p[:, t]
        w_cnt[ar, obj] = 1
        x[ar, t, 0] = 1.0
        x[ar, t, 3 + obj] = 1.0
        x[ar, t, 7:10] = init_p[:, t]

    end_t = seq_len - 3 if swap else seq_len
    rand_u = rng.random((batch_size, end_t))
    rand_obj = rng.integers(0, 4, size=(batch_size, end_t))
    rand_rot = rng.integers(0, 6, size=(batch_size, end_t))
    fresh_pts = sample_pts((batch_size, end_t))

    for t in range(4, end_t):
        u = rand_u[:, t]
        idx_obs = np.flatnonzero(u < 0.35)
        idx_rot = np.flatnonzero((u >= 0.35) & (u < 0.72))
        idx_q = np.flatnonzero(u >= 0.72)

        if idx_obs.size:
            obj = rand_obj[idx_obs, t]
            pts = fresh_pts[idx_obs, t]
            pos[idx_obs, obj] = pts
            w_cnt[idx_obs, obj] += 1
            rot_age[idx_obs, obj] = 0
            x[idx_obs, t, 0] = 1.0
            x[idx_obs, t, 3 + obj] = 1.0
            x[idx_obs, t, 7:10] = pts

        if idx_rot.size:
            rid = rand_rot[idx_rot, t]
            rot_m = _ROT3D_NP[rid]
            pos[idx_rot] = pos[idx_rot] @ rot_m.swapaxes(-1, -2)
            rot_age[idx_rot] += 1
            x[idx_rot, t, 1] = 1.0
            x[idx_rot, t, 10:13] = _ROT3D_VEC_NP[rid]

        if idx_q.size:
            obj = rand_obj[idx_q, t]
            x[idx_q, t, 2] = 1.0
            x[idx_q, t, 3 + obj] = 1.0
            y[idx_q, t] = pos[idx_q, obj]
            q_mask[idx_q, t] = True
            hard_mask[idx_q, t] = (w_cnt[idx_q, obj] >= 2) & (rot_age[idx_q, obj] >= 2)

    if swap:
        obj = rng.integers(0, 4, size=(batch_size,))
        p_obj = pos[ar, obj]
        x1, y1 = x.copy(), y.copy()
        x2, y2 = x.copy(), y.copy()

        x1[:, -3, 1] = 1.0
        x1[:, -3, 10:13] = _ROT3D_VEC_NP[0]
        x1[:, -2, 1] = 1.0
        x1[:, -2, 10:13] = _ROT3D_VEC_NP[2]
        x1[:, -1, 2] = 1.0
        x1[ar, -1, 3 + obj] = 1.0
        y1[:, -1] = p_obj @ (_ROT3D_NP[2] @ _ROT3D_NP[0]).T

        x2[:, -3, 1] = 1.0
        x2[:, -3, 10:13] = _ROT3D_VEC_NP[2]
        x2[:, -2, 1] = 1.0
        x2[:, -2, 10:13] = _ROT3D_VEC_NP[0]
        x2[:, -1, 2] = 1.0
        x2[ar, -1, 3 + obj] = 1.0
        y2[:, -1] = p_obj @ (_ROT3D_NP[0] @ _ROT3D_NP[2]).T

        q_mask[:, -1] = True
        hard_mask[:, -1] = True
        x = np.concatenate([x1, x2], axis=0)
        y = np.concatenate([y1, y2], axis=0)
        q_mask = np.concatenate([q_mask, q_mask], axis=0)
        hard_mask = np.concatenate([hard_mask, hard_mask], axis=0)

    return (
        torch.from_numpy(x).to(dev),
        torch.from_numpy(y).to(dev),
        {"query": torch.from_numpy(q_mask).to(dev), "hard": torch.from_numpy(hard_mask).to(dev)},
    )
