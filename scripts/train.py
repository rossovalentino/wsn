"""Unified trainer for synthetic, physics, compositional, and small LM benchmarks."""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wsn import data as D
from wsn import ledger, models
from wsn.kernels import patch_model


class TaskSpec(NamedTuple):
    width: int
    heads: int
    steps: int
    batch: int
    lr: float
    budget: int
    vocab: int
    cont_dim: int = 0


TASKS = {
    "s3": TaskSpec(128, 4, 3000, 64, 1.5e-3, 923_452, 7),
    "s5": TaskSpec(128, 4, 3000, 64, 1.5e-3, 923_452, 121),
    "joint": TaskSpec(128, 4, 3000, 64, 1.5e-3, 923_452, D.JOINT_VOCAB),
    "mqar": TaskSpec(128, 2, 3000, 64, 2.0e-3, 933_994, 1024),
    "tw": TaskSpec(192, 3, 3000, 64, 1.5e-3, 2_041_410, len(D.TW_VOCAB)),
    "phys": TaskSpec(128, 2, 3000, 64, 1.5e-3, 933_994, 0, cont_dim=6),
    "lm_s": TaskSpec(256, 4, 2500, 32, 1.5e-3, 3_575_580, 256),
    "multi_joint": TaskSpec(128, 4, 3000, 64, 1.5e-3, 923_452, D.MULTI_JOINT_VOCAB),
    "code_trace": TaskSpec(128, 4, 3000, 64, 1.5e-3, 923_452, D.CODE_VOCAB),
    "occluded_3d": TaskSpec(128, 2, 3000, 64, 1.5e-3, 933_994, 0, cont_dim=D.OCC3D_DIM),
}


def amp(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def lr_at(step: int, total: int, lr: float, warm: int = 200) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    return lr * (0.55 + 0.45 * math.cos(math.pi * (step - warm) / max(1, total - warm)))


def make_model(task_name: str, arch: str, damp: float = 0.35, phrase: bool = False, use_cuda: bool = True):
    spec = TASKS[task_name]
    inputs = {"vocab": spec.vocab} if spec.vocab else {"cont_dim": spec.cont_dim}
    if phrase:
        model = ledger.build_phrase_model(arch, spec.width, spec.heads, spec.budget, damp=damp, **inputs)
        if use_cuda and torch.cuda.is_available():
            patch_model(model.base)
        return model
    model = models.build(arch, spec.width, spec.heads, spec.budget, **inputs)
    if damp < 1.0:
        for blk in model.blocks:
            if isinstance(blk.mix, ledger.LedgerAttention) and hasattr(blk.mix, "ab"):
                blk.mix.ab = ledger.ConstantLerp(blk.mix.ab, blk.mix.heads, damp)
    if use_cuda and torch.cuda.is_available():
        patch_model(model)
    return model


def compute_loss(model, task_name: str, x: torch.Tensor, y: torch.Tensor, mask=None) -> torch.Tensor:
    if task_name == "phys":
        pred = x + model(cont=x)["cont"].float()
        return F.mse_loss(pred, y)
    if task_name == "occluded_3d":
        out = model(cont=x)["cont"].float()[..., :3]
        if mask is not None and mask.any():
            return F.mse_loss(out[mask], y[mask])
        return F.mse_loss(out[:, 4:], y[:, 4:])
    logits = model(tokens=x)["logits"]
    if task_name in ("joint", "multi_joint", "code_trace"):
        logits = logits[..., :6]
    elif task_name in ("s3", "s5"):
        logits = logits[..., :-1]
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100)


class Benchmark:
    def __init__(self, name: str, device: torch.device, seed: int = 1):
        self.name = name
        self.device = device
        self.gen = torch.Generator().manual_seed(seed)
        self.batch_size = TASKS[name].batch
        if name == "tw":
            self.tr = D.tw_dataset("train", 96000, 10, 40, 1)
        elif name == "phys":
            self.tr = D.physics_dataset("train", 60000, seed=1)
        elif name == "lm_s":
            self.ds = D.CodeLM(D.default_code_roots())

    def batch(self):
        b, d = self.batch_size, self.device
        if self.name in ("s3", "s5"):
            return D.perm_batch(int(self.name[1]), b, 64, d, self.gen)
        if self.name == "mqar":
            return D.mqar_batch(b, 128, 16, dev=d, gen=self.gen)
        if self.name == "joint":
            return D.joint_batch(b, 64, d, self.gen)[:2]
        if self.name == "tw":
            idx = torch.randint(0, len(self.tr["x"]), (b,), generator=self.gen)
            return self.tr["x"][idx].to(d), self.tr["y"][idx].to(d)
        if self.name == "phys":
            x = self.tr[torch.randint(0, len(self.tr), (b,), generator=self.gen)].to(d)
            return x[:, :-1], x[:, 1:]
        if self.name == "lm_s":
            return self.ds.batch(b, d)
        if self.name == "multi_joint":
            x, y, _ = D.multi_joint_batch(b, 128, d, self.gen)
            return x, y, None
        if self.name == "code_trace":
            x, y, _ = D.code_trace_batch(b, 128, d, self.gen)
            return x, y, None
        if self.name == "occluded_3d":
            x, y, meta = D.occluded_3d_batch(b, 64, d, self.gen)
            return x, y, meta["query"]
        raise KeyError(self.name)

    @torch.inference_mode()
    def evaluate(self, model, eval_seed: int = 999) -> dict:
        d, name = self.device, self.name
        model.eval()
        g = torch.Generator().manual_seed(eval_seed)
        res = {}
        with amp(d):
            if name in ("s3", "s5", "mqar"):
                perm = name != "mqar"
                sizes = [64, 128, 256] if perm else [128, 256]
                for seq_len in sizes:
                    hits = count = 0
                    for _ in range(4 if perm else 8):
                        if perm:
                            x, y = D.perm_batch(int(name[1]), 64, seq_len, d, g)
                        else:
                            x, y = D.mqar_batch(64, seq_len, seq_len // 8, dev=d, gen=g)
                        logits = model(tokens=x)["logits"]
                        pred = (logits[..., :-1] if perm else logits).argmax(-1)
                        hits += (pred == y).sum().item()
                        count += (y != -100).sum().item()
                    key = f"{name}_acc_L{seq_len}" if perm else f"acc_L{seq_len}_D{seq_len // 8}"
                    res[key] = round(hits / count, 5)
            elif name == "joint":
                for seq_len in (64, 256):
                    hits = count = 0
                    for _ in range(8):
                        x, y, _ = D.joint_batch(64, seq_len, d, g)
                        pred = model(tokens=x)["logits"][..., :6].argmax(-1)
                        mask = y != -100
                        hits += (mask & (pred == y)).sum().item()
                        count += mask.sum().item()
                    res[f"acc_L{seq_len}"] = round(hits / count, 5)
            elif name == "multi_joint":
                for seq_len in (128, 256):
                    hits = count = 0
                    for _ in range(8):
                        x, y, _ = D.multi_joint_batch(64, seq_len, d, g)
                        pred = model(tokens=x)["logits"][..., :6].argmax(-1)
                        mask = y != -100
                        hits += (mask & (pred == y)).sum().item()
                        count += mask.sum().item()
                    res[f"acc_L{seq_len}"] = round(hits / count, 5)
            elif name == "code_trace":
                for seq_len in (128, 256):
                    hits = count = 0
                    for _ in range(8):
                        x, y, _ = D.code_trace_batch(64, seq_len, d, g)
                        pred = model(tokens=x)["logits"][..., :6].argmax(-1)
                        mask = y != -100
                        hits += (mask & (pred == y)).sum().item()
                        count += mask.sum().item()
                    res[f"acc_L{seq_len}"] = round(hits / count, 5)
            elif name == "occluded_3d":
                for seq_len in (64, 128, 256):
                    mse_sum = 0.0
                    for _ in range(8):
                        x, y, meta = D.occluded_3d_batch(64, seq_len, d, g)
                        pred = model(cont=x)["cont"].float()[..., :3]
                        qmask = meta["query"]
                        mse_sum += F.mse_loss(pred[qmask], y[qmask]).item()
                    res[f"mse_L{seq_len}"] = round(mse_sum / 8.0, 6)
            elif name == "lm_s":
                nll = count = 0.0
                for x, y in self.ds.test_batches(16, d):
                    nll += compute_loss(model, name, x, y).item() * y.numel()
                    count += y.numel()
                res["test_bpb"] = round(nll / count / math.log(2), 5)
            elif name == "phys":
                test = D.physics_dataset("test", 1024, seed=2)
                errs = torch.zeros(20, device=d)
                for x in test.split(256):
                    x = x.to(d)
                    seq = x[:, :32]
                    for j in range(20):
                        nxt = seq[:, -1] + model(cont=seq)["cont"][:, -1].float()
                        errs[j] += (nxt - x[:, 32 + j]).square().mean(-1).sum()
                        seq = torch.cat([seq, nxt[:, None]], dim=1)
                errs /= len(test)
                res["rollout_mse_mean"] = round(errs.mean().item(), 6)
            elif name == "tw":
                for split, lo, hi, seed in [("id", 10, 40, 2), ("long", 80, 120, 3)]:
                    ts = D.tw_dataset("test_" + split, 2400, lo, hi, seed)
                    total = torch.zeros(4, dtype=torch.long)
                    correct = torch.zeros_like(total)
                    for i in range(0, len(ts["x"]), 16):
                        x = ts["x"][i : i + 16]
                        length = int((x != 0).sum(1).max())
                        p = model(tokens=x[:, :length].to(d))["logits"].argmax(-1).cpu()
                        depth = ts["depth"][i : i + 16, :length]
                        ok = p == ts["y"][i : i + 16, :length]
                        total += torch.bincount(depth.flatten(), minlength=4)
                        correct += torch.bincount(depth[ok], minlength=4)
                    res[split + "_acc"] = round(correct[1:].sum().item() / total[1:].sum().item(), 5)
        return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=sorted(TASKS))
    p.add_argument("--arch", choices=sorted(models.LAYOUTS), default="wsn")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--damp", type=float, default=0.35)
    p.add_argument("--phrase", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    spec = TASKS[args.task]
    steps = args.steps or spec.steps
    lr = args.lr or spec.lr

    model = make_model(args.task, args.arch, damp=args.damp, phrase=args.phrase).to(dev)
    bench = Benchmark(args.task, dev, seed=args.seed + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=(dev.type == "cuda"))

    t0 = time.monotonic()
    model.train()
    for step in range(steps):
        opt.param_groups[0]["lr"] = lr_at(step, steps, lr)
        batch = bench.batch()
        x, y, mask = batch if len(batch) == 3 else (batch[0], batch[1], None)
        opt.zero_grad(set_to_none=True)
        with amp(dev):
            loss = compute_loss(model, args.task, x, y, mask=mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == steps - 1:
            print(f"{args.task} {args.arch} step {step:4d}/{steps}: loss={loss.item():.5f} ({time.monotonic() - t0:.1f}s)", flush=True)

    metrics = bench.evaluate(model)
    rec = {
        "task": args.task,
        "arch": args.arch,
        "seed": args.seed,
        "steps": steps,
        "params": ledger.count_non_emb_params(model),
        "seconds": round(time.monotonic() - t0, 2),
        **metrics,
    }
    print(json.dumps(rec, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf8") as f:
            f.write(json.dumps(rec, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
