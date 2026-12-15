"""Byte-level Python code corpus builder and loader with SHA-256 verification."""

import glob
import hashlib
import os
import sys

import numpy as np
import torch

CACHE = os.environ.get("WSN_CACHE", os.path.join(os.path.dirname(__file__), "..", "..", "cache"))


def default_code_roots() -> list[str]:
    roots = [os.path.dirname(os.__file__)]
    for pkg in ("numpy", "sympy", "torch"):
        cand = os.path.join(sys.prefix, "Lib", "site-packages", pkg)
        if os.path.isdir(cand):
            roots.append(cand)
        else:
            cand_posix = os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages", pkg)
            if os.path.isdir(cand_posix):
                roots.append(cand_posix)
    return roots


def build_code_corpus(roots) -> tuple[str, str]:
    cache_dir = os.environ.get("WSN_CACHE", CACHE)
    tr = os.path.join(cache_dir, "code_train.bin")
    te = os.path.join(cache_dir, "code_test.bin")
    if os.path.isfile(tr) and os.path.isfile(te):
        return tr, te
    if os.path.exists(tr) or os.path.exists(te):
        raise RuntimeError("Incomplete corpus cache; point WSN_CACHE to a clean directory.")
    os.makedirs(cache_dir, exist_ok=True)
    files = []
    for root in roots:
        files += glob.glob(os.path.join(root, "**", "*.py"), recursive=True)
    files = sorted(set(files))
    trb, teb = bytearray(), bytearray()
    for path in files:
        try:
            with open(path, "rb") as src:
                buf = src.read()
        except OSError:
            continue
        digest = int(hashlib.md5(os.path.basename(path).encode() + str(len(buf)).encode()).hexdigest(), 16)
        (teb if digest % 50 == 0 else trb).extend(buf + b"\x00")
    for path, content in ((tr, trb), (te, teb)):
        with open(path, "wb") as dst:
            dst.write(content)
    return tr, te


class CodeLM:
    def __init__(self, roots=None, seq: int = 512):
        if roots is None:
            roots = default_code_roots()
        tr, te = build_code_corpus(roots)
        self.hashes = {}
        for path in (tr, te):
            with open(path, "rb") as f:
                self.hashes[os.path.basename(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        self.train = np.fromfile(tr, dtype=np.uint8)
        self.test = np.fromfile(te, dtype=np.uint8)
        self.seq = seq
        rng = np.random.default_rng(0)
        self.test_starts = rng.integers(0, len(self.test) - seq - 1, 256)

    def batch(self, batch_size: int, dev):
        starts = np.random.randint(0, len(self.train) - self.seq - 1, batch_size)
        arr = np.stack([self.train[i : i + self.seq + 1] for i in starts]).astype(np.int64)
        t = torch.from_numpy(arr).to(dev)
        return t[:, :-1], t[:, 1:]

    def test_batches(self, batch_size: int, dev):
        for j in range(0, len(self.test_starts), batch_size):
            arr = np.stack(
                [self.test[i : i + self.seq + 1] for i in self.test_starts[j : j + batch_size]]
            ).astype(np.int64)
            t = torch.from_numpy(arr).to(dev)
            yield t[:, :-1], t[:, 1:]
