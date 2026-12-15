"""Memory-mapped sharded BPE token dataset with deterministic resumable streaming."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class ShardedTokenDataset:
    """Memory-mapped token shards produced by scripts/prepare_bpe.py.

    Supports deterministic, architecture-identical batch streams across single-GPU
    and multi-GPU DDP runs with exact checkpoint/resume state.
    """

    def __init__(self, data_dir: str | Path, split: str = "train"):
        self.data_dir = Path(data_dir)
        meta_path = self.data_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing {meta_path}; run scripts/prepare_bpe.py first.")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.vocab_size = int(self.meta["vocab_size"])
        self.padded_vocab_size = int(self.meta.get("padded_vocab_size", self.vocab_size))
        self.dtype = np.dtype(self.meta.get("dtype", "uint16"))
        self.tokenizer = self.meta.get("tokenizer", "gpt2")

        shard_entries = self.meta.get(f"{split}_shards")
        if not shard_entries:
            raise ValueError(f"No '{split}_shards' listed in {meta_path}")
        self.shards: list[np.memmap] = []
        self.shard_lengths: list[int] = []
        for entry in shard_entries:
            path = self.data_dir / entry["file"]
            mm = np.memmap(path, dtype=self.dtype, mode="r")
            self.shards.append(mm)
            self.shard_lengths.append(len(mm))
        self.cum_lengths = np.cumsum([0, *self.shard_lengths], dtype=np.int64)
        self.total_tokens = int(self.cum_lengths[-1])

    def close(self) -> None:
        for mm in self.shards:
            if getattr(mm, "_mmap", None) is not None:
                mm._mmap.close()
        self.shards.clear()

    def __enter__(self) -> "ShardedTokenDataset":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _slice_span(self, start: int, length: int) -> np.ndarray:
        """Read a contiguous token span, wrapping across shard boundaries."""
        out = np.empty(length, dtype=np.int64)
        pos = start % self.total_tokens
        written = 0
        while written < length:
            shard_idx = int(np.searchsorted(self.cum_lengths, pos, side="right") - 1)
            local_off = pos - int(self.cum_lengths[shard_idx])
            avail = self.shard_lengths[shard_idx] - local_off
            take = min(avail, length - written)
            out[written : written + take] = self.shards[shard_idx][local_off : local_off + take]
            written += take
            pos = (pos + take) % self.total_tokens
        return out

    def sample_batch(self, starts: np.ndarray, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        bs = len(starts)
        buf = np.empty((bs, seq_len + 1), dtype=np.int64)
        for i, s in enumerate(starts):
            buf[i] = self._slice_span(int(s), seq_len + 1)
        t = torch.from_numpy(buf)
        return t[:, :-1], t[:, 1:]


class ResumableTokenLoader:
    """Deterministic, non-repeating random-block stream with exact DDP sharding and resume."""

    def __init__(
        self,
        dataset: ShardedTokenDataset,
        seq_len: int,
        micro_batch: int,
        *,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.dataset = dataset
        self.seq_len = int(seq_len)
        self.micro_batch = int(micro_batch)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.num_blocks = max(1, (dataset.total_tokens - 1) // seq_len)
        self.epoch = 0
        self.cursor = 0
        self._perm = self._build_perm(self.epoch)

    def _build_perm(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 1_000_003 * epoch)
        return rng.permutation(self.num_blocks)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        global_batch = self.micro_batch * self.world_size
        block_ids = np.empty(global_batch, dtype=np.int64)
        filled = 0
        while filled < global_batch:
            rem = self.num_blocks - self.cursor
            if rem == 0:
                self.epoch += 1
                self.cursor = 0
                self._perm = self._build_perm(self.epoch)
                rem = self.num_blocks
            take = min(rem, global_batch - filled)
            block_ids[filled : filled + take] = self._perm[self.cursor : self.cursor + take]
            self.cursor += take
            filled += take
        local_blocks = block_ids[self.rank :: self.world_size]
        starts = local_blocks * self.seq_len
        return self.dataset.sample_batch(starts, self.seq_len)

    def state_dict(self) -> dict:
        return {
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "seq_len": self.seq_len,
            "micro_batch": self.micro_batch,
            "world_size": self.world_size,
        }

    def load_state_dict(self, state: dict) -> None:
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self._perm = self._build_perm(self.epoch)
