"""Prepare sharded GPT-2 BPE uint16 binary datasets (FineWeb-Edu or local text).

Examples:
    # Stream 1.6B tokens of FineWeb-Edu (sample-10BT):
    python scripts/prepare_bpe.py --out data/fineweb --max-tokens 1600000000

    # Optionally specify a custom HuggingFace mirror endpoint:
    python scripts/prepare_bpe.py --out data/fineweb --max-tokens 1600000000 --hf-endpoint https://hf-mirror.com

    # Tokenize local .txt / .py / .jsonl files for offline or smoke testing:
    python scripts/prepare_bpe.py --out cache/bpe_smoke --local-dir wsn --max-tokens 2000000 --val-tokens 200000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Iterator

import numpy as np


def _load_encoder(tokenizer_name: str, hf_endpoint: str):
    """Load fast batched GPT-2 BPE encoder (multithreaded tiktoken preferred, transformers fallback)."""
    n_threads = max(1, min(16, os.cpu_count() or 4))
    if tokenizer_name == "gpt2":
        try:
            import tiktoken

            enc = tiktoken.get_encoding("gpt2")
            eot = enc.eot_token

            def encode_batch_fn(texts: list[str]) -> list[list[int]]:
                out = enc.encode_ordinary_batch(texts, num_threads=n_threads)
                for seq in out:
                    seq.append(eot)
                return out

            return encode_batch_fn, enc.n_vocab, 50304, f"tiktoken:gpt2({n_threads}T)"
        except Exception as exc:
            print(f"tiktoken unavailable ({exc}); falling back to transformers AutoTokenizer.", flush=True)

    if hf_endpoint:
        os.environ.setdefault("HF_ENDPOINT", hf_endpoint)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    eot = tok.eos_token_id if tok.eos_token_id is not None else 0

    def encode_hf_batch(texts: list[str]) -> list[list[int]]:
        out = tok(texts, add_special_tokens=False)["input_ids"]
        for seq in out:
            seq.append(eot)
        return out

    vocab = len(tok)
    padded = ((vocab + 63) // 64) * 64
    return encode_hf_batch, vocab, padded, f"transformers:{tokenizer_name}"


def _iter_hf_texts(dataset: str, subset: str | None, split: str, text_field: str, hf_endpoint: str) -> Iterator[str]:
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": True}
    ds = load_dataset(dataset, subset, **kwargs) if subset else load_dataset(dataset, **kwargs)
    for row in ds:
        text = row.get(text_field)
        if text:
            yield text


def _iter_local_texts(local_dir: Path, text_field: str) -> Iterator[str]:
    exts = {".txt", ".md", ".py", ".jsonl", ".json"}
    paths = sorted(p for p in local_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No readable text files found under {local_dir}")
    for path in paths:
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict) and obj.get(text_field):
                        yield str(obj[text_field])
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text:
                yield text


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class _ShardWriter:
    def __init__(self, out_dir: Path, prefix: str, shard_tokens: int, dtype: np.dtype):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_tokens = shard_tokens
        self.dtype = dtype
        self.buf = np.empty(shard_tokens, dtype=dtype)
        self.pos = 0
        self.shard_idx = 0
        self.total = 0
        self.records: list[dict] = []

    def add(self, tokens: list[int], limit: int) -> int:
        remain = limit - self.total
        if remain <= 0:
            return 0
        arr = np.asarray(tokens[:remain], dtype=self.dtype)
        n = len(arr)
        off = 0
        while off < n:
            space = self.shard_tokens - self.pos
            take = min(space, n - off)
            self.buf[self.pos : self.pos + take] = arr[off : off + take]
            self.pos += take
            off += take
            if self.pos == self.shard_tokens:
                self._flush()
        self.total += n
        return n

    def _flush(self) -> None:
        if self.pos == 0:
            return
        name = f"{self.prefix}_{self.shard_idx:04d}.bin"
        path = self.out_dir / name
        self.buf[: self.pos].tofile(path)
        self.records.append(
            {"file": name, "tokens": int(self.pos), "sha256": _sha256_file(path)}
        )
        self.shard_idx += 1
        self.pos = 0

    def close(self) -> list[dict]:
        self._flush()
        return self.records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Output directory for uint16 shards and meta.json.")
    p.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", type=str, default="sample-10BT")
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--text-field", type=str, default="text")
    p.add_argument("--local-dir", type=Path, default=None, help="Tokenize local directory instead of HuggingFace.")
    p.add_argument("--tokenizer", type=str, default="gpt2")
    p.add_argument("--hf-endpoint", type=str, default="", help="Optional HF mirror URL (defaults to huggingface.co or $HF_ENDPOINT).")
    p.add_argument("--max-tokens", type=int, default=3_200_000_000, help="Total training tokens to write.")
    p.add_argument("--val-tokens", type=int, default=10_000_000, help="Total held-out validation tokens to write.")
    p.add_argument("--shard-tokens", type=int, default=100_000_000, help="Tokens per binary shard.")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    encode_batch_fn, vocab_size, padded_vocab, tok_label = _load_encoder(args.tokenizer, args.hf_endpoint)
    dtype = np.dtype("uint16") if vocab_size <= 65535 else np.dtype("uint32")

    print(
        f"tokenizer={tok_label} vocab={vocab_size} padded={padded_vocab} dtype={dtype.name} "
        f"target_train={args.max_tokens:,} target_val={args.val_tokens:,}",
        flush=True,
    )

    val_writer = _ShardWriter(args.out, "val", min(args.shard_tokens, max(1, args.val_tokens)), dtype)
    train_writer = _ShardWriter(args.out, "train", args.shard_tokens, dtype)

    if args.local_dir is not None:
        source_desc = f"local:{args.local_dir}"
        text_iter = _iter_local_texts(args.local_dir, args.text_field)
    else:
        source_desc = f"{args.dataset}/{args.subset}" if args.subset else args.dataset
        text_iter = _iter_hf_texts(args.dataset, args.subset, args.split, args.text_field, args.hf_endpoint)

    t0 = time.monotonic()
    docs = 0
    next_log = 25_000_000 if args.max_tokens >= 100_000_000 else max(100_000, args.max_tokens // 10)
    batch_texts: list[str] = []

    def _flush_batch(texts: list[str]) -> bool:
        nonlocal docs, next_log
        for toks in encode_batch_fn(texts):
            docs += 1
            if val_writer.total < args.val_tokens:
                val_writer.add(toks, args.val_tokens)
                continue
            train_writer.add(toks, args.max_tokens)
            if train_writer.total >= next_log:
                dt = max(1e-6, time.monotonic() - t0)
                rate = (val_writer.total + train_writer.total) / dt / 1e6
                print(
                    f"docs={docs:,} val={val_writer.total / 1e6:.2f}M train={train_writer.total / 1e6:.2f}M "
                    f"({rate:.2f}M tok/s, {dt:.0f}s)",
                    flush=True,
                )
                next_log += 25_000_000 if args.max_tokens >= 100_000_000 else max(100_000, args.max_tokens // 10)
            if train_writer.total >= args.max_tokens:
                return True
        return False

    for text in text_iter:
        batch_texts.append(text)
        if len(batch_texts) >= 256:
            done = _flush_batch(batch_texts)
            batch_texts.clear()
            if done:
                break
    if batch_texts and train_writer.total < args.max_tokens:
        _flush_batch(batch_texts)

    val_shards = val_writer.close()
    train_shards = train_writer.close()
    if not val_shards or not train_shards:
        raise RuntimeError(
            f"Not enough text to populate both splits (val={val_writer.total}, train={train_writer.total})."
        )

    meta = {
        "source": source_desc,
        "tokenizer": tok_label,
        "vocab_size": vocab_size,
        "padded_vocab_size": padded_vocab,
        "dtype": dtype.name,
        "docs": docs,
        "val_tokens": val_writer.total,
        "train_tokens": train_writer.total,
        "val_shards": val_shards,
        "train_shards": train_shards,
    }
    meta_path = args.out / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    dt = time.monotonic() - t0
    print(
        f"wrote {meta_path} | val={val_writer.total:,} ({len(val_shards)} shards) | "
        f"train={train_writer.total:,} ({len(train_shards)} shards) in {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
