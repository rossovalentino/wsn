# Cloud TPU Scaling (`wsn_jax`)

`wsn_jax/` implements WSN (`GGWS` outer macros + middle `GGES`), Hybrid (`GGGH`), and RoPE Transformer (`TTTT`) in pure functional JAX (`jax` + `optax`, no Flax or Haiku) for multi-chip Cloud TPU (`v4`, `v5e`, `v6e`) training.

## GPU vs. TPU Mapping

| Component | GPU (`wsn/kernels`) | TPU (`wsn_jax`) |
|---|---|---|
| `SO(8)` prefix product $P_i = T_i \cdots T_0$ | Chunked CUDA scan (`householder.py`) | `jax.lax.associative_scan` (`wsn_jax/ledger.py`) |
| Chunked WY Gated DeltaNet | TF32 Tensor-Core WY CUDA (`gated_delta.py`) | `solve_triangular` + `jax.lax.scan` over $C = 64$ chunks (`wsn_jax/gated_delta.py`) |
| Coupled^4 FlashLedger | BF16 Tensor-Core tiled CUDA (`flash_ledger.py`) | Rematerialized tiled XLA (`flash_ledger_xla`) for training; forward-only Pallas kernel (`wsn_jax/pallas_ledger.py`) |
| Conv-NoPE GQA (`S`) | cuDNN SDPA (`L <= W`) / BF16 tiled SWA (`flash_swa.py`) | Masked GQA attention (`sliding_window_attention`) |
| Multi-device sharding | PyTorch DDP / single-GPU CUDA Graph | 1D FSDP `jax.sharding.Mesh` (`wsn_jax/train_tpu.py`) |

## Model Presets (`wsn_jax/train_tpu.py`)

Non-embedding parameter counts are matched across `wsn`, `hybrid`, and `transformer`:

| Preset | Blocks | $d$ | Heads ($d_h = 64$) | `ff` (`WSN` / `GGGH` / `TTTT`) | Non-Emb Params |
|---|---:|---:|---:|---|---:|
| `30m` | 12 | 448 | 7 | `1080 / 1104 / 1264` | ~30.0M |
| `150m` | 20 | 768 | 12 | `2024 / 1968 / 2232` | ~150.1M |
| `350m` | 24 | 1024 | 16 | `3104 / 3032 / 3384` | ~350.0M |
| `1b` | 20 | 2048 | 32 | `4864 / 4704 / 5408` | ~1.00B |

## Running on TPU

```bash
pip install -e ".[tpu]"
python -m wsn_jax.train_tpu \
  --preset 150m \
  --arch wsn \
  --vocab 50304 \
  --token-dtype uint16 \
  --seq-len 2048 \
  --batch-size 64 \
  --steps 20000 \
  --train-bin /mnt/data/train.bin \
  --val-bin /mnt/data/val.bin \
  --output results/tpu_150m_wsn.jsonl
```

Keep training binaries in a GCS bucket in the same region and zone as the TPU VM to avoid cross-region egress fees.

## Checkpoint Conversion

`wsn_jax.from_torch_state_dict(state_dict, cfg)` converts PyTorch `wsn.Model` checkpoints (including `ConstantLerp`-wrapped `E` blocks) into JAX parameter PyTrees. Numerical parity between PyTorch and JAX forward passes is verified in `tests/test_jax.py`.
