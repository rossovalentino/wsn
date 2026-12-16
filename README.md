# World-State Network (WSN)

World-State Network (WSN) is a sequence architecture that pairs recurrent gated-delta state with attention layers that explicitly overwrite stale memory.

Standard Transformers are good at exact retrieval, but their KV caches grow linearly and they struggle on tasks that require updating state under repeated overwrites or non-abelian group actions. Linear recurrences like Gated DeltaNet compress history into a fixed matrix state and track sequential updates well, while hybrid stacks (`GGGH`) still rely on plain softmax attention for exact recall.

WSN stacks four-block macros (`wsn.models.wsn_layout`), using `GGWS` in outer macros and `GGES` in the middle macro (for example `GGWSGGES` at 8 blocks, `GGWSGGESGGWS` at 12 blocks, `GGWSGGWSGGESGGWSGGWS` at 20 blocks):

- `G` (x2), Gated DeltaNet: depthwise causal conv (`k=4`) + SiLU and a reflection-capable gated delta rule in fixed per-head state.
- `W`, Overwrite-Only Ledger Attention: causal attention with a learned Coupled^4 survival log-prior that attenuates overwritten keys so dead entries can be evicted permanently during decoding.
- `E`, Full Ledger Attention (middle macro): adds $\mathrm{SO}(8)$ Householder value transport driven from raw input embeddings so values rotate across intermediate state transitions without running Householder scans in every macro.
- `S`, Conv-NoPE GQA: depthwise causal conv (`k=4`) with grouped-query attention (4:1 KV sharing when $H \ge 8$ and $4 \mid H$, 2:1 for other even $H$, 1:1 for odd $H$) and no positional embeddings, configurable between global GQA (`window=8192`) and bounded circular ring-buffer windows (e.g. `window=512`).

The repository holds the PyTorch implementation (`wsn/`), runtime-compiled NVRTC CUDA kernels (`wsn/kernels/`), a pure-JAX/Optax FSDP port (`wsn_jax/`), training/benchmark scripts, and unit/parity tests (`tests/`).

## Benchmarks

### 150M FineWeb-Edu BPE Pretraining (1.50B Tokens, Single RTX 4090)

![150M FineWeb-Edu Pretraining Comparison](assets/bpe_150m.png)

Matched 20-block models (`d = 768, H = 12`, GPT-2 BPE `vocab = 50,304`, `L = 2048` train, `524,288` tok/step, WSD schedule with 10% linear cooldown, `lr = 6e-4`, `seed = 0`) trained on the same deterministic FineWeb-Edu (`sample-10BT`) token stream (`results/scaling/bpe_150m.jsonl`). Evaluated in exact validation NLL and perplexity (`ppl`, lower is better) on disjoint held-out validation windows at `L = 2048` (`128` windows), `L = 4096` (`64` windows), and `L = 8192` (`32` windows):

| Model | Layout | Non-Emb | Train Time | Speed | Peak VRAM | L=2048 NLL (PPL) | L=4096 NLL (PPL) | L=8192 NLL (PPL) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **WSN** | `GGWSx4 + GGES` | 150.03M | 10h 36m | 39.3k tok/s | 13,653 MiB | **3.1048 (22.30)** | **3.0822 (21.81)** | **3.0722 (21.59)** |
| Hybrid | `GGGHx5` | 149.93M | 10h 11m | 40.9k tok/s | 14,133 MiB | 3.1189 (22.62) | 3.1010 (22.22) | 3.1114 (22.45) |
| RoPE Transformer | `TTTTx5` | 150.07M | 8h 51m | 47.1k tok/s | 10,990 MiB | 3.2042 (24.64) | 3.9617 (52.55) | 4.9434 (140.24) |

At `L = 2048`, WSN finishes `-0.0994 nats` (`-2.33` PPL) below RoPE Transformer and `-0.0141 nats` (`-0.32` PPL) below the 3:1 Gated DeltaNet Hybrid (`GGGH`), while using `480 MiB` less peak training VRAM than `Hybrid` and reaching lower validation loss at matched wall-clock time. Going from `L = 4096` to `L = 8192`, `Hybrid` degrades (`3.1010 -> 3.1114`), whereas WSN continues dropping (`3.0822 -> 3.0722`), widening the gap over `Hybrid` to `-0.0392 nats` (`-0.86` PPL). On the 64-window ablation slice (base `3.0819` NLL), disabling Coupled^4 overwriting (`overwrite_off`) raises validation NLL by `+0.3875` (`3.0819 -> 3.4694`), while disabling $\mathrm{SO}(8)$ transport (`transport_off`) changes English web-text NLL by `-0.00002`.

### Byte-Level Python LM (3.58M Non-Embedding Params, 41.0M Tokens)

![WSN Code Extrapolation and CUDA Kernel Benchmarks](assets/wsn_benchmarks.png)

Matched non-embedding parameter counts trained on the same deterministic batch stream (`L = 512`, `16,384` tok/step, single RTX 4060 Laptop GPU). Evaluated in exact bits-per-byte (`bpb`, lower is better) across all `4,492` disjoint `L = 512` test windows plus zero-shot extrapolation at `L = 1024` (`512` windows) and `L = 2048` (`256` windows), logged in `results/scaling/scaling_3m.jsonl`.

| Model | Layout | Non-Emb Params | L=512 bpb | L=1024 bpb | L=2048 bpb | Decode B=8, L=2048 (tok/s) | Ledger KV Kept |
|---|---|---:|---:|---:|---:|---:|---:|
| **WSN** | `GGES` | 3.58M | **1.0277** | **0.9919** | **0.9380** | **16,856** (`tau=1e-2`) | 13.7% |
| Hybrid | `GGGH` | 3.58M | 1.0715 | 1.0574 | 1.0251 | 23,939 | - |
| RoPE Transformer | `TTTT` | 3.57M | 1.2106 | 1.7329 | 2.8110 | 11,817 | - |

On the 512-window ablation slice (base `1.2012 bpb`), disabling Coupled^4 overwriting (`overwrite_off`) raises test bpb by `+0.3375` (`1.2012 -> 1.5387`), while disabling $\mathrm{SO}(8)$ transport (`transport_off`) changes loss by `+0.0009`. At threshold `tau = 1e-2`, eviction drops 72.4% of Ledger KV entries at `L = 512` (`+0.00029 bpb` on the 16-window decode slice) and 86.3% at `L = 2048`, raising batched decode speed from `13,351` to `16,856 tok/s` (`1.43x` faster than the matched Transformer).

### Custom CUDA Kernels (`sm_89`)

Measured on an RTX 4060 Laptop GPU (`8,188 MiB`, CUDA-graphed BF16 fwd+bwd, `results/benchmarks/kernels.jsonl`):

4-block macro (`d = 384, H = 6`, `4,096` tokens/step):

| Batch x Length | WSN `GGWS` (`W=8192`) | WSN `GGWS` (`W=512`) | WSN `GGES` (`W=8192`) | Transformer (`TTTT`) | `GGWS` / `TTTT` |
|---|---:|---:|---:|---:|---:|
| `8 x 512` | 20.54 ms (`199.4k tok/s`) | 21.12 ms (`193.9k`) | 20.64 ms (`198.5k`) | 15.16 ms (`270.3k`) | 1.36x |
| `4 x 1024` | 23.65 ms (`173.2k tok/s`) | 22.70 ms (`180.4k`) | 22.42 ms (`182.7k`) | 17.64 ms (`232.2k`) | 1.34x |
| `2 x 2048` | 27.23 ms (`150.4k tok/s`) | 26.44 ms (`154.9k`) | 30.29 ms (`135.2k`) | 21.45 ms (`191.0k`) | 1.27x |
| `1 x 4096` | 38.82 ms (`105.5k tok/s`) | **31.67 ms (`129.3k`)** | 38.40 ms (`106.7k`) | 29.91 ms (`137.0k`) | 1.30x (**1.06x** at `W=512`) |

Full-model CUDA-graphed training micro-steps (`B = 8, L = 512`):

| Scale | WSN | Hybrid (`GGGH`) | Transformer (`TTTT`) |
|---|---:|---:|---:|
| **15M** (8 blocks) | **38.96 ms** (`105.1k tok/s`, 1,330 MiB) | 40.18 ms (`102.0k`, 1,387 MiB) | 30.31 ms (`135.1k`, 1,143 MiB) |
| **30M** (12 blocks) | **76.08 ms** (`53.8k tok/s`, 2,068 MiB) | 73.21 ms (`56.0k`, 2,197 MiB) | 62.58 ms (`65.5k`, 1,768 MiB) |

At 150M parameters (`d = 768, H = 12`, 20 blocks) and `L = 8192` in BF16, a 20-layer MHA Transformer requires `480 MiB` of KV cache. Including FP32 GDN state, BF16 Ledger write addresses (`dw = 32`), and FP32 survival scalars, WSN uses `185 MiB` un-evicted with `W = 8192` (`2.6x` smaller) and `157 MiB` with `W = 512` (`3.1x` smaller). At the `13.7%` Ledger retention measured at `L = 2048`, total cache drops to `53 MiB` with `W = 8192` (`9.1x` smaller) and `25 MiB` with `W = 512` (`19.4x` smaller).

## Limitations

- Current BPE pretraining runs cover 150M non-embedding parameters over 1.50B tokens (~0.5x Chinchilla) on a single seed; larger multi-seed scaling and zero-shot downstream evaluations are not included yet.
- `FlashLedger` backward (`fl_bwd_fused_kernel`) still accounts for most of the step-time gap relative to cuDNN FlashAttention-2 at `L = 2048-4096`.
- `FastDecodeCache` stores KV buffers in FP32 and runs one thread block per `(batch, head)`; BF16 KV storage and Split-K decoding over sequence length are not implemented yet.

## Quickstart

```bash
pip install -e .

# Unit and numerical parity tests (PyTorch, CUDA kernels, decode cache, BPE loader, JAX)
python -m unittest discover -s tests -v

# Byte-level code scaling
python scripts/train_scaling.py --scale 15m --archs wsn hybrid transformer --seed 0

# Sharded BPE pretraining (single GPU or torchrun DDP)
python scripts/prepare_bpe.py --out data/fineweb --max-tokens 1600000000
python scripts/train_bpe.py --data data/fineweb --preset 150m --arch wsn --cuda-graph

# Evaluate checkpoint (L=512/1024/2048, Ledger ablations, CUDA-graphed decode)
python scripts/eval_checkpoint.py results/scaling/15m-wsn-s0.pt

# Kernel and decode benchmarks
python scripts/bench_kernels.py --out results/benchmarks/kernels.jsonl
python scripts/bench_decode.py --scale 15m --arch wsn

# Regenerate benchmark figures under assets/ (pip install -e ".[plots]")
python scripts/plot_results.py
```

## Layout

```text
wsn/
  models.py        GatedDeltaNet, SlidingWindowAttention, StandardAttention, Block, Model, wsn_layout
  ledger.py        Coupled^4 survival bias, SO(8) Householder transport, ConstantLerp, PhraseEventModel
  cache.py         Reference PyTorch incremental decode cache (ring buffer + Ledger eviction)
  data/            Byte-level code corpus, sharded uint16 BPE loader, synthetic and 3D benchmarks
  kernels/         NVRTC CUDA kernels (FlashLedger, FlashSWA, Chunk-32 WY GDN, Conv4, Householder, FastDecodeCache)
wsn_jax/           Functional JAX/Optax FSDP port and Cloud TPU trainer
scripts/           Training, scaling, BPE prep/pretraining, evaluation, kernel/decode benchmarks, plotting
tests/             Unit and parity test suite
docs/              Architecture math (architecture.md), CUDA kernels (kernels.md), TPU guide (tpu_scaling.md)
results/           JSONL logs for scaling and kernel benchmarks
assets/            Benchmark figures generated by scripts/plot_results.py
```

See [docs/architecture.md](docs/architecture.md), [docs/kernels.md](docs/kernels.md), and [docs/tpu_scaling.md](docs/tpu_scaling.md) for mathematical details and kernel notes.
