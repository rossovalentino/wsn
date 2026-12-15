# CUDA Kernels (`wsn/kernels`)

All kernels in `wsn/kernels/` compile at runtime through PyTorch's bundled NVRTC (`nvrtc64_*.dll` / `libnvrtc.so`) and the system CUDA driver (`nvcuda.dll` / `libcuda.so`). No external CUDA toolkit or Triton install is required, and every forward and backward op is compatible with `torch.cuda.CUDAGraph`.

## 1. Runtime (`wsn/kernels/runtime.py`)

`compile_cuda` compiles directly to native `sm_{major}{minor}` CUBIN via `nvrtcGetCUBIN` (falling back to PTX if needed), avoiding PTX version mismatches when a container's NVRTC is newer than the host GPU driver. Compiled modules are cached in memory by `(device, sm_arch, opts, source)`. For kernels needing $\ge 24\,\mathrm{KiB}$ shared memory, `get_function` sets `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 100` so `sm_89` exposes 100 KiB shared memory per SM (two concurrent blocks/SM for 37-48 KiB kernels).

## 2. FlashLedger (`wsn/kernels/flash_ledger.py`)

Materializing the dense $L \times L$ survival matrix requires $O(B H L^2)$ activation memory and OOMs past $L \approx 4096$ on 8 GB GPUs. `flash_ledger` drops activation memory to $O(B H L (L / B_q + d_v))$ across three kernels supporting both $d_v = d_h$ (`W`) and $d_v = d_h + 8$ (`E`):

- `fl_block_decay_kernel`: tiles $B_q = 64 \times B_k = 64$ on BF16 Tensor Cores (`mma.sync.aligned.m16n8k16`, FP32 accumulate) to sum intra-block log-decay per key column (`block_sum`), followed by a short block prefix sum (`block_cum`).
- `fl_fwd_kernel`: tiles $64 \times 64$ with padded shared memory (`37.5-38.5 KiB`, 128-bit `uint4` loads), a parallel two-half vertical decay scan, and fused `Q @ K^T`, online softmax, and `P @ V`. Off-diagonal tiles whose upper-bound survival is below $-50$ ($\exp(-50) < 2 \times 10^{-22}$) are skipped without loading `K`, `V`, or `W`.
- `fl_bwd_fused_kernel`: one CTA per `(bh, key_block c)` sweeps query blocks $r$ in reverse ($N_q - 1 \to \lfloor c / 2 \rfloor$), carrying the running survival adjoint `s_rev_dB[32]` in shared memory. Forward survival and reverse adjoint scans run across all 4 warps (128 threads, 16 rows/thread), `V` and `dO` load via `uint4`, dead tiles with `max_surv < -50` and zero adjoint are skipped, and static shared memory stays under `48 KiB` with zero register spills.

An FP32 fallback (`flash_ledger_fp32`) handles FP32 inputs or unaligned head widths.

## 3. Gated DeltaNet (`wsn/kernels/gated_delta.py`)

`gated_delta_cuda` consumes channels-last `qkv` `(B, L, 3D)` directly from `causal_conv4` plus raw `ab` `(B, L, 2H)` and dispatches between two backends.

### Register-resident fused recurrence (`B * H >= 32` and `L <= 512`)

Holds one column of $S \in \mathbb{R}^{d_h \times d_h}$ per thread in registers. Backward avoids state checkpoints and `solve_triangular` via the scalar conservation recurrence (accumulated in FP64):

$$
\frac{\partial \mathcal{L}}{\partial \log \alpha_t} = Z_{t-1}, \qquad Z_{t-1} = Z_t + \langle o_t, do_t \rangle - \langle u_t, du_t \rangle + \langle p_t, dp_t \rangle
$$

followed by one forward replay pass with the exact L2-norm Jacobian.

### Chunk-32 parallel WY Tensor-Core (`L > 512` or `B * H < 32`)

Parallelizes $32 \times 32$ triangular WY solves and local outputs across all $B \cdot H \cdot \lceil L / 32 \rceil$ chunks, keeping SMs busy at $B = 1$, cutting sequential depth by $32\times$, and running intra/inter-chunk matmuls on TF32 Tensor Cores (`mma.sync.aligned.m16n8k8`).

## 4. Sliding-Window GQA, Conv4, Householder Scan, and Fused Ops

- `wsn/kernels/flash_swa.py`: calls cuDNN/FlashAttention-2 `scaled_dot_product_attention(..., is_causal=True, enable_gqa=...)` whenever $L \le W$. For $L > W$, runs a block-tiled BF16 Tensor-Core (and FP32 fallback) causal sliding-window GQA kernel in $O(B H L W)$ compute and $O(B H L)$ memory without building an $L \times L$ mask.
- `wsn/kernels/conv.py`: coalesced channel-tiled `(B, L, C)` depthwise conv1d (`k = 4`) with register shift window, optional fused SiLU, and a single-launch fused `dx`/`dw` backward kernel. Keeping `(B, L, C)` contiguous lets `F.scaled_dot_product_attention` stay on FlashAttention-2.
- `wsn/kernels/householder.py`: fuses Householder pair products and chunked prefix scans. Backward uses orthogonality ($P_t^\top P_t = I$) via one reverse cumulative sum $S_{\mathrm{rev}}[t] = \sum_{s \ge t} P_s^\top dP_s$, giving $dT_t = P_t S_{\mathrm{rev}}[t] P_{t-1}^\top$.
- `wsn/kernels/ops.py`: fuses `ab` L2-norm + split (`ab_l2n_split`), overwrite-only QKV transpose + warp-shuffle `w` L2-norm (`ow_ledger_prep`), `P^T v[:8]` packing (`ledger_prep`), rotate-back + `lerp` + sigmoid gate (`ledger_epilogue`), `transpose_mul_sigmoid`, and `RMSNorm * SiLU(gate)` (`onorm_silu_gate`).

## 5. CUDA-Graph Autoregressive Decode (`wsn/kernels/decode.py`)

`FastDecodeCache` pre-allocates static buffers and fuses single-step kernels for every block type:

- `gdn_step_f32_kernel`: fused conv4 shift + L2-norm + $S_t$ update for `G`.
- `ow_ledger_step_f32_kernel`: overwrite-only Ledger decode (`dv = dh`) for `W` with permanent survival eviction (`S_cache[j] < log(tau)` set to `-1e38f`).
- `ledger_step_f32_kernel`: full Ledger decode with $O(1)$ incremental frame update $P_t = T_t P_{t-1}$ and permanent eviction for `E`.
- `swa_gqa_step_f32_kernel`: race-free GQA circular ring-buffer decode for `S`, storing at most $\min(W, L_{\max}) \cdot H_{\mathrm{kv}}$ entries.

Evicted Ledger entries are skipped without loading `K`, `V`, or `W` from HBM while keeping tensor shapes static for `torch.cuda.CUDAGraph` replay.
