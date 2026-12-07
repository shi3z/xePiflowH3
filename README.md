# xePiflowH3 — pi-H3 (MiniMax H3, 2-step) on Intel Arc Pro B60

A port and speed-up of **pi-H3 1.5** (2-step pi-Flow distillation of MiniMax H3, with the DWD decoder-free head) to an
**Intel Arc Pro B60 (Battlemage, 24 GB)** running PyTorch XPU on Linux, via ComfyUI + [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow).

It generates a **5 s, 24 fps video with synchronized audio in 2 denoising steps**. On the B60 (single card):

| 5 s clip, warm, models loaded | stock ComfyUI on XPU | this repo | 
|---|---|---|
| 864x480  | 50.7 s (4 runs: 50.1-51.1) | **38.0 s** (5 runs: 37.1-40.1) — 1.33x |
| 1344x768 | 169.3 s (1 run) | **152.2 s** (2 runs: 151.2, 153.2) — 1.11x, VRAM-bound (see below) |

Cold start (first run after launching the server: load the 27 GB text encoder + 21 GB DiT) is about 200-250 s.
For reference, the earlier 8-step Turbo-LoRA setup on the same card took ~16 s/step at 864x480 (404 s cold).

![comparison](pih3_gpu_comparison.png)

> **Honest comparison with NVIDIA.** The NVIDIA bars are *published* numbers from the pi-H3 announcement pages
> (RTX 3090: 14.6 s at 864x480 and 34.6 s at 1344x768; H100 about 6.2 s and B200 3.8 s at ~768p). They were **not measured here**
> and use the Spark sparse-attention kernel, while the B60 runs use dense attention. **The B60 does not beat an RTX 3090 on this model**
> (about 2.6x slower at 864x480, 4.4x at 1344x768). See "Why not faster" below.

## Samples

Same seed (102), same prompt, 864x480, 5 s with audio (`samples/`):

| stock ComfyUI XPU path | this repo (native int8 + fused kernels) |
|---|---|
| [`baseline_864x480_5s_seed102.mp4`](samples/baseline_864x480_5s_seed102.mp4) | [`optimized_864x480_5s_seed102.mp4`](samples/optimized_864x480_5s_seed102.mp4) |

![frame 60](samples/frame60_stock_vs_optimized_seed102.png)

The two videos are not bit-identical (PSNR 24.5 dB between them; a stock-vs-stock rerun of the same seed gives 23-30 dB, because
ops are not deterministic and int8 activation quantization adds noise), but content and quality are the same.
Prompt (MiniMax H3 prompting format) is in `run_pih3.py`.
Generated with MiniMax H3 / pi-H3 weights: see the licenses below.

## What was done

1. **Port.** ComfyUI 0.47 + ComfyUI-piFlow run on XPU unmodified. Pipeline: `pi_h3_1_5_2step_dwd_adapter_int8_convrot` on the
   `minimax_h3_fl2va_pruned_int8_convrot` DiT, Qwen3-VL-32B int8_convrot text encoder, `pi-Flow Scheduler` (`max_raw_t=1.0`,
   `final_step_size_scale=0.5`), `euler`, DWD decode (no video-VAE decoder), `MiniMaxH3SigmaShift` 12/3.
   `run_pih3.py` builds the API graph (equivalent to `pi-H3-1_5-DWD.json`, minus the CUDA-only sparse-attention node).
2. **Native int8 on XPU** (`custom_nodes/xpu_int8.py`). ComfyUI hard-disables int8 compute on Intel XPU, so the int8_convrot weights were
   dequantized to bf16 and run through bf16 GEMM. `torch._int_mm` on the B60 reaches ~150-177 TOPS vs ~96 TFLOPS for bf16 matmul
   (measured, 15488x5120x5120), so enabling it matters. But comfy-kitchen's eager int8 path is *slower* than bf16 end to end
   (54 s vs 50 s) because per-row activation quantization and output scaling are many elementwise passes.
3. **Fused int8 linear** (`custom_nodes/int8fast.py`, hooked in by `xpu_int8.py`). ConvRot Hadamard rotation (batched matmul) →
   one Triton kernel for per-row abs-max + quantize → `torch._int_mm` on the *transposed view* of the weight (no copy) →
   one Triton epilogue (int32 × row-scale × channel-scale + bias → bf16), chunked along M so the int32 accumulator is capped (768 MB).
   Per layer, at the real model shapes (M=15488, `bench/bench_lin.py`): 1.3-1.9x faster than bf16 matmul and ~2x faster than the eager int8 path.
   Accuracy vs an fp32 reference: 0.93% relative error (stock eager int8: 0.98%).

End to end this takes sampling from ~23.5 s/step to ~17.2 s/step at 864x480.

## Profile (864x480, device time, 2 steps)

| | stock (bf16 emulated int8) | this repo |
|---|---|---|
| GEMM | 19.5 s (39%) | `_int_mm` 10.5 s (30%) + quant/epilogue ~2.3 s |
| attention (oneDNN `micro_sdpa`) | 15.9 s | 14.8 s (42%) |
| casts / cat / elementwise / norms | ~9 s | ~7 s |
| total device time | 49.7 s | 35.2 s |

Measured peaks on this card: int8 `_int_mm` ~150-177 TOPS, bf16 matmul ~96 TFLOPS, oneDNN SDPA ~53 TFLOPS (bf16, head_dim 128).

## Why not faster (and why the RTX 3090 is out of reach here)

* int8 GEMM alone is ~10.5 s of the ~35 s of device time, already close to what this card delivers (measured 150-177 TOPS; vendor peak is roughly
  197 TOPS for the B60 vs ~284 TOPS int8 for an RTX 3090 — approximate spec-sheet figures, not measured here).
  The GEMM alone is ~70% of the 3090's *total* published time (14.6 s), which would leave ~4 s for attention (14.8 s dense today) and everything else.
* Attention is dense: ComfyUI's Sol-Attn / Spark-Attn need CUDA kernels and fall back to dense on XPU.
* 1344x768: the 20 GB DiT plus activations do not fit in 24 GB, about 5 GB of weights are offloaded over PCIe Gen3 x8 every step.

## Experiments that did not pay off

* `--enable-triton-backend` of comfy-kitchen alone: no gain (54 s).
* Eager native int8 alone: slower (54 s).
* Caching transposed int8 weights: doubled weight memory, offload thrash, 2x slower. (Fixed by `_int_mm(q, w.t())`, which accepts the view.)
* Hand-written Triton flash-attention with plain pointers: ≤18 TFLOPS vs 53 for oneDNN. (`bench/fa_triton.py`, not used.)
* **Experimental sparse attention** (`custom_nodes/sparse_attn.py`, `sparse_xpu.py`, **off by default**): Sol-Attn-style adaptive block-sparse
  attention (per head/query block top-k key blocks by pooled q·k, one batched oneDNN SDPA after a contiguous `index_select` gather;
  the optional summary term for unselected blocks rides in a 128→192 extra head-dim channel, verified against an explicit reference: cos 1.0000).
  - Kernel-level: attention 130 ms → ~34 ms per call at kk=3 (20% of keys) in isolation.
  - End to end, sparse in **both** steps: ~14.1 s/step (32 s wall at 864x480) but video quality collapses (PSNR 16-17 dB vs dense; composition changes,
    on-screen text breaks). The summary term did not fix it (16.6 dB) and was slower.
  - Sparse in the **second step only** keeps quality (PSNR 23.6 dB for kk=3 and 24.3 dB for kk=6 with dense first/last blocks, vs 23-26 dB for
    dense-vs-dense reruns), but its wall-clock gain was **not cleanly measured** (the server's allocator degraded after many shape changes and a
    clean re-run was lost to a crash). Expected gain is a few seconds. Treat as unvalidated, n=1 per config.

## Reproduce

```bash
# hardware: Intel Arc Pro B60 (or other Battlemage), Level Zero driver, Linux; ~70 GB disk; git, uv, hf CLI
XEPI_ROOT=/data/xepiflow ./setup.sh            # ComfyUI 237920dcc, ComfyUI-piFlow f259c78, torch 2.15.0+xpu, triton 3.9.0, weights
XPU_INT8=1 ./restart.sh                         # optimized (omit XPU_INT8 for the stock path); GPU index via ONEAPI_DEVICE_SELECTOR (default level_zero:1)
$XEPI_ROOT/.venv/bin/python run_pih3.py demo 864 480 124 1     # NAME W H FRAMES SEED; FRAMES = 17k+5 (124 = 5 s at 24 fps)
```

* Use a new seed per run when timing (ComfyUI returns an identical graph from cache in ~2 s). `SALT=<n>` perturbs the graph without changing results materially.
* `SPARSE_ATTN=1 XPU_INT8=1 ./restart.sh` plus a `sparse.cfg` JSON in `$XEPI_ROOT` enables the experimental sparse path (see `custom_nodes/sparse_xpu.py`).
* `PROF=1` (`prof_patch.py`) dumps a torch.profiler table of the second sampling run to `$XEPI_ROOT/prof.txt`.
* Micro-benchmarks and checks: `bench/` (`bench_lin.py` per-layer linear, `chk.py` accuracy, `bench_sdpa.py`, `bench_sparse.py`, `test_sparse.py`, ...).
* `qual.py REF.mp4 TEST.mp4` prints PSNR of two same-seed videos; `plot_compare.py` draws the chart.

## Environment of the measurements

Intel Arc Pro B60 24 GB (one of two in the box, used alone), PCIe 3.0 x8 link, i7-8700, 60 GB RAM, Ubuntu (kernel 7.0), Level Zero 1.34,
PyTorch 2.15.0+xpu, Triton 3.9.0, Python 3.12. Wall time = request to finished mp4 via the ComfyUI API, models resident, prompt encoding cached.
Sample sizes are small (n=1 to 5); no confidence intervals.

## Licenses

Weights are **not** included. MiniMax H3 is under the MiniMax H3 Community License; the pi-H3 adapters are derivatives of it
(see [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3)). The sample videos were generated with those weights and are subject to the same terms.
ComfyUI (GPL-3.0) and ComfyUI-piFlow keep their own licenses. No license has been chosen yet for the code in this repository.
