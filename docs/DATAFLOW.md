# pi-H3 DiT: data flow, time budget, fusion plan (864x480, 5 s, 2 steps, B60)

Model: 50 DiT blocks x 2 steps, hidden 5376, 56 heads x 128, ffn 14336 (fc1 = 2 x 14336 gated), M = 15491 tokens (92 text, 414 audio, 14985 video).
All numbers below are measured (torch.profiler device time, warm run, bench/prof.txt of 2026-12-07) unless marked *estimate*.

## Time budget (device time 35.2 s; wall 38.0 s)
| item | s | share | notes |
|---|---|---|---|
| attention (oneDNN micro_sdpa, bf16) | 14.8 | 42% | custom INT8 FA: 7.7 s measured at kernel level (91 TOPS-eq); sparse step 2 at rho 0.1-0.2 -> ~4-4.5 s *estimate* |
| INT8 GEMM (`_int_mm`) | 10.5 | 30% | 1.194 POP total -> 114 TOPS effective (58% of 197 peak); 85% of peak = 7.1 s |
| aten::copy_ | 2.56 | 7% | includes a 1.71 s device->host memcpy (source not yet identified) |
| `_epilogue` (dequant) | 1.77 | 5% | Triton, per linear |
| aten::cat (CatArrayBatchedCopy) | 1.10 | 3% | source not yet identified |
| addcmul_ (gated residual) | 0.88 | 2.5% | 2 per block per segment |
| aten::mm (bf16, 5600 calls) | 0.61 | 1.7% | ConvRot Hadamard rotation of activations (256x256 blocks) |
| RMSNorm (`_fused_rms_norm`) | 0.60 | 1.7% | |
| mul_ / mul (modulate scale, shift) | 0.57 + 0.51 | 3% | `_mod_scale_shift`, per segment |
| `_quant_rows` | 0.48 | 1.4% | |
| silu | 0.33 | 1% | swiglu path |
| add_, mean, misc | ~0.5 | | |
| not on device (wall - device) | 2.8 | 7% | keyframe VAE encode, DWD output, audio decode, file save, host gaps |

"Other" (everything except attention and `_int_mm`) = 9.9 s. Each of the entries is memory-bound traffic over [15491 x 5376] bf16 tensors (166 MB) or larger.

## Per-block data flow (current) and what is redundant
```
x (bf16 [M,5376])
 1 RMSNorm(x)                          read x, write h                         (fused_rms_norm)
 2 h *= (1+scale); h += shift          2 passes over h per segment (3 segments)(mul_, add_, + tiny _mod_row copies)
 3 qkv_proj: ConvRot rotate (mm 256x256) -> quant rows (int8 + scale) -> _int_mm -> _epilogue dequant -> bf16 [M,21504]
      = 4 kernels, 3 intermediate tensors (rotated bf16, int8, int32 acc) written + read
 4 rms_rope_split_half_ on q,k (in place on the qkv buffer)
 5 q/k/v .transpose(0,1) -> [1,H,L,D] strided views -> SDPA   (copy_ if the kernel needs contiguous)
 6 SDPA out [1,H,L,D] -> transpose/reshape -> [M,7168] copy
 7 out_proj: rotate -> quant -> _int_mm -> _epilogue -> bf16 [M,5376]
 8 x.addcmul_(attn_out, gate)          per segment
 9 RMSNorm(x); modulate                (as 1-2)
10 fc1: rotate -> quant -> _int_mm -> _epilogue -> bf16 [M,28672]   (largest tensor: 888 MB written, read again)
11 swiglu (silu * up) + cat?           -> [M,14336]
12 fc2: rotate -> quant -> _int_mm -> _epilogue -> bf16 [M,5376]
13 x.addcmul_(mlp_out, gate)
```
Redundant work (to be eliminated): the bf16 outputs of every linear (written by `_epilogue`, read by the next op), the separate rotate / quant / modulate / norm passes, transposes of q/k/v/out, the standalone gated residual adds.

## Target fused kernels (design)
- **F1 prologue**: RMSNorm + modulate (scale/shift) + ConvRot Hadamard (256-group) + int8 row-quant in ONE kernel: reads x once (bf16), writes int8 [M,5376] + row scales. Replaces ops 1,2,(3a,3b),9,(7a,7b),(10a,10b) -> saves ~ norm 0.6 + mul/mul_ 1.1 + mm 0.6 + quant_rows 0.5 = 2.8 s *estimate* (kernel traffic: 1 read + 1/2 write instead of ~8 passes).
- **F2 qkv epilogue**: dequant + per-head RMSNorm(q,k) + RoPE + quantisation of Q,K to int8 per (head,row) with scales + write in the attention's DPAS A/B tile layout; V with a static per-head per-dim scale (calibrated). Removes ops 4,5 and the attention's own packing; the attention kernel then reads packed int8 directly.
- **F3 out_proj epilogue**: dequant + gate multiply + residual add into x (in place): removes `_epilogue` bf16 tensor + addcmul_ (0.88 s).
- **F4 fc1 epilogue**: dequant + swiglu + int8 quantisation with per-(row, 256-group) scales (same group size as the ConvRot) -> fc2 consumes int8 directly; removes the 888 MB bf16 tensor, silu, cat, quant_rows for fc2.
- **F5 fc2 epilogue**: as F3.
- **GEMM**: pre-packed DPAS-order weights (xeflash technique), 85% of peak target (7.1 s).
- **Attention**: fully INT8 dense (7.7 s measured at kernel level) + sparse step 2.

## Open measurements (need the GPU)
1. identify the 1.71 s device->host memcpy and the 1.10 s cat (PROF_D2H=1, torch.profiler with stack).
2. launch count and CPU-side gaps (profiler: CPU total 34.4 s vs device 35.2 s -> device bound; the 2.8 s wall-device gap is outside the sampler).
3. `RoundedRangeKernel` wrappers: for custom kernels use nd_range with a divisible global size (spill 1792 B -> 0 B on FAJ<2,4>); audit the Triton/oneDNN kernels for the same.
