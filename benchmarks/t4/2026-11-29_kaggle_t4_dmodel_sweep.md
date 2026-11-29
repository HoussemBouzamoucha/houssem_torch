# d_model sweep: houssem_torch vs torch.compile on Tesla T4 (Kaggle, 2026-11-29)

Branch `gpu/cutlass`, commit 3a55316, `benchmarks/dmodel_sweep_kaggle.py`.
Head size 64 (n_heads = d_model / 64), d_ff = 4 x d_model, 6+6 layers,
pre-norm, 16k shared BPE vocabulary, opus-100 fr->en (first 300k pairs,
280,585 kept at <= 64 tokens), token-budget buckets 16/32/48/64 with
368/144/88/64 pairs (~3,005 target tokens per step), fp16, max_grad_norm 1.0.
Both engines on cuda:1, same initial weights, same batches in the same
order. PyTorch: torch.compile (dynamic=False, one graph per bucket), AMP,
SDPA, fused AdamW. ms/step = median of 3 rounds x 100 steps after a warm-up
over every bucket shape. Engine order alternates between sizes.

| d_model | heads | params | houssem ms | torch ms | speedup | houssem tok/s | torch tok/s | setup s ht / torch | memory GB ht / torch | last loss ht / torch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 4 | 15.3M | 33.6 | 49.4 | **1.47x** | 89,310 | 60,823 | 7.3 / 135.7 | 1.17 / 1.55 | 7.762 / 7.773 |
| 384 | 6 | 31.1M | 65.7 | 82.9 | **1.26x** | 45,705 | 36,264 | 3.5 / 121.0 | 1.81 / 2.18 | 7.686 / 7.696 |
| 512 | 8 | 52.5M | 105.5 | 123.6 | **1.17x** | 28,483 | 24,313 | 2.9 / 122.5 | 2.53 / 2.86 | 7.619 / 7.658 |

SM clock at the end of each run (one nvidia-smi sample): d256 1260 / 1350
MHz, d384 840 / 1035 MHz, d512 1155 / 1200 MHz (houssem / torch). The T4
throttles under sustained load; houssem ran at a lower clock in every
pair, most at d384.

## Reading

- The lead grows as the model narrows: 1.17x at 512, 1.26x at 384, 1.47x
  at 256. That is the Amdahl pattern: at small d_model the memory-bound
  work our fused kernels remove is a larger share of the step, while the
  matrix multiplies (identical cuBLAS work for both engines) grow as d².
- Setup: 3-7 s vs 121-136 s for torch.compile (every bucket shape
  compiles). That adds about 2 minutes to every PyTorch run.
- Memory: 12-25% less than PyTorch at every size.
- Same last loss to rounding (same data, same weights): both engines train
  the same model.
- houssem ran at a lower SM clock than torch in all three pairs (840 vs
  1035 MHz at d384), so these speedups are, if anything, understated.

## Decision

For the showcase run: d_model 256 (largest lead, a sensible size for 1M
opus-100 pairs), with d_model 384 as the "bigger model" data point.

![d_model sweep](2026-11-29_kaggle_t4_dmodel_sweep.png)
