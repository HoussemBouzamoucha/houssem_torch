# CUDA Graphs for the TrainStep on Tesla T4 (Kaggle, 2026-11-29)

Branch `gpu/cuda-graphs`, commit 21ff20e. `benchmarks/graph_bench.py`,
`configs/transformer_base.json` (52.5M parameters), fp16, max_grad_norm 1.0,
median of 5 rounds x 20 steps (wall clock, sync at the end of each round).
Same seeds and batches in both modes. GPU tests: 63/63 passed
(test_cuda_graphs, test_cuda_train_step, test_cuda_decoder, test_cuda_driver).

| B x S x T | eager ms | graph ms | speedup | eager loss | graph loss | loss rel diff |
|---|---:|---:|---:|---:|---:|---:|
| 8x16x16 | 15.97 | 14.65 | 1.090x | 6.42585 | 6.42697 | 1.7e-04 |
| 32x32x32 | 27.24 | 27.34 | 0.997x | 8.79669 | 8.79960 | 3.3e-04 |
| 64x32x32 | 43.83 | 44.02 | 0.996x | 9.10320 | 9.10283 | 4.0e-05 |
| 64x64x64 | 80.93 | 81.93 | 0.988x | 9.50122 | 9.50139 | 1.8e-05 |
| 128x64x64 | 155.04 | 161.89 | 0.958x | 9.55588 | 9.55577 | 1.1e-05 |

The script's "queue ms" column is left out: the host can run at most two
steps ahead (two pinned upload slots), so over 20 steps the queue time
tracks the GPU time and says nothing about launch cost.

## Reading

- Graph replay trains the same as eager launches: losses agree to fp16
  rounding (dropout on, changing lr and token counts).
- The step is GPU-bound at every training shape. Eager launches already
  run ahead of the GPU, so removing them saves nothing from 32x32x32 up.
  Graphs are 1-4% slower at the large shapes (cause not investigated:
  possibly different cuBLAS kernels under capture, or the graph's
  per-node cost).
- Only the tiny 8x16x16 shape gains (9%, 1.3 ms). Even there the step is
  about 14.6 ms of GPU work, mostly the optimizer: AdamW plus the gradient
  zeroing and norm read and write roughly 2 GB per step over 52.5M
  parameters (master, grad, m, v, fp16 copy), about 6-7 ms at the T4's
  320 GB/s.

## Decision

`cuda_graphs` stays off by default (`HT_CUDA_GRAPH=1` to try it). Launch
overhead does not limit training on the T4, so MPK-style mega-kernels are
not worth it for training. Graphs may still pay off for decoding, where
each step is small (about 3.5 ms per greedy step at 128 rows).
