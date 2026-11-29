# CUTLASS FFN epilogues in the whole TrainStep on Tesla T4 (Kaggle, 2026-11-29)

Branch `gpu/cutlass`, commit b60897d. `benchmarks/step_modes_bench.py`,
`configs/transformer_base.json`, fp16, max_grad_norm 1.0, median of 5
rounds x 20 steps (wall clock). GPU tests: 62/62 passed (test_cuda_cutlass,
test_cuda_graphs, test_cuda_train_step, test_cuda_decoder), including
fp16 finite differences with dropout, both with and without CUTLASS.

`cutlass_ffn=True`: the FFN up-projection with bias + ReLU + dropout fused
into a CUTLASS GEMM. The pre-activation is not stored. The backward uses
CUTLASS (mask from a != 0) + a bias sum, or cuBLAS + a mask kernel; the
tile and the way are picked by timing at startup.

| B x S x T | plain ms | cutlass ms | vs plain | cutlass + graphs ms | vs plain | memory GB plain -> cutlass |
|---|---:|---:|---:|---:|---:|---:|
| 32x32x32 | 27.13 | 26.58 | 1.021x | 26.61 | 1.020x | 1.25 -> 1.20 |
| 64x32x32 | 43.81 | 43.12 | 1.016x | 43.29 | 1.012x | 1.57 -> 1.47 |
| 64x64x64 | 80.95 | 81.08 | 0.998x | 81.79 | 0.990x | 2.19 -> 1.99 |
| 128x64x64 | 159.24 | 163.93 | 0.971x | 171.06 | 0.931x | 3.42 -> 3.02 |

Losses agree with the plain step to the dropout-mask difference (the
CUTLASS forward draws its FFN masks differently, same distribution).

Startup choices (us per call; tile 0 = 128x128, 1 = 128x256, 2 = 256x128):

| rows | forward tiles 0 / 1 / 2 | backward cuBLAS / 0 / 1 / 2 | chosen |
|---:|---:|---:|---|
| 1024 | 81.8 / 90.4 / 90.3 | 133.9 / 104.8 / 105.2 / 107.3 | fwd 0, bwd 0 |
| 2048 | 184.4 / 182.9 / 192.7 | 231.3 / 201.7 / 212.0 / 217.3 | fwd 1, bwd 0 |
| 4096 | 394.9 / 395.5 / 407.2 | 454.9 / 491.4 / 431.5 / 431.5 | fwd 0, bwd 1 |
| 8192 | 975.7 / 824.1 / 1045.7 | 938.0 / 1251.3 / 946.3 / 1163.1 | fwd 1, bwd cuBLAS |

## Reading

- The micro-benchmark's gain does not show up in the whole step. Expected
  about -1.9 ms at 64x64x64 (12 x ~170 us saved on the forward); measured
  +0.1 ms. At 128x64x64 the step is 3% slower. Only the small shapes gain
  (1.6-2%).
- Not explained yet. Possible causes: the T4 runs at its 70 W power cap
  in a sustained step, so a longer tensor-core GEMM costs more than in an
  isolated burst; or cuBLAS does better than CUTLASS next to the other
  kernels (cache, clocks). A profile of the full step
  (benchmarks/trainstep_profile.py with cutlass_ffn) would tell.
- Memory: 4-12% less (no pre-activation buffer), -0.4 GB at 128x64x64.
- Graphs on top of CUTLASS: no extra gain, slower at the largest shape (as
  in the CUDA Graphs run).

## Decision

`cutlass_ffn` stays off by default (`HT_CUTLASS_FFN=1` to try it). It is
useful when memory is the limit (fits ~12% more activations).
