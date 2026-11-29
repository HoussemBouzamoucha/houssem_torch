# CUTLASS FFN epilogues on Tesla T4 (Kaggle, 2026-11-29)

Branch `gpu/cutlass`, commit 2684ef3 (step 1: kernels only, not in the
TrainStep). `benchmarks/cutlass_bench.py`, d_model 512 -> d_ff 2048, fp16,
median of 5 rounds x 50 launches (GPU timer). CUTLASS v3.5.1 built with
nvcc 13.0 for sm_75 (Kaggle has nvcc at /usr/local/cuda/bin; only
deprecation warnings). Tests: test_cuda_cutlass + test_cuda_graphs +
test_cuda_train_step, 44/44 passed.

Best CUTLASS tile vs the current path (cuBLAS + our kernel, p = 0.1), us:

| rows M | fwd: cuBLAS + bias_act | fwd: CUTLASS bias+ReLU (tile) | speedup | bwd: cuBLAS + act_bwd | bwd: CUTLASS mask + bias sum (tile) | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 168.6 | 105.3 (128x256) | 1.60x | 158.8 | 111.3 (128x128) | 1.43x |
| 2048 | 296.5 | 183.0 (128x128) | 1.62x | 284.2 | 247.7 (128x128) | 1.15x |
| 4096 | 568.0 | 407.7 (256x128) | 1.39x | 543.2 | 530.6 (256x128) | 1.02x |
| 8192 | 1091.5 | 842.4 (128x256) | 1.30x | 1100.4 | 1137.1 (128x256) | 0.97x |

Plain cuBLAS GEMM (the multiply alone), us: fwd 106.7 / 117.9 / 268.5 /
733.5, dgrad 113.8 / 170.0 / 381.8 / 779.1.

Accuracy vs cuBLAS + kernel (p = 0): forward max error 6.6e-4 of the
largest value (CUTLASS rounds once, fp32 acc + bias; the current path
rounds u to fp16 first). dgrad: identical (0 error).

## Reading

- Forward: the fused GEMM costs about the same as cuBLAS's GEMM alone at
  small M, so the elementwise pass is nearly free. 1.3-1.6x on the FFN
  up-projection. The CUTLASS forward has no dropout yet; dropout in the
  epilogue is a hash per element, so most of the gain should stay.
- Backward: wins only at small M. At M >= 4096 the CUTLASS GEMM with a
  column-major B and a source read is slower than cuBLAS, which eats the
  saved pass. The extra bias-sum GEMM also costs (the current act_bwd sums
  the bias with atomics while it passes over the data).
- The best tile changes with M, and the timings are noisy (T4 clocks drift
  under load; 128x128 at M=8192 was 1112 vs 842 us for 128x256). Pick the
  tile per shape at startup by timing, like `tune_gemms`.
- Estimated at 64x64x64 (M = 4096, 12 FFN layers): forward saves about
  12 x 160 us = 1.9 ms per step (~2.5% of ~81 ms), backward about 0. The
  ReLU path also no longer needs the pre-activation `u`: -200 MB of
  activations at that shape.
