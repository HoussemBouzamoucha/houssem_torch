# houssem_torch flash attention vs torch SDPA, Kaggle T4 (2026-12-01)

Two runs of [`benchmarks/flash_bench.py`](../flash_bench.py) at commit
`da7d1ed` (branch `gpu/flash-attn`), one Tesla T4. Self-attention, fp16,
d_model 512, B·L ≈ 4096 tokens, dropout 0.1, a quarter of each sentence
padding, Q/K/V bias gradients on. torch = `F.scaled_dot_product_attention`
with a boolean mask (memory-efficient kernel) on pre-split heads, no bias add.

The contenders take turns in each of 10 repetitions (20 calls each), and
"vs torch" is the median of the per-repetition ratios, so they all see the
same clock. The T4 sat at its 70 W power cap throughout (SM clock
1150–1500 MHz of 1590, 46–59 °C, never thermally limited); ratios spread
±5% across repetitions. Earlier non-interleaved runs swung 2× from that
clock drift and are discarded.

## Bottom line

- **d_k 64: we beat torch at every length.** L ≤ 64 uses the whole-sequence
  kernel (1.11× / 1.21× non-causal / causal); the flash kernels win from
  L 100 up, increasingly so when causal (tiles above the diagonal are skipped).
- **Tiles 32,4,4,32 beat the old d_k 64 default 64,4,4,64 by 15–28%**, now
  the default for every head size (`flash_config`).
- **d_k 128 non-causal trails torch (0.76–0.94×, 1.07× at L 192)**, the
  backward (`flash_bwd_q` + `flash_bwd_kv`) being the gap; causal wins
  1.04–1.53× from L 100. No swept tiling fixes it.

## Flash (forward + backward) vs torch, default tiles of that run

us = fwd + bwd sum. d_k 64 at 64,4,4,64, d_k 128 at 32,4,4,32.

| d_k | L | causal | whole | flash | torch | flash vs torch |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 0 | **625** | 869 | 695 | 0.79× (whole 1.11×) |
| 64 | 64 | 1 | **434** | 641 | 524 | 0.82× (whole 1.21×) |
| 64 | 100 | 0 | – | 859 | 860 | 1.00× |
| 64 | 100 | 1 | – | 751 | 869 | 1.16× |
| 64 | 128 | 0 | – | 792 | 845 | 1.07× |
| 64 | 128 | 1 | – | 695 | 850 | 1.22× |
| 64 | 192 | 0 | – | 970 | 1113 | 1.15× |
| 64 | 192 | 1 | – | 781 | 1122 | 1.43× |
| 64 | 256 | 0 | – | 1158 | 1377 | 1.19× |
| 64 | 256 | 1 | – | 895 | 1402 | 1.57× |
| 128 | 64 | 0 | – | 721 | 547 | 0.76× |
| 128 | 64 | 1 | – | 701 | 544 | 0.78× |
| 128 | 100 | 0 | – | 796 | 789 | 0.99× |
| 128 | 100 | 1 | – | 700 | 793 | 1.13× |
| 128 | 128 | 0 | – | 873 | 743 | 0.85× |
| 128 | 128 | 1 | – | 714 | 745 | 1.04× |
| 128 | 192 | 0 | – | 1040 | 1105 | 1.07× |
| 128 | 192 | 1 | – | 741 | 1129 | 1.53× |
| 128 | 256 | 0 | – | 1236 | 1155 | 0.94× |
| 128 | 256 | 1 | – | 854 | 1191 | 1.39× |

## Tile sweep (BK,NWF,NWK,BQ), flash vs torch

| d_k | L | causal | 64,4,4,64 | **32,4,4,32** | 32,4,2,32 | 64,2,4,64 | 32,2,2,16 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 128 | 0 | 1.06× | **1.25×** | 1.20× | 0.80× | 1.10× |
| 64 | 128 | 1 | 1.24× | **1.58×** | 1.53× | 0.91× | 1.41× |
| 64 | 256 | 0 | 1.20× | **1.39×** | 1.29× | 0.84× | 1.19× |
| 64 | 256 | 1 | 1.61× | **2.06×** | 1.83× | 1.04× | 1.67× |
| 128 | 128 | 0 | – | **0.85×** | 0.67× | – | 0.69× |
| 128 | 128 | 1 | – | **1.04×** | 0.82× | – | 1.04× |
| 128 | 256 | 0 | – | **0.91×** | 0.66× | – | 0.74× |
| 128 | 256 | 1 | – | **1.39×** | 0.94× | – | 1.18× |

– : BK 64 at d_k 128 does not fit in shared memory.

## One-pass (FlashAttention-2 atomic) backward vs split backward

Run at commit `9c77820`: `flash_bwd_pre` + `flash_bwd_atomic` +
`flash_bwd_post` (S and P computed once over key blocks, dQ added to an
fp32 buffer with atomics) against the split `flash_bwd_q` + `flash_bwd_kv`
(S and P recomputed in both, no atomics), same forward, interleaved.

At the default tiles 32,4,4,32 the one-pass backward loses at d_k 64
(0.71-0.91x of split, forward + backward) and ties at d_k 128 (0.95-1.04x).
Each at its best tiling (atomic 32,4,4,16 vs split 32,4,4,32), us fwd + bwd:

| d_k | L | causal | split | atomic | atomic vs split |
|---:|---:|---:|---:|---:|---:|
| 64 | 128 | 0 | 724 | 707 | 1.02× |
| 64 | 128 | 1 | 592 | 598 | 0.99× |
| 64 | 256 | 0 | 1059 | 1049 | 1.01× |
| 64 | 256 | 1 | 748 | 805 | 0.93× |
| 128 | 128 | 0 | 877 | 852 | 1.03× |
| 128 | 128 | 1 | 713 | 674 | 1.06× |
| 128 | 256 | 0 | 1277 | 1200 | 1.06× |
| 128 | 256 | 1 | 871 | 869 | 1.00× |

A draw (−7% … +6%), and d_k 128 non-causal still trails torch. The limit on
the T4 is shared memory per block, not the recomputation: the dS^T tile
takes the d_k 64 kernel from ~28 KB to 34 KB, i.e. from two blocks per SM
to one, which is where it loses most; with BQ 16 (27 KB) it is back to two
and ties. At d_k 128 both kernels run one block per SM. The atomics also
make dQ non-deterministic. Decision: the split backward stays the default;
the one-pass kernels stay as a tested experiment, not wired into TrainStep.
