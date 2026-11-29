# Showcase: time to BLEU, houssem_torch vs torch.compile on Tesla T4 (Kaggle, 2026-11-29)

Branch `gpu/cutlass`, commit d2d030f, `benchmarks/showcase_kaggle.py`
(Kaggle "Save & Run All", fresh session, cuda:1 for both engines).

Setup: opus-100 fr->en, 933,333 training pairs <= 64 tokens, 16k shared BPE
vocabulary, head size 64, d_ff = 4 x d_model, 6+6 layers, pre-norm,
token-budget buckets 16/32/48/64 with 368/144/88/64 pairs (~3,014 target
tokens per step, 1.84 epochs in 10,000 steps), Noam schedule (warmup 2000),
fp16, clip 1.0. Same initial weights, same batches in the same order, same
schedule for both engines; engine order alternates between sizes. PyTorch:
torch.compile (one graph per bucket), AMP, SDPA, fused AdamW. Wall time
includes setup and torch.compile; BLEU evaluation is excluded. BLEU:
sacreBLEU on the 2,000 opus-100 test sentences, both engines decoded by the
same houssem_torch GPU decoder (PyTorch weights copied into it).

| d_model | params | engine | wall s | steady ms/step | greedy BLEU | beam4 BLEU | training memory GB |
|---:|---:|---|---:|---:|---:|---:|---:|
| 256 | 15.3M | houssem_torch | **388** | 37.7 | 22.74 | 23.60 | 1.17 |
| 256 | 15.3M | torch.compile | 673 | 52.4 | 22.73 | 23.39 | 1.55 |
| 384 | 31.1M | houssem_torch | **679** | 67.7 | 23.76 | 24.81 | 1.81 |
| 384 | 31.1M | torch.compile | 992 | 86.8 | 23.57 | 24.50 | 2.17 |

Time to reach a greedy BLEU (wall seconds, incl. setup):

| d_model | BLEU | houssem_torch s | torch.compile s | speedup |
|---:|---:|---:|---:|---:|
| 256 | 10 | 110 | 290 | 2.63x |
| 256 | 15 | 146 | 339 | 2.33x |
| 256 | 20 | 233 | 464 | 1.99x |
| 256 | all 10,000 steps | 388 | 673 | 1.73x |
| 384 | 10 | 176 | 345 | 1.96x |
| 384 | 15 | 233 | 415 | 1.78x |
| 384 | 20 | 373 | 588 | 1.57x |
| 384 | all 10,000 steps | 679 | 992 | 1.46x |

Greedy BLEU every 1,000 steps (houssem / torch):
- d256: 0.71/0.52, 4.89/4.37, 12.87/12.37, 16.55/16.53, 18.49/18.10,
  20.18/19.99, 20.66/20.86, 21.61/21.76, 21.74/21.99, 22.74/22.73
- d384: 0.70/0.88, 5.44/5.40, 13.48/13.75, 17.22/17.30, 19.02/19.50,
  21.01/20.96, 21.33/21.16, ~22.3/22.16, 22.82/22.94, 23.76/23.57
  (houssem's step-8000 log line was dropped from the notebook output; the
  evaluation ran, and the chart shows ~22.3)

![BLEU vs wall time](2026-11-29_kaggle_t4_showcase_time_to_bleu.png)

## Reading

- Same quality: final BLEU equal within noise (d256 22.74 vs 22.73, d384
  23.76 vs 23.57; beam 23.60 vs 23.39 and 24.81 vs 24.50), and the training
  losses track each other step by step. The two engines train the same
  model; only the speed differs.
- Per step: 1.39x (d256) and 1.28x (d384) faster than torch.compile.
- Setup: torch.compile spends about 2.5 minutes before its first 1,000 steps
  are done (201 s vs 49 s at d256). That is why the speedup is largest at
  low BLEU targets (2.63x to BLEU 10) and shrinks towards the per-step ratio
  over a longer run.
- Memory: 17-24% less.
- Clocks: SM ~1590 MHz for both engines throughout. One 585 MHz sample in
  torch d384 at step 5000, but that 1,000-step segment took the normal ~86 s.

## Limits of the claim

One session and one seed, on a T4. The configuration is inside houssem_torch's
fast path: sentences <= 64 tokens (fused attention) and head size 64. Longer
sequences and 128-dim heads currently fall back to slower kernels.
