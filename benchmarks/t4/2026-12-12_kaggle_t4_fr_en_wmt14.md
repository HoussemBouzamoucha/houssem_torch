# houssem_torch vs PyTorch DDP on a real project: fr→en WMT14 (Kaggle, 2026-12-12)

The second end-to-end test of houssem_torch driven by the outside fr→en
project, and the first with a PyTorch baseline set up identically: both runs
train on two T4s with the same data, batches, split over the GPUs, optimizer,
schedule, evaluation and early stopping. They differ only in the engine.

- houssem_torch: `main` at `626b092`.
- Project: branch `houssem-engine`. Scripts:
  `src/training/train_houssem.py` (engine training, `46869d7`),
  `src/training/train_torch_ddp.py` (PyTorch DDP mirror of it, `515b318`),
  `scripts/bench_houssem_vs_torch.py` (engine benchmark, warm-up fix `e6eb3d2`),
  `scripts/prepare_wmt14.py` (data).
- Kaggle "GPU T4 x2", two notebooks on separate accounts.

## Setup

WMT14 fr→en: a seeded random sample of the WMT14 training corpus, cleaned to
200,000 pairs (189,259 within 100 tokens are trained on), newstest2013 as
validation (2,959 pairs), newstest2014 as test (3,003). Joint BPE, 8,000
tokens. Both notebooks built the data independently and got identical files
(sha1 `dedffd18…` train.fr, `21988310…` train.en, `cab63434…` vocabulary).

Pre-LN Transformer, d_model 256, 4 heads (head size 64), 4+4 layers, d_ff 512,
dropout 0.1, 7.3M parameters. Label smoothing 0.1, Adam (0.9, 0.98, 1e-9, no
weight decay), inverse-sqrt schedule with 4,000 warmup steps, gradient
clipping 1.0, fp16 with a dynamic loss scale (65,536, growth every 2,000
steps).

| | PyTorch DDP (`train_torch_ddp.py`) | houssem_torch (`train_houssem.py`) |
|---|---|---|
| batches | 128 sentences per length bucket (16/24/32/48/64/100 tokens), same per-epoch order | same |
| two GPUs | one batch per GPU per step (global 2×128); loss normalised by the step's target tokens over both GPUs | same |
| step | the project's model, autocast fp16 + GradScaler + clip + Adam; DDP fp32 gradient all-reduce overlapped with backward | compiled engine step (fused fp16 kernels, flash attention on the 100-token bucket); fp16 gradient all-reduce after backward |
| filler rows | the empty rows padding a bucket's last batch are dropped | kept (no loss, no gradient) |
| evaluation | every 2,000 steps: val loss on the same val batches, greedy BLEU on 500 val sentences (no English-only restriction) with PyTorch's decoder | same, with the engine's decoder |
| stopping | 5 evaluations without val loss improvement, best checkpoint kept | same |

## End to end (2 T4s each)

| | PyTorch DDP | houssem_torch |
|---|---:|---:|
| step time | 95.4 ms | 34.8 ms |
| training throughput (target tokens/s) | 96,202 | 263,646 (**2.74×**) |
| steps run | 72,000 (stopped early) | 86,000 (stopped early) |
| best checkpoint | step 62,000 | step 76,000 |
| best val loss | 3.1196 | 3.1133 |
| **time to best checkpoint** | 98.5 min | 44.1 min (**2.23×**) |
| total training time | 114.5 min | 49.9 min (2.29×) |
| **test BLEU (newstest2014)** | 24.48 | 24.67 |

Times exclude evaluation and checkpoint saving. Test BLEU: the project's
`evaluate.py` on `best.pt` / `houssem_best.pt`, greedy, with the project's
English-only output restriction, sacreBLEU (houssem 59.7/31.3/18.3/11.1,
BP 0.994; PyTorch 59.6/31.0/18.2/11.0, BP 0.992).

**Time to the same validation loss** (step at which each run first reaches the
target × its average step time):

| val loss ≤ | PyTorch DDP | houssem_torch | |
|---|---:|---:|---:|
| 3.20 | step 18,000, 28.6 min | step 22,000, 12.8 min | 2.2× |
| 3.15 | step 32,000, 50.8 min | step 42,000, 24.4 min | 2.1× |
| 3.1196 (PyTorch's best) | step 62,000, 98.5 min | step 66,000, 38.3 min | 2.6× |

## Engine benchmark (one T4, same batches)

`scripts/bench_houssem_vs_torch.py`: each contender trains 2,000 steps on the
identical sequence of length-bucket batches with the same schedule, Adam,
clipping and fp16, taking turns in chunks of 100 steps (the T4 reached its
70 W cap, 1,275 MHz, 76 °C).

| | ms/step | target tokens/s | vs PyTorch | GPU memory | val loss after |
|---|---:|---:|---:|---:|---:|
| PyTorch step (the project's, fp16) | 71.46 | 64,223 | 1.00× | 3,730 MB | 5.3374 |
| same step, `torch.compile` | 52.92 | 86,724 | 1.35× | 3,414 MB | 5.3147 |
| **houssem_torch** | **26.87** | **170,763** | **2.66×** | **1,260 MB** | 5.3773 |

- houssem_torch vs `torch.compile`: **1.97×** per step, 2.7× less memory.
- Warm-up (compilation of the 6 bucket shapes and their partial last
  batches): houssem 0.3 s; `torch.compile` 23.9 s with a warm cache, 188.8 s
  cold (first benchmark run).

## Notes

- **This comparison isolates the engine.** Same data, batches, GPU split,
  loss normalisation, optimizer, schedule, evaluation and stopping rule; the
  remaining differences are the engines themselves (kernels, fp16 vs fp32
  gradient exchange) and their random streams (initial weights, dropout).
- **Quality is the same.** Test BLEU 24.67 vs 24.48 is within single-run
  noise. Per step, PyTorch's val loss is slightly lower (by 0.07 early, 0.004–0.03
  from step 20k to 62k, within 0.01 either way after that); houssem_torch trained longer before early stopping and ended
  with the lower best val loss. With one run each, neither difference is
  established. The per-evaluation val BLEU favours houssem_torch by ~1.5
  points from step 20k on, but the two runs score it with different greedy
  decoders, so that number is not used for comparison.
- **Speed-up is consistent across views:** 2.66× per step on one GPU (same
  batches), 2.74× throughput on two GPUs, 2.1–2.6× to the same val loss,
  2.23× to the best checkpoint. The time-to-target numbers are lower than
  the throughput ratio because houssem_torch needed somewhat more steps to
  each target in this pair of runs.
- **Two-GPU scaling:** houssem_torch 1.54× (170,763 → 263,646 tokens/s),
  PyTorch DDP 1.50× (64,223 → 96,202). Lower than the 1.74× of 2026-12-01
  because this model is small (7.3M parameters): the gradient exchange
  through host memory (no P2P between Kaggle's T4s) is a larger share of each
  step.
- **Smaller gap than thin_slice** (2.66× vs 3.02× per step, 1.97× vs 2.27× vs
  `torch.compile`): WMT14 batches are longer (up to 100 tokens), so more of
  each step is in the large matrix multiplications, where houssem_torch and
  PyTorch run at parity.
- **Benchmark fix:** the first benchmark run put `torch.compile` at 0.50×. It
  recompiled inside the timed steps: the PyTorch contenders drop filler rows,
  so each bucket's partial last batch is its own shape, and the warm-up only
  covered full batches. Fixed at `e6eb3d2` (warm-up covers every shape); the
  table above is the rerun. houssem_torch and eager PyTorch were unaffected
  (2.65× in the first run).
- **Records:** both runs' zips hold `metrics.jsonl` (every 100 steps: step
  time, tokens/s, loss, LR, grad norm, loss scale; every evaluation and
  save), `gpu.csv` (nvidia-smi every second, both GPUs), `phases.json`,
  time-stamped logs and environment. GPU utilisation and power per engine
  from `gpu.csv` are not analysed here yet.

## Will this hold for bigger models?

This model is small: 7.3M parameters, about 1/9 of Transformer-base (~65M)
and 1/30 of Transformer-big (~213M). The lead is expected to shrink as models
grow, and the measurements so far agree.

**Measured** (`2026-11-29_kaggle_t4_dmodel_sweep.md`, opus-100 fr→en, 6+6
layers, 16k vocab, vs `torch.compile`, one T4):

| d_model | parameters | houssem_torch vs `torch.compile` |
|---:|---:|---:|
| 256 | 15.3M | 1.47× |
| 384 | 31.1M | 1.26× |
| 512 | 52.5M | 1.17× |

**Why (Amdahl's law).** A training step is (a) the large matrix
multiplications, which houssem_torch and PyTorch both run through cuBLAS at
the same speed, and (b) everything else: attention, layer norms, the loss,
the optimizer update, kernel launches. houssem_torch wins on (b) by fusing it.
(a) grows fastest with model width, so in a small model (b) is a large share
of the step and the lead is big; in a large one the GEMMs dominate. At
d_model ≥ 384 the step was already bound by the GEMMs and by the optimizer's
memory traffic, not by what houssem_torch fuses.

**Expected, not measured:**

- vs `torch.compile`: ~1.1–1.2× at Transformer-base size, approaching 1.0×
  beyond (extrapolated from the sweep).
- vs eager PyTorch (the project's own `train.py` style): a larger lead than vs
  `torch.compile`, since eager PyTorch leaves (b) unfused too; no measurement
  at large sizes yet.
- Memory: about 1/3 of PyTorch's here, 17–24% less at d256/d384 in the
  showcase run. This saving should mostly persist; on a 16 GB T4 it can buy a
  larger batch or a model PyTorch cannot fit.
- Two GPUs: with more computation per step, the gradient exchange is a
  smaller share of the step, so scaling should improve; overlapping the
  exchange with the backward pass is not implemented yet.

**Hard limits today:** head sizes that are not powers of two (48, 96) and
head size 256 on long sequences fall back to unfused attention; the T4's
16 GB caps the model size.

**Where the lead holds:** small and medium models, long sequences (flash
attention), memory-bound setups, fast start (0.3 s vs 24–190 s of
compilation). For large models the gains have to come from new work:
overlapping the GPU-to-GPU exchange with backward, a cheaper optimizer step,
or GEMM-epilogue fusion (CUTLASS FFN measured ~1.0× on the T4).

**Next measurement:** the same WMT14 comparison at Transformer-base size
(d_model 512, 8 heads, 6+6 layers, d_ff 2048) with the existing cells and DDP
baseline; expected roughly 1.2–1.5× vs PyTorch DDP instead of 2.74×.
