# houssem_torch vs PyTorch on a real project: fr→en `thin_slice` (Kaggle, 2026-12-02)

The first end-to-end test of houssem_torch driven by an outside project. The
project (a PyTorch French→English Transformer, its own repository) keeps its
config, tokenizer, data, LR schedule and evaluation; houssem_torch receives
a JSON contract generated from the project's config and computes the
training steps. Trained weights are converted back to the project's PyTorch
checkpoint format and scored by the project's own `evaluate.py`.

- houssem_torch: `main` at `9165497` (contract, checkpoints, export).
- Project: branch `houssem-engine`, commits `c4f8c38` (early stopping, the
  one-GPU vs PyTorch comparison) and `0808455` (the one- vs two-GPU runs).
  Scripts: `src/training/train_houssem.py` (engine training),
  `src/training/train.py` (the project's unchanged PyTorch training),
  `scripts/bench_houssem_vs_torch.py` (engine benchmark).
- Kaggle "GPU T4 x2".

## Setup

Multi30k fr→en (29,000 train / 1,014 val / 1,000 test pairs, ≤ 100 tokens),
the project's joint BPE (7,256 tokens). Pre-LN Transformer, d_model 256,
2 heads (head size 128), 2+2 layers, d_ff 512, dropout 0.1, no attention
biases, three-way tied embedding, label smoothing 0.1 (ε/(V−2) on
non-target classes, padding 0). Adam (0.9, 0.98, 1e-9), inverse-sqrt
schedule with 400 warmup steps, gradient clipping 1.0, fp16 mixed precision.

| | PyTorch `train.py` | houssem_torch |
|---|---|---|
| batches | 128 random sentences | 128 sentences per length bucket (16/24/32/48/64 tokens); last batch of each bucket per epoch padded with empty rows |
| step | autocast + GradScaler + clip + Adam | compiled engine step (fused fp16 kernels; flash attention on the 64-token bucket) |
| stopping | fixed 10,000 steps, `best.pt` by val loss | early stopping: 4 evaluations (every 500 steps) without val loss improvement, best model kept |
| two GPUs | — | `--gpus 2`: one process per GPU, fp16 gradient all-reduce, global batch 2×128 |

The engine's architecture mapping was checked on CPU before training: the
houssem_torch Transformer and the project's PyTorch model, given the same
weights through the converter, compute the same logits (1e-4) and the same
label-smoothed loss (1e-5).

## End to end

| | PyTorch `train.py` (1 T4) | houssem_torch (1 T4) | houssem_torch (2 T4s) |
|---|---:|---:|---:|
| training throughput (target tokens/s) | 58,953 | 236,871 (**4.0×**) | 398,465 (**6.8×**) |
| steps run | 10,000 | 7,000 (stopped early) | 4,500 (stopped early) |
| best checkpoint | step 3,632 | step 5,000 | step 2,500 |
| best val loss | 2.5965 | 2.5887 | 2.5614 |
| **time to best checkpoint** | 2.03 min | 0.67 min (**3.0×**) | 0.40 min (**5.1×**) |
| total training time | 5.60 min | 0.94 min | 0.72 min |
| **test BLEU** | 49.64 | 50.17 | 51.53 |

Times exclude evaluation (validation loss and greedy BLEU on 500 val
sentences every 500 steps / every epoch). Test BLEU: the project's
`evaluate.py` on `best.pt` / `houssem_best.pt`, greedy decoding with the
project's English-only output restriction, sacreBLEU, test split.

## Engine benchmark (same batches)

`scripts/bench_houssem_vs_torch.py`, one T4: each contender trains 2,000
steps on the identical sequence of length-bucket batches with the same LR
schedule, Adam settings, clipping and fp16. They take turns in chunks of
100 steps, so the T4's power-cap throttling (585 → 1,155 MHz, 46 → 76 °C over
the run) affects all of them alike. Two runs:

| | ms/step (run 1 / run 2) | target tokens/s | vs PyTorch | GPU memory |
|---|---:|---:|---:|---:|
| PyTorch step (the project's, fp16) | 21.99 / 22.27 | 87,189 | 1.00× | 1,595 MB |
| same step, `torch.compile` | 16.56 / 17.02 | 115,728 | 1.33× | 1,523 MB |
| **houssem_torch** | **7.28 / 7.69** | **263,227** | **3.02×** | **549 MB** |

- houssem_torch vs `torch.compile`: **2.27×** per step, 2.8× less memory.
- Memory: PyTorch's peak allocation while that contender trains (it also
  counts the other PyTorch model's weights and Adam state, tens of MB);
  houssem_torch: device memory held by the engine.

## Notes

- **Batching differs end to end.** Random 128-sentence batches pad every
  sentence to the batch's longest; length buckets pad much less. That is
  why the end-to-end throughput gain (4.0×) exceeds the engine-only gain on
  identical batches (3.0×). Time to best checkpoint is the fair end-to-end
  comparison: houssem_torch needed more steps to its best (5,000 vs 3,632,
  likely the batch composition) and still got there 3.0× sooner. Total
  training time is not comparable because only houssem_torch stops early.
- **Quality is the same.** Single runs; run-to-run noise on Multi30k is
  about 0.5–1 BLEU. Three one-GPU houssem_torch runs scored 49.88, 50.60
  and 50.17 test BLEU (PyTorch: 49.64). The two-GPU run's 51.53 likely
  benefits partly from the larger global batch.
- **The PyTorch run overfits after step 3,632:** its val loss rises from
  2.597 to 2.701 by step 10,000. Early stopping would shorten it too.
- **Two GPUs scale 1.68×** in tokens/s here (1.74× in the 2026-12-01 engine
  benchmark). This model is small (4.5M parameters), so the gradient
  exchange through host memory is a relatively large share of each ~9 ms
  step.
- **Compile and warm-up times are not comparable in the benchmark table**:
  houssem_torch compiles its kernels while the engine is built (before the
  timed warm-up, about 0.1 s), `torch.compile` compiles during its warm-up
  (8.8 s in one run, 107.7 s in another with autotuning).
- **Known issue in this benchmark run:** the PyTorch contenders' validation
  loss came out `nan`, and they skipped about 2% of training steps (as
  overflow). Both come from the all-padding filler rows: the project's
  attention masks a row with no real key to −inf everywhere, giving NaN. The
  engine handles such rows (tested: same loss and gradients with and
  without them). Fixed in the benchmark at `6a7e307` (PyTorch contenders
  drop filler rows); the timings above are unaffected, a clean val-loss
  check is still to be run. The project's own `train.py` never sees such
  rows.
