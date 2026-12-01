# houssem_torch vs PyTorch on one and two T4s (Kaggle, 2026-12-01)

[`benchmarks/multi_gpu_kaggle.py`](../multi_gpu_kaggle.py) at commit
`4006c83` (branch `gpu/multi-gpu`), Kaggle "GPU T4 x2". opus-100 fr→en,
272,009 pairs ≤ 64 tokens, 8k BPE vocabulary, d_model 256, 4 heads, 3+3
layers, d_ff 1024, length buckets 16/32/48/64 at ~3,000 target tokens per GPU
per step, fp16, AdamW, clip 1.0, Noam warmup 1000 (500 on two GPUs).

Same data budget for every run: 5,000 one-GPU batches; the two-GPU runs take
2,500 steps, each rank one of those batches (global batch 2×). Same initial
weights and batch order. Each run in fresh processes.

- houssem_torch two GPUs: `distributed.launch` (one process per GPU, NCCL),
  `TrainStep.data_parallel`, gradients all-reduced in fp16 after the
  backward pass (not overlapped yet).
- PyTorch two GPUs: `DistributedDataParallel` (NCCL, fp32 gradient buckets
  all-reduced during the backward pass) + `torch.compile`, AMP, SDPA, fused
  AdamW; loss weighted by each rank's share of the tokens, as houssem does.

## Results

| run | train s (incl. compile) | steady ms/step | tokens/s | vs ht1 | val loss | memory GB |
|---|---:|---:|---:|---:|---:|---:|
| houssem_torch 1 GPU | 88.8 | 17.7 | 170,459 | 1.00× | 3.712 | 0.61 |
| houssem_torch 2 GPUs | **51.0** | 20.3 | **297,330** | **1.74×** | 3.739 | 0.62 |
| torch.compile 1 GPU | 214.3 | 25.3 | 119,323 | 0.70× | 3.724 | 0.77 |
| torch.compile DDP 2 GPUs | 235.6 | 30.4 | 199,265 | 1.17× | 3.750 | 0.80 |

- houssem_torch two-GPU scaling: **1.74×** tokens/s, 1.74× less training time
- PyTorch two-GPU scaling: 1.67× tokens/s, but 0.91× training time: DDP +
  torch.compile spend ~160 s compiling (steady training is ~76 s)
- houssem_torch vs torch.compile, one GPU: **1.43×** tokens/s, 2.41× less
  training time
- houssem_torch vs torch.compile, two GPUs: **1.49×** tokens/s, **4.61×**
  less training time

## Notes

- The two T4s have no peer-to-peer path: NCCL goes through host memory at
  ~11 GB/s (probe: 105 MB fp16 all-reduce in 14.3 ms). This model's ~18 MB of
  fp16 gradients cost the 2.6 ms between the one- and two-GPU step times.
  Overlapping the exchange with the backward pass could take the scaling
  from 1.74× toward ~1.9–2×.
- PyTorch sends fp32 gradients (DDP default); its fp16 compression hook was
  not enabled. With it, its scaling would likely be closer to ours; the
  per-step lead would remain.
- Validation losses agree within 3.71–3.75. The two-GPU runs are slightly
  higher in both engines: the same data in half the updates. The fair
  long-run measure is time to a target loss / BLEU.
- Correctness (tests/test_cuda_multi_gpu.py): ranks hold bit-identical
  gradients and weights after every step (the gradient norm was made
  deterministic for this); a data-parallel step's summed gradients equal
  one-GPU gradient accumulation over the same batches (fp32: to 1e-5 of
  each tensor's largest gradient, fp16 exchange: 2e-3).
