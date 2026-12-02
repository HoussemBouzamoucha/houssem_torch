# The engine contract

houssem_torch does the computing; your project owns the model design, the
data and the training loop. The two sides meet at one JSON file, the
**contract**. It says what to compute: the model's sizes, the batch shapes
you will send, the precision and the optimizer settings. The engine reads
it, checks it, and compiles its kernels for exactly those sizes.

## The file

```json
{
  "format": "houssem_torch.contract",
  "version": 1,
  "model": {
    "vocab_size": 16384, "d_model": 512, "n_heads": 8, "d_ff": 2048,
    "n_encoder_layers": 6, "n_decoder_layers": 6, "dropout": 0.1,
    "max_len": 128, "label_smoothing": 0.1,
    "pad_id": 0, "bos_id": 1, "eos_id": 2
  },
  "batches": [[128, 32, 32], [64, 64, 64]],
  "precision": "fp16",
  "optimizer": {"betas": [0.9, 0.98], "eps": 1e-9,
                "weight_decay": 0.01, "max_grad_norm": 1.0},
  "loss_scale": {"init": 65536, "growth_interval": 2000},
  "seed": 0
}
```

| key | meaning |
|---|---|
| `model` | every field of `TransformerConfig` (unknown keys are an error) |
| `batches` | `[rows, src_len, tgt_len]` shapes you will send. A batch runs on the smallest shape that holds it. One shape gives a plain step; several give length buckets that share the parameters |
| `precision` | `"fp16"` (mixed precision, fp32 master weights) or `"fp32"` |
| `optimizer` | AdamW settings. You pass the learning rate on every step |
| `loss_scale` | dynamic loss scaling (fp16 only) |
| `seed` | weight initialization and dropout randomness |

How the engine runs (fused kernels, CUDA graphs and so on) is not part of
the contract. The engine always picks the fastest path it has for the
shapes, and `engine.plan` tells you which path each shape gets.

## Using it

```python
from houssem_torch.backends.cuda import engine

print(engine.plan("run.json"))        # kernels per shape, lost fast paths
step = engine.build("run.json")       # strict=True: refuse slow shapes
for i, (src, tgt_in, tgt_out) in enumerate(batches):   # int arrays
    step(src, tgt_in, tgt_out, lr=schedule(i))
    if i % 1000 == 0:
        print(step.stats())           # loss, grad_norm, loss_scale, steps
        engine.save(step, f"ckpt_step{i}.npz", extra={"step": i},
                    keep_last=3)      # delete all but the newest 3

# later, in a new process:
step, extra = engine.resume("ckpt_step5000.npz")

# when training is done: the model alone, for decoding or sharing
engine.export(step, "final_model.npz")            # fp16, weights + contract
model = engine.cpu_model("final_model.npz")       # CPU Transformer, no GPU
```

* `engine.build(contract, weights=...)` starts from your weights
  (`{name: array}`) instead of a fresh initialization.
* `step.state_dict()` returns the fp32 weights at any time.
  `engine.read_checkpoint(path)` reads a checkpoint without a GPU.
* `engine.resume(path, contract=new)` resumes with other batch shapes,
  another precision or other engine options. The model must stay the same,
  except for training-only settings (`dropout`, `ffn_dropout`,
  `label_smoothing`, `label_smoothing_mode`).

## Checkpoints and final model files

| | `engine.save` (checkpoint) | `engine.export` (final model) |
|---|---|---|
| for | resuming training | decoding, sharing, fine-tuning from |
| holds | weights, AdamW moments, step and loss-scale counters, dropout state, contract, `extra` | weights (fp16 by default, or fp32) and contract, `extra` |
| size | about 12 bytes per parameter | 2 bytes per parameter (fp16) |
| read with | `engine.resume` / `engine.load` | `engine.read_model`, `engine.cpu_model`, or `engine.build(contract, weights=...)` |

`keep_last=k` on `save` keeps only the newest `k` checkpoints of a series.
A series is the files in the same folder named the same except for the
last number (`ckpt_step1000.npz`, `ckpt_step2000.npz`, ...), and newest
means the highest number. It only ever deletes houssem_torch checkpoints of
that series. Both kinds of file are written atomically. Copying them off
the machine (a download link, cloud storage) is up to your project.

## What a checkpoint holds

The fp32 master weights, the AdamW moments, the step count and bias
corrections, the loss scale and its growth counter, the dropout random
state, the contract, and your `extra` (any JSON value). The file is a plain
`.npz` with no pickle, written atomically. On one GPU, a resumed run takes
the same steps as an uninterrupted one. With data parallel, save on rank 0
and load on every rank after `data_parallel`; each rank then draws its own
dropout stream from the saved one.

## Shapes and speed

| what | fast path | otherwise |
|---|---|---|
| attention, head size (`d_model / n_heads`) 8 to 256, power of two, fp16 | fused, whole sequence in shared memory (about 64 tokens at head size 64, 32 at 128) | |
| longer sequences, head size 16 to 128 | fused, streamed (flash) tiles, any length | |
| other head sizes (e.g. 48, 96), fp32, or head size 256 on long sequences | | unfused attention (cuBLAS + softmax, stores L x L) |
| vocabulary up to about 32k | one-pass register-resident cross-entropy | generic cross-entropy kernel |
| `vocab_size`, `d_ff` divisible by 8 (fp16) | tensor-core-aligned multiplies | slower multiplies |

Not supported (the build fails): `norm_position: "post"`, `d_model` not
divisible by 32, and `d_ff` above 8192.
