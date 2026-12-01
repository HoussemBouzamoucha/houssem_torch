"""houssem_torch vs PyTorch on one and two T4s (data parallel), small model.

Four runs on opus-100 fr->en, each in fresh processes:
  ht1   houssem_torch BucketedTrainStep, one GPU
  ht2   houssem_torch, two GPUs (distributed.launch + data_parallel, fp16
        gradient all-reduce after the backward pass)
  tc1   PyTorch: torch.compile, AMP, SDPA, fused AdamW, one GPU
  tc2   PyTorch on two GPUs: DistributedDataParallel (NCCL, gradient
        buckets all-reduced during the backward pass) + torch.compile

Same data budget for every run: STEPS one-GPU batches of ~TOKENS target
tokens. A two-GPU run takes STEPS / 2 steps, each rank one of those
batches (global batch 2x, Noam warmup halved). Same initial weights,
batches and order. Reported: wall time of the training loop (incl. the
first steps' compiles), steady ms/step and target tokens/s, validation
loss at the end.

    python benchmarks/multi_gpu_kaggle.py                 # all four
    python benchmarks/multi_gpu_kaggle.py --runs ht1,ht2 --steps 2000
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

D_MODEL, HEADS, LAYERS, D_FF = 256, 4, 3, 1024
VOCAB_SIZE, MAX_LEN, LEN_BUCKETS = 8000, 64, (16, 32, 48, 64)
TOKENS = 3000                 # target tokens per GPU per step
N_PAIRS = 300_000             # training pairs used (tokenizer + training)
WARMUP = 1000                 # one-GPU Noam warmup steps
MAX_GRAD_NORM, SEED = 1.0, 0
ADAM = dict(betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
STEADY_FROM = 100             # steady-state timing starts after this step


# ---------------------------------------------------------------------------
# Data (prepared once in the parent, read by every worker)
# ---------------------------------------------------------------------------

def prepare(out: Path, steps: int):
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
    from tokenizers.trainers import BpeTrainer

    import houssem_torch as ht
    from houssem_torch.models import Transformer, TransformerConfig

    t0 = time.perf_counter()
    ds = load_dataset("Helsinki-NLP/opus-100", "en-fr")
    pairs = [(r["translation"]["fr"], r["translation"]["en"]) for r in ds["train"]]
    pairs = [p for p in pairs if p[0].strip() and p[1].strip()][:N_PAIRS]
    val_pairs = [(r["translation"]["fr"], r["translation"]["en"])
                 for r in ds["validation"]]
    base = TransformerConfig.from_json(str(ROOT / "configs/transformer_base.json"))
    pad, bos, eos = base.pad_id, base.bos_id, base.eos_id
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    tok.train_from_iterator((s for p in pairs for s in p),
                            BpeTrainer(vocab_size=VOCAB_SIZE, min_frequency=2,
                                       special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
                                       show_progress=False))

    def encode(ps):
        s = tok.encode_batch([p[0] for p in ps])
        t = tok.encode_batch([p[1] for p in ps])
        return [(a.ids + [eos], b.ids) for a, b in zip(s, t)
                if len(a.ids) + 1 <= MAX_LEN and len(b.ids) + 1 <= MAX_LEN]

    train, val = encode(pairs), encode(val_pairs)

    def bucket_of(pair):
        need = max(len(pair[0]), len(pair[1]) + 1)
        return next(L for L in LEN_BUCKETS if L >= need)

    lens = {L: [] for L in LEN_BUCKETS}
    for p in train:
        lens[bucket_of(p)].append(len(p[1]) + 1)
    rows = {L: max(8, int(round(TOKENS / np.mean(v) / 8)) * 8)
            for L, v in lens.items() if v}

    def plan_of(data, n_steps, seed):
        plan, epoch = [], 0
        while len(plan) < n_steps:
            rng = np.random.default_rng(seed + epoch)
            groups = {L: [] for L in rows}
            for j in rng.permutation(len(data)):
                L = bucket_of(data[j])
                if L in groups:
                    groups[L].append(j)
            chunks = [(L, idx[i:i + rows[L]]) for L, idx in groups.items()
                      for i in range(0, len(idx) - rows[L] + 1, rows[L])]
            if not chunks:
                break
            plan += [chunks[k] for k in rng.permutation(len(chunks))]
            epoch += 1
        return [(L, np.asarray(idx, np.int32)) for L, idx in plan[:n_steps]]

    plan = plan_of(train, steps, SEED)
    val_plan = plan_of(val, 60, 12345)       # at most 60 validation batches
    cfg = TransformerConfig.from_dict({
        **base.to_dict(), "vocab_size": tok.get_vocab_size(), "d_model": D_MODEL,
        "n_heads": HEADS, "d_ff": D_FF, "n_encoder_layers": LAYERS,
        "n_decoder_layers": LAYERS, "max_len": max(MAX_LEN, base.max_len)})
    ht.manual_seed(SEED)
    init = Transformer(cfg).state_dict()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "data.pkl", "wb") as f:
        pickle.dump(dict(train=train, val=val, plan=plan, val_plan=val_plan,
                         rows=rows, cfg=cfg.to_dict(), pad=pad, bos=bos, eos=eos), f)
    np.savez(out / "init.npz", **init)
    tokens = sum(len(train[j][1]) + 1 for _, idx in plan for j in idx)
    print(f"{len(train):,} train pairs, {len(val_plan)} validation batches, vocab "
          f"{tok.get_vocab_size()}, rows per bucket {rows}, {tokens / len(plan):.0f} "
          f"target tokens per batch, data ready in {time.perf_counter() - t0:.0f} s",
          flush=True)


def load(data_dir):
    with open(Path(data_dir) / "data.pkl", "rb") as f:
        d = pickle.load(f)
    init = dict(np.load(Path(data_dir) / "init.npz"))
    return d, init


def to_batch(d, data, chunk):
    L, idx = chunk
    pad, bos, eos = d["pad"], d["bos"], d["eos"]
    B = len(idx)
    src = np.full((B, L), pad, np.int64)
    tgt_in = np.full((B, L), pad, np.int64)
    tgt_out = np.full((B, L), pad, np.int64)
    for i, j in enumerate(idx):
        s, t = data[j]
        src[i, :len(s)] = s
        tgt_in[i, 0], tgt_in[i, 1:len(t) + 1] = bos, t
        tgt_out[i, :len(t)], tgt_out[i, len(t)] = t, eos
    return src, tgt_in, tgt_out


def n_tokens(batch, pad):
    return int((batch[2] != pad).sum())


def summary(times, tokens, losses, setup_s):
    """times[0]: before the first step, times[i + 1]: after step i; the
    GPU is synced after step STEADY_FROM and after the last one. Steady
    state: the steps after STEADY_FROM."""
    s0 = min(STEADY_FROM + 1, len(times) - 2)
    span = times[-1] - times[s0]
    return dict(setup_s=setup_s, train_s=times[-1] - times[0],
                steady_ms=span / (len(times) - 1 - s0) * 1e3,
                tokens_per_s=sum(tokens[s0:]) / span, final_loss=losses[-1])


# ---------------------------------------------------------------------------
# houssem_torch worker (one process per GPU, distributed.launch)
# ---------------------------------------------------------------------------

def ht_worker(ctx, data_dir, steps_1gpu):
    from houssem_torch.backends.cuda import distributed
    from houssem_torch.backends.cuda import driver as drv
    from houssem_torch.backends.cuda.train_step import BucketedTrainStep
    from houssem_torch.models import Transformer, TransformerConfig
    from houssem_torch.optim import noam_lr

    t_setup = time.perf_counter()
    d, init = load(data_dir)
    cfg = TransformerConfig.from_dict(d["cfg"])
    world, rank, pad = ctx.world, ctx.rank, d["pad"]
    model = Transformer(cfg)
    model.load_state_dict(init)
    rows = d["rows"]
    shapes = [(rows[L], L, L) for L in sorted(rows)]
    step = BucketedTrainStep(model, rows[max(rows)], shapes, precision="fp16",
                             max_grad_norm=MAX_GRAD_NORM, seed=SEED, device=rank,
                             **ADAM)
    if world > 1:
        step.data_parallel(ctx)
    plan, train = d["plan"], d["train"]
    n = steps_1gpu // world
    warm = max(1, WARMUP // world)
    drv.synchronize()
    if world > 1:
        ctx.barrier()
    setup_s = time.perf_counter() - t_setup
    times, tokens, losses = [time.perf_counter()], [], []
    for i in range(n):
        batches = [to_batch(d, train, plan[world * i + r]) for r in range(world)]
        total = distributed.target_tokens(batches, pad)
        step.forward_backward(*batches[rank], tokens=total)
        step.update(noam_lr(i + 1, cfg.d_model, warm))
        if i % 100 == 99 or i == n - 1 or i == STEADY_FROM:
            losses.append(step.last_loss())          # syncs this GPU
        times.append(time.perf_counter())
        tokens.append(total)
    drv.synchronize()
    times[-1] = time.perf_counter()
    res = summary(times, tokens, losses, setup_s)
    if rank == 0:
        tot = val = 0.0
        for chunk in d["val_plan"]:
            b = to_batch(d, d["val"], chunk)
            k = n_tokens(b, pad)
            val += step.evaluate(*b) * k
            tot += k
        res["val_loss"] = val / tot
        res["memory_gb"] = drv.memory_in_use() / 2 ** 30
    return res


# ---------------------------------------------------------------------------
# PyTorch worker (one process per GPU, torch.distributed + DDP)
# ---------------------------------------------------------------------------

def torch_name(name):
    """houssem_torch parameter name -> t4_profile.Transformer name."""
    parts = name.split(".")
    if parts[0] in ("encoder_norm", "decoder_norm"):
        return {"encoder_norm": "enc_norm", "decoder_norm": "dec_norm"}[parts[0]] \
            + "." + parts[1]
    if parts[0] == "embedding":
        return name
    stack, i, mod, rest = parts[0], parts[1], parts[2], parts[3:]
    norms = {"norm_attn": "attn", "norm_self": "self_attn",
             "norm_cross": "cross_attn", "norm_ffn": "ffn"}
    if mod in norms:
        return ".".join([stack, i, norms[mod], "norm", *rest])
    block = "attn" if (stack == "encoder" and mod == "self_attn") else mod
    rest = [{"up": "l1", "down": "l2"}.get(r, r) for r in rest]
    return ".".join([stack, i, block, "f", *rest])


def torch_worker(rank, world, data_dir, steps_1gpu, port, queue):
    try:
        queue.put((rank, "ok", _torch_worker(rank, world, data_dir, steps_1gpu,
                                             port)))
    except BaseException:  # noqa: BLE001
        import traceback
        queue.put((rank, "error", traceback.format_exc()))
        raise


def _torch_worker(rank, world, data_dir, steps_1gpu, port):
    import torch
    import torch.distributed as dist
    import t4_profile as tp

    from houssem_torch.optim import noam_lr

    t_setup = time.perf_counter()
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    if world > 1:
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}",
                                rank=rank, world_size=world)
    d, init = load(data_dir)
    pad = d["pad"]
    torch.manual_seed(SEED)
    model = tp.Transformer(d["cfg"], "sdpa").to(dev).train()
    mapped = {}
    for name, value in init.items():
        t = torch.from_numpy(np.ascontiguousarray(value))
        if value.ndim == 2 and name != "embedding.weight":
            t = t.T.contiguous()               # houssem (in, out), torch (out, in)
        mapped[torch_name(name)] = t
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    assert not unexpected and set(missing) <= {"pe"}, (missing, unexpected)

    class LossModule(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, src, tgt_in, tgt_out):
            return self.m.loss(src, tgt_in, tgt_out)

    net = LossModule(model)
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[rank], gradient_as_bucket_view=True)
    loss_fn = torch.compile(net, dynamic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True, **ADAM)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 16, growth_interval=2000)
    plan, train = d["plan"], d["train"]
    n = steps_1gpu // world
    warm = max(1, WARMUP // world)
    torch.cuda.synchronize(dev)
    if world > 1:
        dist.barrier()
    setup_s = time.perf_counter() - t_setup
    times, tokens, losses = [time.perf_counter()], [], []
    for i in range(n):
        batches = [to_batch(d, train, plan[world * i + r]) for r in range(world)]
        total = sum(n_tokens(b, pad) for b in batches)
        own = n_tokens(batches[rank], pad)
        b = tuple(torch.from_numpy(a).to(dev, non_blocking=True) for a in batches[rank])
        for g in opt.param_groups:
            g["lr"] = noam_lr(i + 1, d["cfg"]["d_model"], warm)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_fn(*b)
        # DDP averages the ranks' gradients: weight each rank's mean loss by
        # its share of the tokens, so the step is the mean over all of them.
        scaler.scale(loss * (own * world / total)).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        scaler.step(opt)
        scaler.update()
        if i % 100 == 99 or i == n - 1 or i == STEADY_FROM:
            lv = loss.detach() * (own / total)
            if world > 1:
                dist.all_reduce(lv)
            losses.append(float(lv.item()))
        times.append(time.perf_counter())
        tokens.append(total)
    torch.cuda.synchronize(dev)
    times[-1] = time.perf_counter()
    res = summary(times, tokens, losses, setup_s)
    if rank == 0:
        model.eval()
        tot = val = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for chunk in d["val_plan"]:
                bb = to_batch(d, d["val"], chunk)
                k = n_tokens(bb, pad)
                t = tuple(torch.from_numpy(a).to(dev) for a in bb)
                val += float(model.loss(*t).item()) * k
                tot += k
        res["val_loss"] = val / tot
        res["memory_gb"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    if world > 1:
        dist.destroy_process_group()
    return res


def torch_launch(world, data_dir, steps):
    import multiprocessing as mp
    import random
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = random.randint(20000, 40000)
    procs = [ctx.Process(target=torch_worker,
                         args=(r, world, data_dir, steps, port, queue))
             for r in range(world)]
    for p in procs:
        p.start()
    out = {}
    for _ in range(world):
        rank, status, value = queue.get()
        if status != "ok":
            for p in procs:
                p.terminate()
            raise RuntimeError(f"torch rank {rank} failed:\n{value}")
        out[rank] = value
    for p in procs:
        p.join()
    return out[0]


# ---------------------------------------------------------------------------

def gpu_state():
    import subprocess
    r = subprocess.run("nvidia-smi --query-gpu=index,clocks.sm,temperature.gpu,"
                       "power.draw --format=csv,noheader", shell=True,
                       capture_output=True, text=True)
    return " | ".join(x.strip() for x in r.stdout.strip().splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="ht1,ht2,tc1,tc2")
    ap.add_argument("--steps", type=int, default=5000, help="one-GPU steps")
    ap.add_argument("--grad-dtype", default="fp16", choices=("fp16", "fp32"))
    ap.add_argument("--work", default="/kaggle/working" if os.path.isdir("/kaggle")
                    else str(ROOT / "benchmarks"))
    a = ap.parse_args()
    from houssem_torch.backends.cuda import distributed

    data_dir = Path(a.work) / "mgpu_data"
    prepare(data_dir, a.steps)
    names = {"ht1": "houssem_torch 1 GPU", "ht2": "houssem_torch 2 GPUs",
             "tc1": "torch.compile 1 GPU", "tc2": "torch.compile DDP 2 GPUs"}
    results = {}
    for run in a.runs.split(","):
        world = int(run[-1])
        print(f"== {names[run]}: {gpu_state()}", flush=True)
        t0 = time.perf_counter()
        if run.startswith("ht"):
            r = distributed.launch(ht_worker, str(data_dir), a.steps, nprocs=world,
                                   grad_dtype=a.grad_dtype)[0]
        else:
            r = torch_launch(world, str(data_dir), a.steps)
        r["process_s"] = time.perf_counter() - t0
        results[run] = r
        print(f"   {names[run]}: setup {r['setup_s']:.1f} s, train {r['train_s']:.1f} s, "
              f"{r['steady_ms']:.1f} ms/step, {r['tokens_per_s']:,.0f} tok/s, "
              f"val loss {r['val_loss']:.3f}, {r['memory_gb']:.2f} GB "
              f"(process {r['process_s']:.0f} s)", flush=True)

    base = results.get("ht1") or results.get("tc1")
    lines = ["# houssem_torch vs PyTorch, one and two T4s", "",
             f"opus-100 fr->en, d_model {D_MODEL}, {HEADS} heads, {LAYERS}+{LAYERS} "
             f"layers, d_ff {D_FF}, ~{TOKENS} target tokens per GPU per step, "
             f"{a.steps} one-GPU batches of data for every run (two GPUs: "
             f"{a.steps // 2} steps of twice the batch), fp16, houssem gradient "
             f"all-reduce in {a.grad_dtype}.", "",
             "| run | train s (incl. compile) | steady ms/step | tokens/s | vs "
             f"{'ht1' if 'ht1' in results else 'tc1'} | val loss | memory GB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for run, r in results.items():
        lines.append(f"| {names[run]} | {r['train_s']:.1f} | {r['steady_ms']:.1f} | "
                     f"{r['tokens_per_s']:,.0f} | "
                     f"{r['tokens_per_s'] / base['tokens_per_s']:.2f}x | "
                     f"{r['val_loss']:.3f} | {r['memory_gb']:.2f} |")
    pairs = [("ht2", "ht1", "houssem_torch two-GPU scaling"),
             ("tc2", "tc1", "PyTorch two-GPU scaling"),
             ("ht1", "tc1", "houssem_torch vs torch.compile, one GPU"),
             ("ht2", "tc2", "houssem_torch vs torch.compile, two GPUs")]
    lines.append("")
    for x, y, label in pairs:
        if x in results and y in results:
            lines.append(f"- {label}: {results[x]['tokens_per_s'] / results[y]['tokens_per_s']:.2f}x "
                         f"tokens/s, {results[y]['train_s'] / results[x]['train_s']:.2f}x "
                         f"less training time")
    report = "\n".join(lines) + "\n"
    print(report)
    out = Path(a.work) / f"mgpu_{time.strftime('%Y%m%d_%H%M')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report, encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float),
                                      encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
