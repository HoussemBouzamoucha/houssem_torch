# ruff: noqa: E402  (notebook cells: each cell imports what it uses)
# %% [markdown]
# # d_model sweep on Kaggle: houssem_torch vs torch.compile
#
# Which model width shows houssem_torch's lead best? Each size in D_MODELS
# keeps the head size at 64 (n_heads = d_model / 64, inside the fused
# attention kernels) and d_ff = 4 x d_model. Everything else is fixed: 6+6
# layers, 16k shared vocabulary, opus-100 fr->en filtered to <= 64 tokens,
# token-budget length buckets, fp16, same initial weights, same batches in
# the same order, same card for both engines. The engine order alternates
# between sizes so GPU heat does not always favour the same one.
#
# This only times steps (no training to convergence): per size and engine,
# warm-up until every bucket shape has run (torch.compile builds one graph
# per shape), then ROUNDS x STEPS timed steps.
#
# Reports: steady ms/step, target tokens/s, speedup, setup + warm-up time
# (includes torch.compile), peak memory, last loss (sanity: both engines see
# the same data from the same weights). Outputs:
# /kaggle/working/dmodel_sweep_<date>/ and a .zip of it.
#
# Kaggle settings: Accelerator "GPU T4 x2", Internet "On".
# Run: %run houssem_torch/benchmarks/dmodel_sweep_kaggle.py

# %% Cell 1: settings
REPO_URL = "https://github.com/HoussemBouzamoucha/houssem_torch.git"
BRANCH = "gpu/cutlass"
WORK = "/kaggle/working"
REPO_DIR = f"{WORK}/houssem_torch"

SRC_LANG, TGT_LANG = "fr", "en"
D_MODELS = (256, 384, 512)
HEAD_DIM = 64
LAYERS = 6                        # encoder and decoder each
VOCAB_SIZE = 16384
MAX_LEN = 64
LEN_BUCKETS = (16, 32, 48, 64)
TOKENS_PER_STEP = 3000            # target tokens per batch (token budget)
TRAIN_PAIRS = 300_000             # enough data for the timed steps
STEPS, ROUNDS = 100, 3            # timed steps per round
WARMUP_STEPS, LR_FACTOR = 2000, 1.0
MAX_GRAD_NORM = 1.0
SEED = 0

# %% Cell 2: get the code, dependencies, GPU
import os
import subprocess
import sys


def sh(cmd, cwd=None):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


if not os.path.isdir(f"{REPO_DIR}/.git"):
    sh(f"git clone --branch {BRANCH} {REPO_URL} {REPO_DIR}")
else:
    sh(f"git -C {REPO_DIR} fetch origin {BRANCH}")
    sh(f"git -C {REPO_DIR} checkout {BRANCH}")
    sh(f"git -C {REPO_DIR} pull --ff-only origin {BRANCH}")
sh(f"git -C {REPO_DIR} log -1 --oneline")
for p in (REPO_DIR, f"{REPO_DIR}/benchmarks"):
    if p not in sys.path:
        sys.path.insert(0, p)
for name in list(sys.modules):   # use the code just pulled
    if (name == "houssem_torch" or name.startswith("houssem_torch.")
            or name == "t4_profile"):
        del sys.modules[name]

try:
    import cupy  # noqa: F401
except ImportError:
    sh(f"{sys.executable} -m pip install -q cupy-cuda12x nvidia-cublas-cu12 "
       "nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12")
for mod in ("tokenizers", "datasets"):
    try:
        __import__(mod)
    except ImportError:
        sh(f"{sys.executable} -m pip install -q {mod}")

import gc
import json
import statistics
import time

import cupy as cp
import numpy as np
import torch

from houssem_torch.backends.cuda import driver as drv

assert drv.is_available(), "CuPy cannot see a GPU: enable 'GPU T4 x2'"
GPU = int(os.environ.get("HT_GPU", 1 if torch.cuda.device_count() > 1 else 0))
torch_dev = torch.device(f"cuda:{GPU}")
print(drv.device_info(GPU))
print("PyTorch", torch.__version__, f"on cuda:{GPU} (both engines)")


def sm_clock():
    r = subprocess.run(f"nvidia-smi -i {GPU} --query-gpu=clocks.sm "
                       "--format=csv,noheader", shell=True,
                       capture_output=True, text=True)
    return r.stdout.strip() or "?"


# %% Cell 3: data, tokenizer, buckets, the fixed batch sequence
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
from tokenizers.trainers import BpeTrainer

from houssem_torch.models import TransformerConfig

t0 = time.perf_counter()
ds = load_dataset("Helsinki-NLP/opus-100", "en-fr", split="train")
pairs = [(r["translation"][SRC_LANG], r["translation"][TGT_LANG])
         for r in ds.select(range(min(len(ds), TRAIN_PAIRS)))]
pairs = [p for p in pairs if p[0].strip() and p[1].strip()]

base_cfg = TransformerConfig.from_json(f"{REPO_DIR}/configs/transformer_base.json")
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.normalizer = normalizers.NFKC()
tok.pre_tokenizer = pre_tokenizers.Metaspace()
tok.decoder = decoders.Metaspace()
tok.train_from_iterator((s for pair in pairs for s in pair),
                        BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIALS,
                                   min_frequency=2, show_progress=False))
VOCAB = tok.get_vocab_size()
PAD, BOS, EOS = base_cfg.pad_id, base_cfg.bos_id, base_cfg.eos_id

src_enc = tok.encode_batch([p[0] for p in pairs])
tgt_enc = tok.encode_batch([p[1] for p in pairs])
train_ids = [(s.ids + [EOS], t.ids) for s, t in zip(src_enc, tgt_enc)
             if len(s.ids) + 1 <= MAX_LEN and len(t.ids) + 1 <= MAX_LEN]


def bucket_of(pair):
    need = max(len(pair[0]), len(pair[1]) + 1)
    return next(L for L in LEN_BUCKETS if L >= need)


lens = {L: [] for L in LEN_BUCKETS}
for pair in train_ids:
    lens[bucket_of(pair)].append(len(pair[1]) + 1)
PAIRS_PER_BATCH = {L: max(8, int(round(TOKENS_PER_STEP / np.mean(v) / 8)) * 8)
                   for L, v in lens.items() if v}
BUCKETS = tuple(L for L in LEN_BUCKETS if L in PAIRS_PER_BATCH)


def to_batch(chunk, S, T):
    B = len(chunk)
    src = np.full((B, S), PAD, np.int64)
    tgt_in = np.full((B, T), PAD, np.int64)
    tgt_out = np.full((B, T), PAD, np.int64)
    for i, (s, t) in enumerate(chunk):
        src[i, :len(s)] = s
        tgt_in[i, 0], tgt_in[i, 1:len(t) + 1] = BOS, t
        tgt_out[i, :len(t)], tgt_out[i, len(t)] = t, EOS
    return src, tgt_in, tgt_out


def make_batches():
    """Warm-up batches (every bucket at least twice), then the timed ones.
    The same list is used for every size and engine."""
    rng = np.random.default_rng(SEED)
    groups = {L: [] for L in BUCKETS}
    for j in rng.permutation(len(train_ids)):
        groups[bucket_of(train_ids[j])].append(j)
    chunks = [(L, idx[i:i + PAIRS_PER_BATCH[L]]) for L, idx in groups.items()
              for i in range(0, len(idx) - PAIRS_PER_BATCH[L] + 1,
                             PAIRS_PER_BATCH[L])]
    chunks = [chunks[k] for k in rng.permutation(len(chunks))]
    warm_k = []                            # two of each shape first
    for L in BUCKETS:
        warm_k += [k for k, c in enumerate(chunks) if c[0] == L][:2]
    taken = set(warm_k)
    warm = [chunks[k] for k in warm_k]
    rest = [c for k, c in enumerate(chunks) if k not in taken][:STEPS * ROUNDS]
    build = lambda cs: [to_batch([train_ids[j] for j in idx], L, L)  # noqa: E731
                        for L, idx in cs]
    return build(warm), build(rest)


warm_batches, timed_batches = make_batches()
assert len(timed_batches) == STEPS * ROUNDS, "not enough data for the timed steps"
tokens_timed = sum(int((b[2] != PAD).sum()) for b in timed_batches)
print(f"{len(train_ids):,} pairs <= {MAX_LEN} tokens, vocab {VOCAB}, "
      f"pairs per batch {PAIRS_PER_BATCH}, {tokens_timed / len(timed_batches):.0f} "
      f"target tokens per timed step, data ready in {time.perf_counter() - t0:.0f} s")

# %% Cell 4: engines
import houssem_torch as ht
from houssem_torch.backends.cuda.train_step import BucketedTrainStep
from houssem_torch.models import Transformer
from houssem_torch.optim import noam_lr
import t4_profile as tp

ADAM = dict(betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
HT, TC = "houssem_torch", "torch.compile"


def config_for(d):
    return TransformerConfig.from_dict({
        **base_cfg.to_dict(), "vocab_size": VOCAB, "d_model": d,
        "n_heads": d // HEAD_DIM, "d_ff": 4 * d, "n_encoder_layers": LAYERS,
        "n_decoder_layers": LAYERS, "max_len": max(MAX_LEN, base_cfg.max_len)})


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


def free_gpu():
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    torch.cuda.empty_cache()


class HoussemEngine:
    def __init__(self, cfg, init_state):
        model = Transformer(cfg)
        model.load_state_dict(init_state)
        shapes = [(PAIRS_PER_BATCH[L], L, L) for L in BUCKETS]
        self.step = BucketedTrainStep(model, PAIRS_PER_BATCH[BUCKETS[-1]], shapes,
                                      precision="fp16", max_grad_norm=MAX_GRAD_NORM,
                                      seed=SEED, device=GPU, **ADAM)
        drv.synchronize()

    def train(self, batch, lr):
        self.step(*batch, lr=lr)

    def loss(self):
        return self.step.last_loss()

    def sync(self):
        drv.synchronize()

    def memory_gb(self):
        return drv.memory_in_use() / 2 ** 30


class TorchEngine:
    def __init__(self, cfg, init_state):
        torch.manual_seed(SEED)
        torch._dynamo.reset()
        model = tp.Transformer(cfg.to_dict(), "sdpa").to(torch_dev).train()
        mapped = {}
        for name, value in init_state.items():
            t = torch.from_numpy(np.ascontiguousarray(value))
            if value.ndim == 2 and name != "embedding.weight":
                t = t.T.contiguous()      # houssem (in, out), torch (out, in)
            mapped[torch_name(name)] = t
        missing, unexpected = model.load_state_dict(mapped, strict=False)
        assert not unexpected and set(missing) <= {"pe"}, (missing, unexpected)
        self.model = model
        self.opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True, **ADAM)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 16,
                                           growth_interval=2000)
        self.loss_fn = torch.compile(model.loss, dynamic=False)  # graph per bucket
        self._loss = None
        torch.cuda.reset_peak_memory_stats(torch_dev)

    def train(self, batch, lr):
        b = tuple(torch.from_numpy(a).to(torch_dev, non_blocking=True)
                  for a in batch)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = self.loss_fn(*b)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), MAX_GRAD_NORM)
        self.scaler.step(self.opt)
        self.scaler.update()
        self._loss = loss

    def loss(self):
        return float(self._loss.detach().item())

    def sync(self):
        torch.cuda.synchronize(torch_dev)

    def memory_gb(self):
        return torch.cuda.max_memory_allocated(torch_dev) / 2 ** 30


# %% Cell 5: time every (size, engine)
def run(engine_cls, name, cfg, init_state):
    t0 = time.perf_counter()
    eng = engine_cls(cfg, init_state)
    lr = lambda i: noam_lr(i, cfg.d_model, WARMUP_STEPS, LR_FACTOR)  # noqa: E731
    for i, b in enumerate(warm_batches, start=1):
        eng.train(b, lr(i))
    eng.sync()
    setup = time.perf_counter() - t0       # build + warm-up (+ torch.compile)
    step_i, round_ms = len(warm_batches), []
    for r in range(ROUNDS):
        part = timed_batches[r * STEPS:(r + 1) * STEPS]
        eng.sync()
        t = time.perf_counter()
        for b in part:
            step_i += 1
            eng.train(b, lr(step_i))
        eng.sync()
        round_ms.append((time.perf_counter() - t) * 1e3 / STEPS)
    ms = statistics.median(round_ms)
    res = dict(engine=name, d_model=cfg.d_model, n_heads=cfg.n_heads,
               params=sum(int(np.prod(v.shape)) for v in init_state.values()),
               ms=ms, rounds_ms=round_ms, setup_s=setup,
               tokens_per_s=tokens_timed / (ms * ROUNDS * STEPS / 1e3),
               mem_gb=eng.memory_gb(), loss=eng.loss(), clock=sm_clock())
    del eng
    free_gpu()
    print(f"== d{cfg.d_model} {name}: {ms:.1f} ms/step (rounds "
          f"{', '.join(f'{x:.1f}' for x in round_ms)}), setup {setup:.1f} s, "
          f"{res['mem_gb']:.2f} GB, loss {res['loss']:.4f}, SM {res['clock']}",
          flush=True)
    return res


engines = [(HoussemEngine, HT), (TorchEngine, TC)]
results = []
for n, d in enumerate(D_MODELS):
    cfg = config_for(d)
    ht.manual_seed(SEED)
    init_state = Transformer(cfg).state_dict()
    for cls, name in (engines if n % 2 == 0 else engines[::-1]):
        results.append(run(cls, name, cfg, init_state))

# %% Cell 6: report, chart, download
import matplotlib.pyplot as plt

stamp = time.strftime("%Y%m%d_%H%M")
out = f"{WORK}/dmodel_sweep_{stamp}"
os.makedirs(out, exist_ok=True)
gpu_name = drv.device_info(GPU).name
by = {(r["engine"], r["d_model"]): r for r in results}
lines = [f"# d_model sweep: houssem_torch vs torch.compile ({gpu_name})", "",
         f"Head size {HEAD_DIM}, d_ff = 4 x d_model, {LAYERS}+{LAYERS} layers, "
         f"vocab {VOCAB}, opus-100 {SRC_LANG}->{TGT_LANG} <= {MAX_LEN} tokens, "
         f"buckets {list(BUCKETS)} with pairs per batch {PAIRS_PER_BATCH} "
         f"(~{tokens_timed / len(timed_batches):.0f} target tokens per step), "
         f"fp16, max_grad_norm {MAX_GRAD_NORM}. Same weights and batches for "
         f"both engines, both on cuda:{GPU}. ms/step = median of {ROUNDS} "
         f"rounds x {STEPS} steps after a warm-up over every bucket shape.", "",
         "| d_model | heads | params | houssem ms | torch ms | speedup | "
         "houssem tok/s | torch tok/s | setup s ht / torch | memory GB ht / torch "
         "| last loss ht / torch |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for d in D_MODELS:
    a, b = by[HT, d], by[TC, d]
    lines.append(
        f"| {d} | {a['n_heads']} | {a['params'] / 1e6:.1f}M | {a['ms']:.1f} | "
        f"{b['ms']:.1f} | {b['ms'] / a['ms']:.2f}x | {a['tokens_per_s']:,.0f} | "
        f"{b['tokens_per_s']:,.0f} | {a['setup_s']:.1f} / {b['setup_s']:.1f} | "
        f"{a['mem_gb']:.2f} / {b['mem_gb']:.2f} | {a['loss']:.3f} / {b['loss']:.3f} |")
report = "\n".join(lines) + "\n"
print(report)
with open(f"{out}/dmodel_sweep.md", "w", encoding="utf-8") as f:
    f.write(report)
with open(f"{out}/dmodel_sweep.json", "w", encoding="utf-8") as f:
    json.dump(dict(gpu=gpu_name, torch=torch.__version__, vocab=VOCAB,
                   buckets=list(BUCKETS), pairs_per_batch=PAIRS_PER_BATCH,
                   steps=STEPS, rounds=ROUNDS, results=results),
              f, indent=1, default=float)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(len(D_MODELS))
for name, off in ((HT, -0.2), (TC, 0.2)):
    axes[0].bar(x + off, [by[name, d]["ms"] for d in D_MODELS], width=0.4,
                label=name)
axes[0].set_xticks(x, [str(d) for d in D_MODELS])
axes[0].set(xlabel="d_model (head size 64)", ylabel="ms per step",
            title="Step time (lower is better)")
axes[1].plot(D_MODELS, [by[TC, d]["ms"] / by[HT, d]["ms"] for d in D_MODELS],
             marker="o")
axes[1].axhline(1.0, color="#999999", lw=1)
axes[1].set(xlabel="d_model", ylabel="speedup (torch ms / houssem ms)",
            title="houssem_torch speedup over torch.compile")
for ax in axes:
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{out}/dmodel_sweep.png", dpi=120)
plt.show()

import shutil

archive = shutil.make_archive(out, "zip", out)
print("zip:", archive)
try:
    from IPython.display import FileLink, display
    display(FileLink(os.path.relpath(archive, WORK)))
except Exception:  # noqa: BLE001  (not in a notebook)
    pass
