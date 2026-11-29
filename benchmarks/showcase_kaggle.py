# ruff: noqa: E402  (notebook cells: each cell imports what it uses)
# %% [markdown]
# # Showcase on Kaggle: time to BLEU, houssem_torch vs torch.compile
#
# Trains the same Transformer with both engines on opus-100 fr->en and
# compares wall time to reach the same translation quality. Sizes from the
# 2026-11-29 d_model sweep: d_model 256 (largest lead, 1.47x per step) and
# 384 (1.26x). Head size 64, d_ff = 4 x d_model, 6+6 layers, 16k shared
# vocabulary, sentences <= 64 tokens, token-budget length buckets, fp16.
#
# Fair by construction: same initial weights, same batches in the same order,
# same learning-rate schedule, same card for both engines (engine order
# alternates between sizes). PyTorch at its best: torch.compile, AMP, SDPA,
# fused AdamW. Wall time counts setup, so torch.compile's compile time is
# included (it is part of the real cost); BLEU evaluation time is excluded.
# BLEU for BOTH engines comes from the same GPU decoder (houssem_torch's
# Translator, greedy; the PyTorch weights are copied into it), so it measures
# what training produced, not whose decoder is faster.
#
# Outputs: /kaggle/working/showcase_<date>/ (report, JSON, chart) and a zip.
# Kaggle: Accelerator "GPU T4 x2", Internet "On". About 50-60 minutes: use
# "Save Version -> Save & Run All (Commit)" so a closed tab does not stop it.

# %% Cell 1: settings
REPO_URL = "https://github.com/HoussemBouzamoucha/houssem_torch.git"
BRANCH = "gpu/cutlass"
WORK = "/kaggle/working"
REPO_DIR = f"{WORK}/houssem_torch"

SRC_LANG, TGT_LANG = "fr", "en"
D_MODELS = (256, 384)
HEAD_DIM = 64
LAYERS = 6
VOCAB_SIZE = 16384
MAX_LEN = 64
LEN_BUCKETS = (16, 32, 48, 64)
TOKENS_PER_STEP = 3000
TRAIN_STEPS = 10_000
WARMUP_STEPS, LR_FACTOR = 2000, 1.0     # Noam schedule
EVAL_EVERY = 1000                       # greedy BLEU on the test set
BLEU_TARGETS = (10, 15, 20, 25)         # time-to-BLEU thresholds
DECODE_ROWS, MAX_DECODE, BEAM, ALPHA = 128, 96, 4, 0.6
MAX_GRAD_NORM = 1.0
SEED = 0

import os as _os

if _os.environ.get("HT_QUICK") == "1":  # smoke test of the whole script
    TRAIN_STEPS, WARMUP_STEPS, EVAL_EVERY = 300, 100, 150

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
for mod in ("tokenizers", "datasets", "sacrebleu"):
    try:
        __import__(mod)
    except ImportError:
        sh(f"{sys.executable} -m pip install -q {mod}")

import gc
import json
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


# %% Cell 3: data, tokenizer, buckets
from datasets import load_dataset
import sacrebleu
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
from tokenizers.trainers import BpeTrainer

from houssem_torch.models import TransformerConfig

t0 = time.perf_counter()
ds = load_dataset("Helsinki-NLP/opus-100", "en-fr")


def pairs_of(split):
    return [(r["translation"][SRC_LANG], r["translation"][TGT_LANG])
            for r in ds[split]]


train_pairs = [p for p in pairs_of("train") if p[0].strip() and p[1].strip()]
test_pairs = pairs_of("test")
if _os.environ.get("HT_QUICK") == "1":
    train_pairs, test_pairs = train_pairs[:100_000], test_pairs[:256]

base_cfg = TransformerConfig.from_json(f"{REPO_DIR}/configs/transformer_base.json")
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.normalizer = normalizers.NFKC()
tok.pre_tokenizer = pre_tokenizers.Metaspace()
tok.decoder = decoders.Metaspace()
tok.train_from_iterator((s for pair in train_pairs for s in pair),
                        BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIALS,
                                   min_frequency=2, show_progress=False))
VOCAB = tok.get_vocab_size()
PAD, BOS, EOS = base_cfg.pad_id, base_cfg.bos_id, base_cfg.eos_id
assert [tok.token_to_id(s) for s in SPECIALS[:3]] == [PAD, BOS, EOS]

src_enc = tok.encode_batch([p[0] for p in train_pairs])
tgt_enc = tok.encode_batch([p[1] for p in train_pairs])
train_ids = [(s.ids + [EOS], t.ids) for s, t in zip(src_enc, tgt_enc)
             if len(s.ids) + 1 <= MAX_LEN and len(t.ids) + 1 <= MAX_LEN]
del src_enc, tgt_enc
test_src = [e.ids[:MAX_LEN - 1] + [EOS]
            for e in tok.encode_batch([p[0] for p in test_pairs])]
test_refs = [p[1] for p in test_pairs]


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


def batch_plan(n_steps):
    """(bucket, pair indices) for every step: the same for every run."""
    plan, epoch = [], 0
    while len(plan) < n_steps:
        rng = np.random.default_rng(SEED + epoch)
        groups = {L: [] for L in BUCKETS}
        for j in rng.permutation(len(train_ids)):
            groups[bucket_of(train_ids[j])].append(j)
        chunks = [(L, idx[i:i + PAIRS_PER_BATCH[L]]) for L, idx in groups.items()
                  for i in range(0, len(idx) - PAIRS_PER_BATCH[L] + 1,
                                 PAIRS_PER_BATCH[L])]
        plan += [chunks[k] for k in rng.permutation(len(chunks))]
        epoch += 1
    return plan[:n_steps]


PLAN = batch_plan(TRAIN_STEPS)
train_tokens = sum(len(t) + 1 for _, t in train_ids)
plan_tokens = sum(len(train_ids[j][1]) + 1 for _, idx in PLAN for j in idx)
print(f"{len(train_ids):,} train pairs <= {MAX_LEN} tokens, vocab {VOCAB}, "
      f"pairs per batch {PAIRS_PER_BATCH}, {plan_tokens / TRAIN_STEPS:.0f} target "
      f"tokens per step, {plan_tokens / train_tokens:.2f} epochs, "
      f"{len(test_src)} test sentences; data ready in {time.perf_counter() - t0:.0f} s")

# %% Cell 4: engines and the shared BLEU decoder
import houssem_torch as ht
from houssem_torch.backends.cuda.decoder import Translator
from houssem_torch.backends.cuda.train_step import BucketedTrainStep, TrainStep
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


def load_flat(step, state):
    """Write {houssem name: array} into a TrainStep's weights."""
    host = np.zeros(step.n_params, np.float32)
    for name, value in state.items():
        o = step.offsets[name]
        host[o:o + value.size] = np.asarray(value, np.float32).reshape(-1)
    step.master.copy_from(host)
    if step.half:
        step.work.copy_from(host)


def detok(ids):
    ids = [int(t) for t in ids]
    if EOS in ids:
        ids = ids[:ids.index(EOS)]
    return tok.decode([t for t in ids if t != PAD])


def translate_test(tr, beam=1):
    per_call = DECODE_ROWS // beam
    order = np.argsort([len(s) for s in test_src], kind="stable")
    out = [None] * len(test_src)
    for i in range(0, len(order), per_call):
        idx = order[i:i + per_call]
        width = max(len(test_src[j]) for j in idx)
        src = np.full((len(idx), width), PAD, np.int64)
        for r, j in enumerate(idx):
            src[r, :len(test_src[j])] = test_src[j]
        ids = (tr.translate_greedy(src, max_new_tokens=MAX_DECODE) if beam == 1
               else tr.translate_beam(src, beam=beam, alpha=ALPHA,
                                      max_new_tokens=MAX_DECODE))
        for r, j in enumerate(idx):
            out[j] = detok(ids[r])
    return out


def bleu(tr, beam=1):
    return sacrebleu.corpus_bleu(translate_test(tr, beam), [test_refs]).score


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

    def translator(self):
        return Translator(self.step, DECODE_ROWS, MAX_LEN)

    def bleu(self, tr, beam=1):
        return bleu(tr, beam)

    def memory_gb(self):
        return drv.memory_in_use() / 2 ** 30


class TorchEngine:
    def __init__(self, cfg, init_state):
        torch.manual_seed(SEED)
        torch._dynamo.reset()
        self.cfg, self.names = cfg, list(init_state)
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

    def translator(self):
        """A houssem_torch decode step that gets this model's weights at
        every BLEU check (same decoder as the houssem_torch engine)."""
        self._dec_step = TrainStep(Transformer(self.cfg), 8, 8, 8,
                                   precision="fp16", device=GPU)
        return Translator(self._dec_step, DECODE_ROWS, MAX_LEN)

    def bleu(self, tr, beam=1):
        sd = {k: v.detach().float().cpu().numpy()
              for k, v in self.model.state_dict().items()}
        state = {}
        for name in self.names:
            v = sd[torch_name(name)]
            state[name] = v.T if (v.ndim == 2 and name != "embedding.weight") else v
        load_flat(self._dec_step, state)
        return bleu(tr, beam)

    def memory_gb(self):
        return torch.cuda.max_memory_allocated(torch_dev) / 2 ** 30


# %% Cell 5: train every (size, engine)
def run(engine_cls, name, cfg, init_state):
    t0 = time.perf_counter()
    eng = engine_cls(cfg, init_state)
    eng.sync()
    eval_time, tr, mem_gb = 0.0, None, None
    curve, log = [(0, time.perf_counter() - t0, 0.0)], []
    for i, (L, idx) in enumerate(PLAN, start=1):
        eng.train(to_batch([train_ids[j] for j in idx], L, L),
                  noam_lr(i, cfg.d_model, WARMUP_STEPS, LR_FACTOR))
        if i % EVAL_EVERY == 0 or i == TRAIN_STEPS:
            eng.sync()
            te = time.perf_counter()
            el = te - t0 - eval_time          # wall time incl. setup / compile
            log.append((i, el))
            if tr is None:
                # Training memory only: measured before the decoder (which
                # is evaluation, and outside torch's allocator for torch).
                mem_gb = eng.memory_gb()
                tr = eng.translator()
            b = eng.bleu(tr)
            curve.append((i, el, b))
            eval_time += time.perf_counter() - te
            print(f"[d{cfg.d_model} {name}] step {i:5d}  {el:7.1f}s  "
                  f"loss {eng.loss():.3f}  BLEU {b:5.2f}  SM {sm_clock()}",
                  flush=True)
    wall = log[-1][1]
    (i0, e0), (i1, e1) = log[0], log[-1]
    tb = time.perf_counter()
    beam_bleu = eng.bleu(tr, BEAM)
    beam_s = time.perf_counter() - tb
    res = dict(engine=name, d_model=cfg.d_model, n_heads=cfg.n_heads,
               params=sum(int(np.prod(v.shape)) for v in init_state.values()),
               wall_s=wall, first_eval_s=e0,
               steady_ms=(e1 - e0) / max(i1 - i0, 1) * 1e3, curve=curve,
               bleu_greedy=curve[-1][2], bleu_beam=beam_bleu, beam_s=beam_s,
               loss=eng.loss(), mem_gb=mem_gb)
    del tr, eng
    free_gpu()
    print(f"== d{cfg.d_model} {name}: {wall:.0f} s wall (incl. setup), "
          f"{res['steady_ms']:.1f} ms/step steady, BLEU greedy "
          f"{res['bleu_greedy']:.2f} / beam{BEAM} {beam_bleu:.2f}, "
          f"{res['mem_gb']:.2f} GB", flush=True)
    return res


def time_to(curve, target):
    """Wall seconds when greedy BLEU first reaches `target` (linear between
    evaluations), or None."""
    for (i0, t0_, b0), (i1, t1, b1) in zip(curve, curve[1:]):
        if b1 >= target:
            return t0_ + (t1 - t0_) * (target - b0) / max(b1 - b0, 1e-9)
    return None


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
out = f"{WORK}/showcase_{stamp}"
os.makedirs(out, exist_ok=True)
gpu_name = drv.device_info(GPU).name
by = {(r["engine"], r["d_model"]): r for r in results}
lines = [f"# Time to BLEU: houssem_torch vs torch.compile ({gpu_name})", "",
         f"opus-100 {SRC_LANG}->{TGT_LANG}, {len(train_ids):,} pairs <= {MAX_LEN} "
         f"tokens, vocab {VOCAB}, head size {HEAD_DIM}, d_ff = 4 x d_model, "
         f"{LAYERS}+{LAYERS} layers, buckets {list(BUCKETS)} with "
         f"{PAIRS_PER_BATCH} pairs (~{plan_tokens / TRAIN_STEPS:.0f} target tokens "
         f"per step), {TRAIN_STEPS} steps, Noam warmup {WARMUP_STEPS}, fp16, "
         f"clip {MAX_GRAD_NORM}. Same weights, batches and schedule for both "
         f"engines, both on cuda:{GPU}. Wall time includes setup (and "
         f"torch.compile); BLEU evaluation excluded. BLEU: sacreBLEU on "
         f"{len(test_src)} test sentences, both engines decoded by the same "
         f"houssem_torch GPU decoder.", "",
         "| d_model | params | engine | wall s | steady ms/step | greedy BLEU | "
         f"beam{BEAM} BLEU | training memory GB |",
         "|---:|---:|---|---:|---:|---:|---:|---:|"]
for r in results:
    lines.append(f"| {r['d_model']} | {r['params'] / 1e6:.1f}M | {r['engine']} | "
                 f"{r['wall_s']:.0f} | {r['steady_ms']:.1f} | {r['bleu_greedy']:.2f} "
                 f"| {r['bleu_beam']:.2f} | {r['mem_gb']:.2f} |")
lines += ["", "Time to reach a greedy BLEU (wall seconds incl. setup; - = not "
          "reached):", "",
          "| d_model | BLEU | houssem_torch s | torch.compile s | speedup |",
          "|---:|---:|---:|---:|---:|"]
for d in D_MODELS:
    a, b = by[HT, d], by[TC, d]
    for target in BLEU_TARGETS:
        ta, tb = time_to(a["curve"], target), time_to(b["curve"], target)
        sp = f"{tb / ta:.2f}x" if ta and tb else "-"
        fmt = lambda t: f"{t:.0f}" if t else "-"  # noqa: E731
        lines.append(f"| {d} | {target} | {fmt(ta)} | {fmt(tb)} | {sp} |")
    lines.append(f"| {d} | all {TRAIN_STEPS} steps | {a['wall_s']:.0f} | "
                 f"{b['wall_s']:.0f} | {b['wall_s'] / a['wall_s']:.2f}x |")
report = "\n".join(lines) + "\n"
print(report)
with open(f"{out}/showcase.md", "w", encoding="utf-8") as f:
    f.write(report)
with open(f"{out}/showcase.json", "w", encoding="utf-8") as f:
    json.dump(dict(gpu=gpu_name, torch=torch.__version__, vocab=VOCAB,
                   buckets=list(BUCKETS), pairs_per_batch=PAIRS_PER_BATCH,
                   steps=TRAIN_STEPS, results=results), f, indent=1, default=float)
tok.save(f"{out}/tokenizer.json")

fig, axes = plt.subplots(1, len(D_MODELS), figsize=(6 * len(D_MODELS), 4.2),
                         squeeze=False)
for ax, d in zip(axes[0], D_MODELS):
    for name, style in ((HT, "-"), (TC, "--")):
        c = by[name, d]["curve"]
        ax.plot([t / 60 for _, t, _ in c], [b for _, _, b in c], style,
                marker="o", ms=3, label=name)
    ax.set(xlabel="wall minutes (incl. setup / compile)", ylabel="greedy BLEU",
           title=f"d_model {d}: BLEU vs wall time")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{out}/showcase.png", dpi=120)
try:
    from IPython.display import display as _show
    _show(fig)
except Exception:  # noqa: BLE001  (not in a notebook)
    pass

import shutil

archive = shutil.make_archive(out, "zip", out)
print("zip:", archive)
try:
    from IPython.display import FileLink, display
    display(FileLink(os.path.relpath(archive, WORK)))
except Exception:  # noqa: BLE001  (not in a notebook)
    pass
