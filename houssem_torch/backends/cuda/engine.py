"""The GPU engine behind a contract: build, check, checkpoint, resume.

A model project writes a contract file (see houssem_torch.contract) and
drives the engine with it:

    from houssem_torch.backends.cuda import engine

    print(engine.plan("run.json"))         # which kernels each shape gets
    step = engine.build("run.json")        # compiled for exactly those shapes
    for i, (src, tgt_in, tgt_out) in enumerate(batches):
        step(src, tgt_in, tgt_out, lr=schedule(i))
        if i % 1000 == 0:
            engine.save(step, f"ckpt_step{i}.npz", extra={"step": i},
                        keep_last=3)

    # a new process / session:
    step, extra = engine.resume("ckpt_step5000.npz")  # same engine, state
    start = extra["step"] + 1

    # training done: the model alone (weights + contract, fp16)
    engine.export(step, "final_model.npz")

A checkpoint holds everything the next step depends on: fp32 master
weights, AdamW moments, the step count and bias corrections, the loss
scale and its growth counter, and the dropout random state, plus the
contract it was trained under and the project's own `extra` (any JSON
value: data position, schedule state, ...). On one GPU a resumed run takes
the same steps as an uninterrupted one. Under data parallel, save on rank 0
and load on every rank; each rank then derives a fresh dropout stream from
the saved one.

The file is a plain .npz (NumPy only, no pickle), written atomically, so a
crash while saving never leaves a half-written checkpoint, and it can be
read without a GPU (`read_checkpoint`), e.g. to load the weights into the
CPU Transformer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
from pathlib import Path

import numpy as np

from houssem_torch.contract import Contract
from houssem_torch.backends.cuda.train_step import (attention_path,
                                                    ce_register_resident,
                                                    ffn_vec_width)

CHECKPOINT_FORMAT = "houssem_torch.checkpoint"
CHECKPOINT_VERSION = 1
MODEL_FORMAT = "houssem_torch.model"
MODEL_VERSION = 1
_PARTS = ("weights", "adam_m", "adam_v")
# Model settings that change how training behaves but not what the
# parameters mean: a checkpoint may be resumed with other values.
TRAINING_ONLY = frozenset({"dropout", "ffn_dropout", "label_smoothing",
                           "label_smoothing_mode"})


# ---------------------------------------------------------------------------
# Plan: what the engine will run for a contract (no GPU needed)
# ---------------------------------------------------------------------------

@dataclass
class Plan:
    """What `build` will run for a contract.

    shapes:   per batch shape, the attention path of the encoder
              self-attention, decoder self-attention and cross-attention
              ("whole" / "flash": fused kernels; "unfused": cuBLAS +
              softmax, storing L x L probabilities).
    errors:   what the engine cannot run at all (build raises).
    warnings: where a shape loses a fast path, and why.
    """
    contract: Contract
    shapes: dict = field(default_factory=dict)
    cross_entropy: str = ""
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def fast(self) -> bool:
        """No errors and no lost fast path."""
        return not self.errors and not self.warnings

    def __str__(self) -> str:
        c = self.contract
        m = c.model
        dk = m.d_model // m.n_heads
        lines = [f"model d_model {m.d_model}, {m.n_heads} heads (d_k {dk}), "
                 f"d_ff {m.d_ff}, {m.n_encoder_layers}+{m.n_decoder_layers} "
                 f"layers, vocab {m.vocab_size}, {c.precision}",
                 f"cross-entropy: {self.cross_entropy}",
                 "batch shape (rows, src, tgt): enc-self / dec-self / cross"]
        for shape, paths in self.shapes.items():
            lines.append(f"  {shape}: " + " / ".join(paths))
        lines += [f"ERROR: {e}" for e in self.errors]
        lines += [f"slower: {w}" for w in self.warnings]
        if self.fast:
            lines.append("every shape runs on the fast path")
        return "\n".join(lines)


def _attention_reason(dk, half, lq, lk):
    if not half:
        return "precision fp32 (the fused attention kernels are fp16)"
    if dk % 8 or dk // 8 > 32 or (dk // 8) & (dk // 8 - 1):
        return (f"head size {dk} (fused attention needs a power of two "
                f"from 8 to 256: pick d_model / n_heads in 16, 32, 64, 128)")
    return (f"head size {dk} at {lq}x{lk} tokens is too long for the "
            f"whole-sequence kernels and too wide for the flash tiles "
            f"(flash needs head size <= 128)")


def plan(contract, fused_attention=True) -> Plan:
    """Check a contract against the engine and say which kernels each
    batch shape will use. Needs no GPU."""
    c = Contract.load(contract)
    m, half = c.model, c.precision == "fp16"
    dk = m.d_model // m.n_heads
    p = Plan(c)
    if m.norm_position != "pre":
        p.errors.append("norm_position 'post' is not supported by the GPU "
                        "engine (use 'pre')")
    if m.d_model % 32:
        p.errors.append(f"d_model {m.d_model} must be divisible by 32")
    if m.d_ff // ffn_vec_width(m.d_ff, half) > 1024:
        p.errors.append(f"d_ff {m.d_ff} is too wide for the FFN kernels "
                        f"(make it divisible by 8, at most 8192)")

    lost = {}
    for rows, S, T in c.batches:
        paths = []
        for lq, lk in ((S, S), (T, T), (T, S)):
            kind = attention_path(lq, lk, dk, half, fused_attention)
            paths.append(kind or "unfused")
            if kind is None:
                lost.setdefault(_attention_reason(dk, half, lq, lk), []).append(
                    (rows, S, T))
        p.shapes[(rows, S, T)] = paths
    for reason, shapes in lost.items():
        p.warnings.append(f"unfused attention for {sorted(set(shapes))}: "
                          f"{reason}")

    if ce_register_resident(m.vocab_size, half):
        p.cross_entropy = "register-resident one-pass kernel"
    else:
        p.cross_entropy = "generic kernel"
        p.warnings.append(f"vocab {m.vocab_size} is above ~32k: the "
                          f"cross-entropy uses the generic kernel")
    if half:
        for name, n in (("vocab_size", m.vocab_size), ("d_ff", m.d_ff)):
            if n % 8:
                p.warnings.append(f"{name} {n} is not divisible by 8: the "
                                  f"fp16 matrix multiplies lose tensor-core "
                                  f"alignment")
    return p


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build(contract, weights: dict | None = None, *, strict: bool = False,
          device: int = 0, **engine_options):
    """The training step for a contract: a TrainStep for one batch shape,
    a BucketedTrainStep for several (sharing the parameters).

    weights: {name: array} to start from (default: a fresh initialisation
             from the contract's seed, the CPU Transformer's).
    strict:  raise if any shape would lose a fast path (see `plan`).
    engine_options: how to run, not what (TrainStep keywords such as
             cuda_graphs, cutlass_ffn, fused_attention, tune_gemms).
    The returned step has `.contract`."""
    import houssem_torch as ht
    from houssem_torch.models import Transformer
    from houssem_torch.backends.cuda.train_step import (BucketedTrainStep,
                                                        TrainStep)

    c = Contract.load(contract)
    p = plan(c, engine_options.get("fused_attention", True))
    if p.errors:
        raise ValueError("contract cannot run on the GPU engine:\n  "
                         + "\n  ".join(p.errors))
    if strict and p.warnings:
        raise ValueError("contract loses fast paths (strict=True):\n  "
                         + "\n  ".join(p.warnings))
    reserved = set(c.step_options()) & set(engine_options)
    if reserved:
        raise ValueError(f"{sorted(reserved)} are set by the contract, not "
                         f"by engine options")
    ht.manual_seed(c.seed)
    model = Transformer(c.model)
    options = dict(c.step_options(), device=device, **engine_options)
    if len(c.batches) == 1:
        step = TrainStep(model, *c.batches[0], **options)
    else:
        step = BucketedTrainStep(model, c.batches[0][0], c.batches, **options)
    if weights is not None:
        step.load_state_dict(weights)
    step.contract = c
    return step


def contract_of(step) -> Contract:
    """The contract a step runs (built from its settings if it was not made
    by `build`)."""
    c = getattr(step, "contract", None)
    if c is not None:
        return c
    main = getattr(step, "main", step)
    shapes = (getattr(step, "buckets", None)
              or [(main.B, main.S, main.T)])
    o = main._options
    return Contract(model=main.cfg, batches=tuple(shapes),
                    precision=o["precision"], betas=tuple(o["betas"]),
                    eps=o["eps"], weight_decay=o["weight_decay"],
                    max_grad_norm=o["max_grad_norm"],
                    init_scale=o["init_scale"],
                    growth_interval=o["growth_interval"], seed=o["seed"])


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def _write_npz(path, arrays) -> None:
    """np.savez to `path`, atomically (a temporary file, then a rename)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _header(path) -> dict | None:
    """The JSON header of a houssem_torch .npz file, None if it has none."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if "header" not in z.files:
                return None
            return json.loads(str(z["header"]))
    except (OSError, ValueError):
        return None


def _numbered(path):
    """(regex matching path's name with its last number free, that number),
    e.g. run2_step1000.npz matches run2_step<n>.npz; None if no number."""
    name = Path(path).name
    stem_end = len(name) - len(Path(name).suffix)
    digits = list(re.finditer(r"\d+", name[:stem_end]))
    if not digits:
        return None, None
    d = digits[-1]
    pattern = (re.escape(name[:d.start()]) + r"(\d+)"
               + re.escape(name[d.end():]) + "$")
    return re.compile(pattern), int(d.group())


def _rotate(path, keep_last: int) -> list:
    """Delete the older checkpoints of `path`'s series, keeping the
    `keep_last` highest-numbered ones (path included). A series is the
    files in path's folder named like path up to its numbers
    (ckpt_step1000.npz, ckpt_step2000.npz, ...) that are houssem_torch
    checkpoints; nothing else is touched. Returns the deleted paths."""
    path = Path(path)
    pattern, _ = _numbered(path)
    series = []
    for f in path.parent.iterdir():
        m = pattern.match(f.name) if f.is_file() else None
        if m is None:
            continue
        h = _header(f) if f != path else {"format": CHECKPOINT_FORMAT}
        if h is not None and h.get("format") == CHECKPOINT_FORMAT:
            series.append((int(m.group(1)), f))
    series.sort()
    doomed = [f for _, f in series[:-keep_last]] if keep_last else []
    doomed = [f for f in doomed if f != path]
    for f in doomed:
        f.unlink()
    return doomed


def save(step, path, extra=None, *, keep_last: int | None = None) -> None:
    """Write the step's whole training state (see the module docstring) to
    `path` (.npz), atomically. `extra`: any JSON value of the caller's
    (e.g. {"step": i, "epoch": e}), returned by `load` / `resume`.

    keep_last: after writing, delete older checkpoints of the same series
    so that only the newest `keep_last` remain. The file name must carry
    a number (e.g. f"ckpt_step{i}.npz"); the series is the files in its
    folder named the same except for that (last) number, newest = highest
    number. Only houssem_torch checkpoints are ever deleted."""
    if keep_last is not None:
        if int(keep_last) < 1:
            raise ValueError("keep_last must be at least 1")
        if _numbered(path)[0] is None:
            raise ValueError(f"keep_last needs a numbered checkpoint path "
                             f"(e.g. ckpt_step{{i}}.npz), got {Path(path).name}")
    arrays, meta = step.engine_state()
    header = {"format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION,
              "contract": contract_of(step).to_dict(),
              "engine": meta, "extra": extra}
    out = {"header": np.array(json.dumps(header))}
    for part in _PARTS:
        for name, a in arrays[part].items():
            out[f"{part}/{name}"] = a
    _write_npz(path, out)
    if keep_last is not None:
        _rotate(path, int(keep_last))


# ---------------------------------------------------------------------------
# Final model files: weights + contract, no optimizer state
# ---------------------------------------------------------------------------

def export(step, path, dtype: str = "fp16", extra=None) -> None:
    """Write the trained model alone to `path` (.npz), atomically: the
    weights and the contract, without the optimizer state a checkpoint
    carries (an fp16 export is ~1/6 of a checkpoint). Load it with
    `read_model` / `cpu_model`, or train / decode on with
    build(read_model(path)["contract"], weights=read_model(path)["weights"]).

    dtype: "fp16" (half the size; the weights the fp16 engine computes
           with) or "fp32" (the exact master weights).
    extra: any JSON value of the caller's (e.g. {"bleu": 27.1})."""
    if dtype not in ("fp16", "fp32"):
        raise ValueError(f"dtype must be 'fp16' or 'fp32', got {dtype!r}")
    weights = step.state_dict()
    if dtype == "fp16":
        big = [k for k, w in weights.items()
               if np.abs(w).max(initial=0.0) > np.finfo(np.float16).max]
        if big:
            raise ValueError(f"weights too large for fp16 in {big[:3]}: "
                             f"export with dtype='fp32'")
    np_dtype = np.float16 if dtype == "fp16" else np.float32
    header = {"format": MODEL_FORMAT, "version": MODEL_VERSION,
              "contract": contract_of(step).to_dict(), "dtype": dtype,
              "extra": extra}
    out = {"header": np.array(json.dumps(header))}
    for name, w in weights.items():
        out[f"weights/{name}"] = w.astype(np_dtype)
    _write_npz(path, out)


def read_model(path) -> dict:
    """{"contract": Contract, "weights": {name: fp32 array}, "extra"} from
    an `export` file, or the weights of a checkpoint. Needs no GPU."""
    h = _header(path)
    fmt = h.get("format") if h else None
    if fmt == CHECKPOINT_FORMAT:
        ck = read_checkpoint(path)
        return {"contract": ck["contract"], "weights": ck["weights"],
                "extra": ck["extra"]}
    if fmt != MODEL_FORMAT:
        raise ValueError(f"{path} is not a houssem_torch model or checkpoint")
    if h.get("version") != MODEL_VERSION:
        raise ValueError(f"model file version {h.get('version')} is not "
                         f"supported (reads {MODEL_VERSION})")
    with np.load(path, allow_pickle=False) as z:
        weights = {k.partition("/")[2]: z[k].astype(np.float32)
                   for k in z.files if k.startswith("weights/")}
    return {"contract": Contract.from_dict(h["contract"]), "weights": weights,
            "extra": h["extra"]}


def cpu_model(path):
    """The CPU Transformer of an `export` file (or a checkpoint), with its
    weights loaded, e.g. for decoding on a machine without a GPU."""
    from houssem_torch.models import Transformer
    m = read_model(path)
    model = Transformer(m["contract"].model)
    model.load_state_dict(m["weights"])
    return model


def read_checkpoint(path) -> dict:
    """{"contract": Contract, "weights", "adam_m", "adam_v": {name: array},
    "engine": dict, "extra": the caller's value}. Needs no GPU."""
    with np.load(path, allow_pickle=False) as z:
        if "header" not in z.files:
            raise ValueError(f"{path} is not a houssem_torch checkpoint")
        header = json.loads(str(z["header"]))
        if header.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{path} is not a houssem_torch checkpoint")
        if header.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"checkpoint version {header.get('version')} "
                             f"is not supported (reads {CHECKPOINT_VERSION})")
        parts = {part: {} for part in _PARTS}
        for key in z.files:
            part, _, name = key.partition("/")
            if part in parts:
                parts[part][name] = z[key]
    return {"contract": Contract.from_dict(header["contract"]),
            "engine": header["engine"], "extra": header["extra"], **parts}


def load(step, path):
    """Restore a checkpoint into `step` and return its `extra`. The step's
    model must be the checkpoint's (except the TRAINING_ONLY settings such
    as dropout); its batch shapes, precision and engine options may differ
    (e.g. new buckets after a restart)."""
    return _restore(step, read_checkpoint(path))


def _restore(step, ck):
    mine, saved = contract_of(step).model.to_dict(), ck["contract"].model.to_dict()
    diff = sorted(k for k in set(mine) | set(saved)
                  if k not in TRAINING_ONLY and mine.get(k) != saved.get(k))
    if diff:
        raise ValueError("checkpoint model differs from this step's: "
                         + ", ".join(f"{k} {saved.get(k)!r} vs {mine.get(k)!r}"
                                     for k in diff))
    step.load_engine_state({p: ck[p] for p in _PARTS}, ck["engine"])
    return ck["extra"]


def resume(path, contract=None, *, device: int = 0, **engine_options):
    """(step, extra): build the engine from the checkpoint's contract (or a
    new `contract` with the same model, e.g. other batch shapes) and
    restore the checkpoint into it."""
    ck = read_checkpoint(path)
    c = ck["contract"] if contract is None else Contract.load(contract)
    step = build(c, device=device, **engine_options)
    return step, _restore(step, ck)
