"""A model project driving the GPU engine through a contract, in two phases
with a session restart in between.

The "project" here is a toy: reverse random token sequences (3 to 22
tokens). It owns the data, the learning-rate schedule and the loop; the
engine only gets the contract (contract.json next to this file), token-id
batches and a learning rate.

    python examples/contract_run/run.py phase1 [--out DIR]
        trains steps 1..SPLIT, saves the checkpoint, then keeps training to
        TOTAL as an uninterrupted reference (its per-step losses are saved),
        and zips the output folder.
    -- restart the session --
    python examples/contract_run/run.py phase2 [--out DIR]
        finds the checkpoint (in DIR, or in an uploaded Kaggle input),
        resumes it in a fresh process, trains SPLIT+1..TOTAL, compares each
        loss with the reference, saves the final checkpoint, zips the folder.

Batches are a function of the step number, so the resumed run sees the same
data without saving any loader state.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np

from houssem_torch.backends.cuda import engine
from houssem_torch.backends.cuda.decoder import Translator
from houssem_torch.contract import Contract
from houssem_torch.optim.lr_schedule import noam_lr

HERE = Path(__file__).resolve().parent
SPLIT, TOTAL, WARMUP, LOG_EVERY = 1000, 2000, 300, 100
DEFAULT_OUT = (Path("/kaggle/working/contract_run_out")
               if Path("/kaggle/working").is_dir() else Path("contract_run_out"))


def make_batch(c: Contract, step: int):
    """Step `step`'s batch: even steps short sentences (bucket 12), odd
    steps up to 22 tokens (bucket 24). Deterministic in the step number."""
    m = c.model
    rows, _, _ = c.batches[0]
    rng = np.random.default_rng([c.seed, step])
    hi = 11 if step % 2 == 0 else 22
    lengths = rng.integers(3, hi + 1, size=rows)
    width = hi + 1
    src = np.full((rows, hi), m.pad_id)
    tgt_in = np.full((rows, width), m.pad_id)
    tgt_out = np.full((rows, width), m.pad_id)
    for i, n in enumerate(lengths):
        seq = rng.integers(3, m.vocab_size, size=n)
        src[i, :n] = seq
        tgt_in[i, 0], tgt_in[i, 1:n + 1] = m.bos_id, seq[::-1]
        tgt_out[i, :n], tgt_out[i, n] = seq[::-1], m.eos_id
    return src, tgt_in, tgt_out


def lr_at(c: Contract, step: int) -> float:
    return noam_lr(step, c.model.d_model, WARMUP, factor=2.0)


def train(step, c, first, last, log):
    """Steps first..last; returns {step: loss}."""
    losses = {}
    t0 = time.perf_counter()
    for i in range(first, last + 1):
        step(*make_batch(c, i), lr=lr_at(c, i))
        losses[i] = step.last_loss()
        if i % LOG_EVERY == 0:
            s = step.stats()
            log(f"step {i:5d}  loss {s['loss']:.4f}  grad_norm "
                f"{s['grad_norm']:.3f}  loss_scale {s['loss_scale']:.0f}  "
                f"lr {lr_at(c, i):.2e}  {time.perf_counter() - t0:.1f}s")
    return losses


def accuracy(step, c, n=256):
    """Exact-match accuracy of greedy decoding on fresh sequences."""
    tr = Translator(step, batch_size=64, src_len=24)
    rng_step = 10 ** 6
    hits, samples = 0, []
    for k in range(n // 64):
        src, _, tgt_out = make_batch(c, rng_step + 2 * k + 1)
        pred = tr.translate_greedy(src, max_new_tokens=24)
        pred = np.pad(pred, ((0, 0), (0, 24 - pred.shape[1])))
        for p, t, s in zip(pred, tgt_out, src):
            e = int(np.argmax(t == c.model.eos_id))
            hits += np.array_equal(p[:e + 1], t[:e + 1])
            if len(samples) < 3:
                samples.append(f"{s[:e].tolist()} -> {p[:e].tolist()}")
    return hits / n, samples


def zip_folder(out: Path):
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            z.write(f, Path(out.name) / f.relative_to(out))
    return archive


def find_checkpoint(out: Path) -> Path:
    """out/ckpt_step*.npz, else an uploaded copy under /kaggle/input (the
    folder or its zip, extracted into out)."""
    name = f"ckpt_step{SPLIT}.npz"
    if (out / name).is_file():
        return out / name
    inputs = Path("/kaggle/input")
    if inputs.is_dir():
        for f in inputs.rglob(name):
            out.mkdir(parents=True, exist_ok=True)
            for g in f.parent.iterdir():
                if g.is_file():
                    shutil.copy2(g, out / g.name)
            return out / name
        for z in inputs.rglob("*.zip"):
            with zipfile.ZipFile(z) as zf:
                members = [m for m in zf.namelist() if m.endswith(name)]
                if members:
                    prefix = members[0][:-len(name)]
                    out.mkdir(parents=True, exist_ok=True)
                    for m in zf.namelist():
                        if m.startswith(prefix) and not m.endswith("/"):
                            (out / m[len(prefix):]).write_bytes(zf.read(m))
                    return out / name
    sys.exit(f"no {name} in {out} or /kaggle/input: run phase1 first, or "
             f"upload its folder / zip as a Kaggle input")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["phase1", "phase2"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / f"{args.phase}.log", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")

    if args.phase == "phase1":
        c = Contract.from_json(HERE / "contract.json")
        c.to_json(out / "contract.json")
        plan = engine.plan(c)
        log(str(plan))
        (out / "plan.txt").write_text(str(plan) + "\n", encoding="utf-8")
        step = engine.build(c, strict=True)
        n = sum(int(np.prod(s)) for s in step.main.shapes.values())
        log(f"parameters: {n:,}")
        log(f"--- phase 1: steps 1..{SPLIT}")
        losses = train(step, c, 1, SPLIT, log)
        acc, samples = accuracy(step, c)
        log(f"exact-match accuracy after step {SPLIT}: {acc:.1%}")
        for s in samples:
            log(f"  {s}")
        ck = out / f"ckpt_step{SPLIT}.npz"
        engine.save(step, ck, extra={"next_step": SPLIT + 1,
                                     "accuracy": acc})
        log(f"saved {ck} ({ck.stat().st_size / 2**20:.1f} MiB)")
        log(f"--- reference: uninterrupted steps {SPLIT + 1}..{TOTAL}")
        ref = train(step, c, SPLIT + 1, TOTAL, log)
        json.dump({"phase1": losses, "reference": ref},
                  open(out / "losses_phase1.json", "w"), indent=1)
        acc, _ = accuracy(step, c)
        log(f"reference exact-match accuracy after step {TOTAL}: {acc:.1%}")
    else:
        ck = find_checkpoint(out)
        log(f"resuming from {ck}")
        step, extra = engine.resume(ck)
        log(f"checkpoint extra: {extra}   engine steps: "
            f"{step.stats()['steps']}   loss_scale: "
            f"{step.stats()['loss_scale']:.0f}")
        c = step.contract
        first = extra["next_step"]
        log(f"--- phase 2: resumed steps {first}..{TOTAL}")
        losses = train(step, c, first, TOTAL, log)
        acc, samples = accuracy(step, c)
        log(f"exact-match accuracy after step {TOTAL}: {acc:.1%}")
        for s in samples:
            log(f"  {s}")
        ref_path = out / "losses_phase1.json"
        if ref_path.is_file():
            ref = {int(k): v for k, v in
                   json.load(open(ref_path))["reference"].items()}
            got = np.array([losses[i] for i in sorted(losses)])
            want = np.array([ref[i] for i in sorted(losses)])
            rel = np.abs(got - want) / np.abs(want)
            # The first resumed steps must match the uninterrupted run (an
            # exact restore); later ones drift apart because float atomics
            # (bias gradients, loss) add in a varying order and training
            # amplifies the rounding: same quality, other trajectory.
            log(f"resumed vs uninterrupted loss, first 3 steps: max rel diff "
                f"{rel[:3].max():.2e} ({'exact restore' if rel[:3].max() < 1e-4 else 'RESTORE MISMATCH'})")
            log(f"later steps drift (float atomics): mean rel diff "
                f"{rel.mean():.2e}; final loss {got[-1]:.4f} vs "
                f"{want[-1]:.4f}")
        json.dump({"phase2": losses}, open(out / "losses_phase2.json", "w"),
                  indent=1)
        ck2 = out / f"ckpt_step{TOTAL}.npz"
        engine.save(step, ck2, extra={"next_step": TOTAL + 1, "accuracy": acc},
                    keep_last=2)
        log(f"saved {ck2}")
        final = out / "final_model.npz"
        engine.export(step, final, extra={"accuracy": acc, "steps": TOTAL})
        log(f"exported {final} ({final.stat().st_size / 2**20:.1f} MiB, "
            f"weights + contract) vs checkpoint "
            f"{ck2.stat().st_size / 2**20:.1f} MiB")
    log_file.close()
    archive = zip_folder(out)
    print(f"zipped {out} -> {archive} ({archive.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
