"""Whole training step under different TrainStep options (default: plain,
CUTLASS FFN epilogues, CUTLASS + CUDA graphs), ms per step per shape.

Same seeds and batches in every mode. The CUTLASS forward draws its FFN
dropout masks differently, so its losses agree with the plain step only
statistically (shown for a sanity check). Also prints the per-shape
CUTLASS choices made at startup and the activation memory.

Run from the repository root (needs CuPy, a CUDA GPU and nvcc):
    python benchmarks/step_modes_bench.py --shapes 32x32x32 64x64x64 128x64x64
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import houssem_torch as ht  # noqa: E402
from houssem_torch.backends.cuda import driver as drv  # noqa: E402
from houssem_torch.backends.cuda.train_step import TrainStep  # noqa: E402
from houssem_torch.models import Transformer, TransformerConfig  # noqa: E402
from graph_bench import parse_shape, run_steps  # noqa: E402
from trainstep_profile import make_batch, table  # noqa: E402

MODES = {
    "plain": {},
    "cutlass": {"cutlass_ffn": True},
    "cutlass+graphs": {"cutlass_ffn": True, "cuda_graphs": True},
    "graphs": {"cuda_graphs": True},
}


def measure(cfg, shape, opts, args):
    import cupy
    cupy.get_default_memory_pool().free_all_blocks()
    B, S, T = shape
    ht.manual_seed(0)
    step = TrainStep(Transformer(cfg), B, S, T, max_grad_norm=1.0,
                     device=args.device, **opts)
    n = args.steps
    batches = [make_batch(cfg, B, S, T, 0.5, seed=i) for i in range(n)]
    lrs = [1e-4 * (1 + i / n) for i in range(n)]
    run_steps(step, batches[:3], lrs[:3])
    total = [run_steps(step, batches, lrs)[1] * 1e3 / n
             for _ in range(args.rounds)]
    drv.synchronize()
    out = (statistics.median(total), step.last_loss(),
           step.memory_bytes() / 1e9, dict(step.cutlass_plan))
    del step
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/transformer_base.json")
    ap.add_argument("--shapes", nargs="+", type=parse_shape,
                    default=[(32, 32, 32), (64, 32, 32), (64, 64, 64),
                             (128, 64, 64)])
    ap.add_argument("--modes", nargs="+", default=["plain", "cutlass",
                                                   "cutlass+graphs"],
                    choices=list(MODES))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", default="step_modes_bench.md")
    args = ap.parse_args()
    if not drv.is_available():
        sys.exit("needs CuPy and a CUDA GPU")
    cfg = TransformerConfig.from_json(args.config)
    rows, plans = [], []
    base = args.modes[0]
    for shape in args.shapes:
        label = "x".join(str(x) for x in shape)
        res = {m: measure(cfg, shape, MODES[m], args) for m in args.modes}
        row = [label]
        for m in args.modes:
            ms, loss, gb, plan = res[m]
            row += [f"{ms:.2f}", f"{res[base][0] / ms:.3f}x", f"{gb:.2f}",
                    f"{loss:.4f}"]
            if plan:
                plans.append([label, m, ", ".join(
                    f"{k}: fwd tile {v[0]}, bwd {v[1]}" for k, v in plan.items())])
        rows.append(row)
        print(" | ".join(row), flush=True)
    header = ["B x S x T"]
    for m in args.modes:
        header += [f"{m} ms", f"{m} vs {base}", f"{m} GB", f"{m} loss"]
    info = drv.device_info(args.device)
    lines = [f"# TrainStep modes on {info.name}", "",
             f"`{args.config}`, fp16, max_grad_norm 1.0, median of "
             f"{args.rounds} rounds x {args.steps} steps (wall clock, sync "
             "per round). GB = device memory held after the run.", ""]
    lines += table(header, rows)
    if plans:
        from houssem_torch.backends.cuda import cutlass
        lines += ["", "CUTLASS choices (tile index: "
                  + ", ".join(f"{k} = {v}" for k, v in cutlass.TILES.items())
                  + "):", ""]
        lines += table(["shape", "mode", "plan"], plans)
        lines += ["", "Startup timings (us):", ""]
        lines += table(["key", "chosen", "us"],
                       [[str(k), str(v["chosen"]), str(v["us"])]
                        for k, v in cutlass.choices().items()])
    text = "\n".join(lines)
    print(text)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
