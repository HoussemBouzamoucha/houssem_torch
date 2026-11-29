"""CUDA Graphs for the training step: eager launches vs graph replay.

For each batch shape: ms per training step with eager launches and with
CUDA graphs, and the host time to queue one step (how long the CPU is
busy launching). The gap shows how much of the step was launch overhead.
Also checks that both modes train alike: same seeds, same batches, the
loss after the timed steps must agree to rounding.

Run from the repository root (needs CuPy and a CUDA GPU):
    python benchmarks/graph_bench.py --shapes 8x16x16 32x32x32 64x64x64 128x64x64
Writes the markdown table to --out (default graph_bench.md).
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import houssem_torch as ht  # noqa: E402
from houssem_torch.backends.cuda import driver as drv  # noqa: E402
from houssem_torch.backends.cuda.train_step import TrainStep  # noqa: E402
from houssem_torch.models import Transformer, TransformerConfig  # noqa: E402
from trainstep_profile import make_batch, table  # noqa: E402


def run_steps(step, batches, lrs):
    """Queue every step; returns (host seconds to queue, total seconds)."""
    drv.synchronize()
    t0 = time.perf_counter()
    for b, lr in zip(batches, lrs):
        step(*b, lr=lr)
    t1 = time.perf_counter()
    drv.synchronize()
    return t1 - t0, time.perf_counter() - t0


def measure(cfg, shape, graphs, args):
    import cupy
    cupy.get_default_memory_pool().free_all_blocks()
    B, S, T = shape
    ht.manual_seed(0)
    step = TrainStep(Transformer(cfg), B, S, T, max_grad_norm=1.0,
                     device=args.device, cuda_graphs=graphs)
    n = args.steps
    batches = [make_batch(cfg, B, S, T, 0.5, seed=i) for i in range(n)]
    lrs = [1e-4 * (1 + i / n) for i in range(n)]
    run_steps(step, batches[:3], lrs[:3])       # warm-up: eager, record, replay
    queue, total = [], []
    for _ in range(args.rounds):
        q, t = run_steps(step, batches, lrs)
        queue.append(q * 1e3 / n)
        total.append(t * 1e3 / n)
    loss = step.last_loss()
    del step
    return statistics.median(total), statistics.median(queue), loss


def parse_shape(s):
    b, src, tgt = (int(x) for x in s.lower().split("x"))
    return b, src, tgt


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/transformer_base.json")
    ap.add_argument("--shapes", nargs="+", type=parse_shape,
                    default=[(8, 16, 16), (32, 32, 32), (64, 64, 64),
                             (128, 64, 64)],
                    help="batch x src_len x tgt_len")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", default="graph_bench.md")
    args = ap.parse_args()
    if not drv.is_available():
        sys.exit("needs CuPy and a CUDA GPU")
    cfg = TransformerConfig.from_json(args.config)
    rows = []
    for shape in args.shapes:
        e_ms, e_q, e_loss = measure(cfg, shape, False, args)
        g_ms, g_q, g_loss = measure(cfg, shape, True, args)
        rel = abs(g_loss - e_loss) / max(abs(e_loss), 1e-8)
        label = "x".join(str(x) for x in shape)
        rows.append([label, f"{e_ms:.2f}", f"{g_ms:.2f}",
                     f"{e_ms / g_ms:.3f}x", f"{e_q:.2f}", f"{g_q:.2f}",
                     f"{e_loss:.5f}", f"{g_loss:.5f}", f"{rel:.1e}"])
        print(f"{label}: eager {e_ms:.2f} ms, graph {g_ms:.2f} ms "
              f"({e_ms / g_ms:.3f}x); queue {e_q:.2f} -> {g_q:.2f} ms; "
              f"loss {e_loss:.5f} / {g_loss:.5f}", flush=True)
    info = drv.device_info(args.device)
    lines = [f"# CUDA Graphs for the TrainStep on {info.name}", "",
             f"`{args.config}`, fp16, max_grad_norm 1.0, median of "
             f"{args.rounds} rounds x {args.steps} steps (wall clock with a "
             "sync at the end of each round). `queue` = host ms to queue one "
             "step. Same seeds and batches in both modes.", ""]
    lines += table(["B x S x T", "eager ms", "graph ms", "speedup",
                    "eager queue ms", "graph queue ms", "eager loss",
                    "graph loss", "loss rel diff"], rows)
    text = "\n".join(lines)
    print(text)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
