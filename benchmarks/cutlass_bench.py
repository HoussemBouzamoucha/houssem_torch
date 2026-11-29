"""CUTLASS fused FFN epilogues vs cuBLAS + our elementwise kernels (T4).

FFN up-projection (d -> d_ff) at M = batch x length rows:
  forward:  cuBLAS h·W_up then bias_act_fwd   vs  CUTLASS GEMM + bias + ReLU
  backward: cuBLAS g_y·W_downᵀ then act_bwd   vs  CUTLASS GEMM + ReLU/dropout
            mask (from the saved activation) + a cuBLAS ones-vector bias sum
Plain cuBLAS GEMM times are shown too: the multiply alone, the floor any
fused version has to approach. The CUTLASS forward has no dropout yet, so
the baseline is shown with p = 0 and p = 0.1.

Run from the repository root (needs CuPy, a CUDA GPU and nvcc):
    python benchmarks/cutlass_bench.py --rows 1024 2048 4096 8192
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from houssem_torch.backends.cuda import driver as drv  # noqa: E402
from houssem_torch.backends.cuda.train_step import _SOURCE  # noqa: E402
from trainstep_profile import table  # noqa: E402


def timed_us(fn, reps, rounds):
    fn()
    drv.synchronize()
    out = []
    for _ in range(rounds):
        t = drv.Timer()
        t.start()
        for _ in range(reps):
            fn()
        out.append(t.stop() * 1e3 / reps)
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out", default="cutlass_bench.md")
    args = ap.parse_args()
    if not drv.is_available():
        sys.exit("needs CuPy and a CUDA GPU")
    from houssem_torch.backends.cuda import cutlass
    cutlass.build()
    cutlass.load()
    d, dff = args.d_model, args.d_ff
    sms = drv.device_info().multiprocessors
    defs = {"USE_HALF": 1, "ACT": 0, "EVW": 8}
    k_fwd = drv.compile_kernel(_SOURCE, "bias_act_fwd", defs)
    k_bwd = drv.compile_kernel(_SOURCE, "act_bwd", defs)
    rng = np.random.default_rng(0)

    def half(*shape, s=1.0):
        return drv.from_numpy((rng.standard_normal(shape) * s).astype(np.float16))

    w_up, w_down = half(d, dff, s=0.05), half(dff, d, s=0.05)
    bias = half(dff, s=0.1)
    seed = drv.zeros(1, np.int32)
    rows_out, check = [], []
    for M in args.rows:
        h, g_y = half(M, d), half(M, d)
        u, a, g_a = (drv.zeros((M, dff), np.float16) for _ in range(3))
        a_ct, g_ct = (drv.zeros((M, dff), np.float16) for _ in range(2))
        dbias = drv.zeros(dff, np.float32)
        ones = drv.from_numpy(np.ones(M, np.float16))
        rpb = max(1, -(-M // (sms * 2)))
        blocks, threads = -(-M // rpb), dff // 8

        def base_fwd(p):
            drv.gemm(h, w_up, u)
            k_fwd(blocks, threads, u, bias, a, None, M, dff, rpb, seed, p)

        def base_bwd(p):
            drv.gemm(g_y, w_down, g_a, trans_b=True)
            k_bwd(blocks, threads, g_a, u, dbias, M, dff, rpb, seed, p)

        def ct_bwd(tile):
            cutlass.ffn_dgrad_relu(g_y, w_down, a_ct, g_ct, scale=1 / 0.9,
                                   tile=tile)
            drv.gemm(ones.view(1, M), g_ct, dbias.view(1, dff), beta=1.0)

        T = {}
        T["cuBLAS GEMM only, fwd"] = timed_us(lambda: drv.gemm(h, w_up, u),
                                              args.reps, args.rounds)
        for p in (0.0, 0.1):
            T[f"cuBLAS + bias_act_fwd p={p}"] = timed_us(
                lambda: base_fwd(p), args.reps, args.rounds)
        for tile, name in cutlass.TILES.items():
            T[f"CUTLASS up+bias+relu {name}"] = timed_us(
                lambda: cutlass.ffn_up_relu(h, w_up, bias, a_ct, tile=tile),
                args.reps, args.rounds)
        T["cuBLAS GEMM only, dgrad"] = timed_us(
            lambda: drv.gemm(g_y, w_down, g_a, trans_b=True),
            args.reps, args.rounds)
        for p in (0.0, 0.1):
            T[f"cuBLAS + act_bwd p={p}"] = timed_us(
                lambda: base_bwd(p), args.reps, args.rounds)
        for tile, name in cutlass.TILES.items():
            T[f"CUTLASS dgrad+mask {name} + bias sum"] = timed_us(
                lambda: ct_bwd(tile), args.reps, args.rounds)
        for name, us in T.items():
            rows_out.append([M, name, f"{us:.1f}"])
            print(f"M={M} {name}: {us:.1f} us", flush=True)

        # Correctness at this shape: p = 0 baseline vs CUTLASS (tile 0).
        base_fwd(0.0)
        cutlass.ffn_up_relu(h, w_up, bias, a_ct, tile=0)
        ref_a, got_a = a.numpy().astype(np.float32), a_ct.numpy().astype(np.float32)
        drv.gemm(g_y, w_down, g_a, trans_b=True)
        cutlass.ffn_dgrad_relu(g_y, w_down, a_ct, g_ct, scale=1.0, tile=0)
        ref_g = g_a.numpy().astype(np.float32) * (got_a != 0)
        got_g = g_ct.numpy().astype(np.float32)
        err = lambda x, y: float(np.abs(x - y).max() / (np.abs(y).max() + 1e-8))  # noqa: E731
        check.append([M, f"{err(got_a, ref_a):.1e}", f"{err(got_g, ref_g):.1e}"])

    info = drv.device_info()
    lines = [f"# CUTLASS FFN epilogues on {info.name}", "",
             f"d_model {d}, d_ff {dff}, fp16, median of {args.rounds} rounds x "
             f"{args.reps} launches (GPU timer), CUTLASS {cutlass.CUTLASS_TAG}.",
             ""]
    lines += table(["rows", "op", "us"], rows_out)
    lines += ["", "Max error relative to the largest value (CUTLASS vs "
              "cuBLAS + kernel, p = 0):", ""]
    lines += table(["rows", "forward a", "dgrad g_u"], check)
    text = "\n".join(lines)
    print(text)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
