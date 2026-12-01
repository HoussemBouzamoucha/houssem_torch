"""Time the streamed (flash) attention kernels against the whole-sequence
kernels (where those fit) and torch's scaled_dot_product_attention.

Self-attention, fp16, dropout 0.1, a quarter of each sentence padding, the
Q/K/V bias gradients on. The batch keeps B*L ~ TOKENS rows, so every
length does about the same projection work in a real step. Per shape and
causal mode: forward and backward time (median of several runs) of
  whole   attn_fwd / attn_bwd (only where a head fits in shared memory)
  flash   flash_fwd / flash_bwd_q + flash_bwd_kv (split backward: S and P
          recomputed in both kernels, no atomics)
  atomic  flash_fwd / flash_bwd_pre + flash_bwd_atomic + flash_bwd_post
          (FlashAttention-2's one-pass backward, dQ added with atomics)
  torch   F.scaled_dot_product_attention on (B, H, L, DK) tensors with a
          boolean mask (its memory-efficient kernel on the T4); torch gets
          heads already split and no bias add, a slight edge.

The contenders take turns inside every repetition (whole, torch, flash...,
then again), so a GPU that slows down (the T4 drops its clock when hot or at
its power cap) slows all of them alike; "vs torch" is the median of the
per-repetition ratios. Before and after each shape the script prints the SM
clock, temperature, power draw and any active throttle reasons (nvidia-smi).

    python benchmarks/flash_bench.py
    python benchmarks/flash_bench.py --L 128,256 --DK 128
    python benchmarks/flash_bench.py --cfgs "64,4,4,64;32,4,4,32;32,4,2,32"
        (also sweep the flash tile sizes BK,NWF,NWK,BQ)
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from houssem_torch.backends.cuda import driver  # noqa: E402
from houssem_torch.backends.cuda.train_step import (  # noqa: E402
    _ATT_BWD_WARPS, _ATT_QREG, _ATT_WARPS, _SMEM_LIMIT, _SOURCE, _pad16,
    attn_smem, flash_atomic_smem, flash_config, flash_smem)


def driver_time(fn, iters):
    """ms per call of fn, timed with CUDA events on our stream."""
    t = driver.Timer()
    t.start()
    for _ in range(iters):
        fn()
    return t.stop() / iters


class Contender:
    """One implementation at one shape: fwd and bwd callables and how to
    time them. split_bwd: bwd runs forward + backward, so its time minus the
    forward's is the backward (torch autograd)."""

    def __init__(self, name, fwd, bwd, timer=driver_time, split_bwd=False):
        self.name, self.fwd, self.bwd = name, fwd, bwd
        self.timer, self.split_bwd = timer, split_bwd
        self.runs = []                       # (fwd ms, bwd ms) per repetition

    def warm(self):
        for _ in range(3):
            self.fwd()
            self.bwd()

    def measure(self, iters):
        f = self.timer(self.fwd, iters)
        b = self.timer(self.bwd, iters)
        self.runs.append((f, b - f if self.split_bwd else b))

    def median(self):
        r = np.array(self.runs)
        return float(np.median(r[:, 0])), float(np.median(r[:, 1]))

    def sums(self):
        return np.array([f + b for f, b in self.runs])


def run_interleaved(contenders, reps, iters):
    for c in contenders:
        c.warm()
    driver.synchronize()
    for _ in range(reps):
        for c in contenders:
            c.measure(iters)


_REASONS = {0x2: "app-clocks", 0x4: "power-cap", 0x8: "hw-slowdown",
            0x20: "sw-thermal", 0x40: "hw-thermal", 0x80: "power-brake"}


def gpu_state():
    """'1590MHz 62C 68W' plus active throttle reasons, from nvidia-smi
    (empty if it is unavailable)."""
    import subprocess
    for reasons in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                 f"--query-gpu=clocks.sm,temperature.gpu,power.draw,{reasons}"],
                capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        if out.returncode == 0:
            break
    else:
        return ""
    clk, temp, power, mask = (v.strip() for v in out.stdout.strip().split(","))
    try:
        bits = int(mask, 16)
        why = [n for b, n in _REASONS.items() if bits & b]
    except ValueError:
        why = []
    power = f"{float(power):.0f}W" if power.replace(".", "", 1).isdigit() else power
    return f"{clk}MHz {temp}C {power}" + (f" [{','.join(why)}]" if why else "")


def gpu_max_clock():
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                              "--query-gpu=clocks.max.sm"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else "?"
    except (OSError, subprocess.TimeoutExpired):
        return "?"


class Inputs:
    def __init__(self, B, H, L, DK):
        d = H * DK
        rng = np.random.default_rng(0)
        f16 = lambda a: a.astype(np.float16)  # noqa: E731
        self.B, self.H, self.L, self.DK, self.d = B, H, L, DK, d
        self.qkv = driver.from_numpy(f16(rng.standard_normal((B * L, 3 * d))))
        self.bias = driver.from_numpy(f16(rng.standard_normal(3 * d) * 0.1))
        kid = rng.integers(3, 50, (B, L)).astype(np.int32)
        kid[:, L - L // 4:] = 0                     # some trailing padding
        self.kid_np = kid
        self.kid = driver.from_numpy(kid)
        self.dout = driver.from_numpy(f16(rng.standard_normal((B * L, d))))
        self.out = driver.zeros((B * L, d), np.float16)
        self.lse = driver.zeros(2 * B * H * L, np.float32)
        self.D = driver.zeros(B * H * L, np.float32)
        self.gqkv = driver.zeros((B * L, 3 * d), np.float16)
        self.gb = driver.zeros(3 * d)
        self.dqacc = driver.zeros((B * L, d), np.float32)
        ptr = driver.ptr
        self.qkv_args = [ptr(self.qkv, 0), 3 * d, ptr(self.bias, 0),
                         ptr(self.qkv, d), 3 * d, ptr(self.bias, d),
                         ptr(self.qkv, 2 * d), 3 * d, ptr(self.bias, 2 * d)]
        self.alpha = 1.0 / math.sqrt(DK)
        # the kernels read the dropout seed through a pointer (as TrainStep's
        # per-step seed table), so keep it in device memory
        self.seed_buf = driver.from_numpy(np.array([7], np.int32))
        self.seed = ptr(self.seed_buf, 0)


def bench_whole(x, causal, p):
    L, DK, d = x.L, x.DK, x.d
    fwd_smem, bwd_smem, static = attn_smem(L, L, DK)
    if bwd_smem + static > _SMEM_LIMIT:
        return None
    defs = dict(USE_HALF=1, ATT=1, AQ=L, AK=L, AQP=_pad16(L), AKP=_pad16(L),
                DK=DK, CAUSAL=causal, NW=_ATT_WARPS, NWB=_ATT_BWD_WARPS,
                QREG=_ATT_QREG)
    kf = driver.compile_kernel(_SOURCE, "attn_fwd", defs)
    kb = driver.compile_kernel(_SOURCE, "attn_bwd", defs)
    kf.set_max_dynamic_shared(fwd_smem)
    kb.set_max_dynamic_shared(bwd_smem)
    ptr, BH = driver.ptr, x.B * x.H

    def fwd():
        kf(BH, 32 * _ATT_WARPS, *x.qkv_args, x.kid, x.out, d, x.lse, x.H, 0,
           x.seed, p, x.alpha, shared_mem=fwd_smem)

    def bwd():
        kb(BH, 32 * _ATT_BWD_WARPS, *x.qkv_args, x.kid, x.out, d, x.dout, d,
           x.lse, ptr(x.gqkv, 0), 3 * d, ptr(x.gqkv, d), 3 * d,
           ptr(x.gqkv, 2 * d), 3 * d, ptr(x.gb, 0), ptr(x.gb, d),
           ptr(x.gb, 2 * d), x.H, 0, x.seed, p, x.alpha,
           shared_mem=bwd_smem)
    return Contender("whole", fwd, bwd)


def bench_flash(x, causal, p, cfg):
    L, DK, d = x.L, x.DK, x.d
    fwd_smem, kv_smem, static = flash_smem(DK, cfg)
    if max(fwd_smem, kv_smem) + static > _SMEM_LIMIT:
        return None
    defs = dict(USE_HALF=1, ATT=1, FLASH=1, AQ=L, AK=L, AQP=_pad16(L),
                AKP=_pad16(L), DK=DK, CAUSAL=causal, **cfg)
    kf, kq, kkv = (driver.compile_kernel(_SOURCE, n, defs)
                   for n in ("flash_fwd", "flash_bwd_q", "flash_bwd_kv"))
    kf.set_max_dynamic_shared(fwd_smem)
    kq.set_max_dynamic_shared(fwd_smem)
    kkv.set_max_dynamic_shared(kv_smem)
    ptr, BH = driver.ptr, x.B * x.H
    qgrid = (-(-L // (16 * cfg["NWF"])), BH)
    kgrid = (-(-L // (16 * cfg["NWK"])), BH)

    def fwd():
        kf(qgrid, 32 * cfg["NWF"], *x.qkv_args, x.kid, x.out, d, x.lse, x.H, 0,
           x.seed, p, x.alpha, shared_mem=fwd_smem)

    def bwd():
        kq(qgrid, 32 * cfg["NWF"], *x.qkv_args, x.kid, x.out, d, x.dout, d,
           x.lse, ptr(x.gqkv, 0), 3 * d, ptr(x.gb, 0), x.D, x.H, 0,
           x.seed, p, x.alpha, shared_mem=fwd_smem)
        kkv(kgrid, 32 * cfg["NWK"], *x.qkv_args, x.kid, x.dout, d, x.lse, x.D,
            ptr(x.gqkv, d), 3 * d, ptr(x.gqkv, 2 * d), 3 * d,
            ptr(x.gb, d), ptr(x.gb, 2 * d), x.H, 0, x.seed, p, x.alpha,
            shared_mem=kv_smem)
    tag = ",".join(str(cfg[k]) for k in ("BK", "NWF", "NWK", "BQ"))
    return Contender(f"flash[{tag}]", fwd, bwd)


def bench_atomic(x, causal, p, cfg):
    L, DK, d = x.L, x.DK, x.d
    fwd_smem, _, f_static = flash_smem(DK, cfg)
    a_smem, a_static = flash_atomic_smem(DK, cfg)
    if max(fwd_smem + f_static, a_smem + a_static) > _SMEM_LIMIT:
        return None
    defs = dict(USE_HALF=1, ATT=1, FLASH=1, AQ=L, AK=L, AQP=_pad16(L),
                AKP=_pad16(L), DK=DK, CAUSAL=causal, **cfg)
    kf, kpre, ka, kpost = (driver.compile_kernel(_SOURCE, n, defs) for n in (
        "flash_fwd", "flash_bwd_pre", "flash_bwd_atomic", "flash_bwd_post"))
    kf.set_max_dynamic_shared(fwd_smem)
    ka.set_max_dynamic_shared(a_smem)
    ptr, BH, rows = driver.ptr, x.B * x.H, x.B * L
    qgrid = (-(-L // (16 * cfg["NWF"])), BH)
    kgrid = (-(-L // (16 * cfg["NWK"])), BH)

    def fwd():
        kf(qgrid, 32 * cfg["NWF"], *x.qkv_args, x.kid, x.out, d, x.lse, x.H, 0,
           x.seed, p, x.alpha, shared_mem=fwd_smem)

    def bwd():
        kpre(-(-rows * x.H // 4), 128, x.out, d, x.dout, d, x.D, x.dqacc, d,
             x.H, rows)
        ka(kgrid, 32 * cfg["NWK"], *x.qkv_args, x.kid, x.dout, d, x.lse, x.D,
           x.dqacc, d, ptr(x.gqkv, d), 3 * d, ptr(x.gqkv, 2 * d), 3 * d,
           ptr(x.gb, d), ptr(x.gb, 2 * d), x.H, 0, x.seed, p, x.alpha,
           shared_mem=a_smem)
        kpost((-(-rows // 32), -(-d // 256)), 128, x.dqacc, d, ptr(x.gqkv, 0),
              3 * d, ptr(x.gb, 0), rows, d)
    tag = ",".join(str(cfg[k]) for k in ("BK", "NWF", "NWK", "BQ"))
    return Contender(f"atomic[{tag}]", fwd, bwd)


def bench_torch(x, causal, p):
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    B, H, L, DK = x.B, x.H, x.L, x.DK
    g = torch.Generator(device="cuda").manual_seed(0)
    mk = lambda: torch.randn(B, H, L, DK, device="cuda", dtype=torch.float16,  # noqa: E731
                             generator=g).requires_grad_()
    q, k, v = mk(), mk(), mk()
    keep = torch.from_numpy(x.kid_np != 0).cuda()[:, None, None, :]
    if causal:
        keep = keep & torch.ones(L, L, dtype=torch.bool, device="cuda").tril()
    keep = keep.expand(B, 1, L, L)
    dout = torch.randn(B, H, L, DK, device="cuda", dtype=torch.float16)

    def fwd():
        with torch.no_grad():
            F.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=p)

    def fwd_bwd():
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=p)
        torch.autograd.grad(o, (q, k, v), dout)

    def timed(fn, iters):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) / iters
    return Contender("torch", fwd, fwd_bwd, timer=timed, split_bwd=True)


def parse_cfgs(text):
    out = []
    for item in text.split(";"):
        bk, nwf, nwk, bq = (int(v) for v in item.split(","))
        out.append(dict(BK=bk, NWF=nwf, NWK=nwk, BQ=bq))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", default="64,100,128,192,256")
    ap.add_argument("--DK", default="64,128")
    ap.add_argument("--d", type=int, default=512, help="model width (H = d / DK)")
    ap.add_argument("--tokens", type=int, default=4096, help="B = tokens // L")
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--cfgs", default="", help="flash tiles to sweep: "
                    "'BK,NWF,NWK,BQ;...' (default: flash_config(DK))")
    a = ap.parse_args()
    info = driver.device_info()
    print(f"{info.name} (max SM clock {gpu_max_clock()}MHz): d={a.d}, "
          f"B*L~{a.tokens}, p={a.p}; times in us (fwd / bwd / sum), median of "
          f"{a.reps} interleaved repetitions of {a.iters} calls")
    print(f"start: {gpu_state()}")
    fmt = lambda r: "-" if r is None else (  # noqa: E731
        f"{r[0] * 1e3:7.0f} /{r[1] * 1e3:7.0f} /{(r[0] + r[1]) * 1e3:7.0f}")
    for DK in (int(v) for v in a.DK.split(",")):
        H = a.d // DK
        cfgs = parse_cfgs(a.cfgs) if a.cfgs else [flash_config(DK)]
        for L in (int(v) for v in a.L.split(",")):
            B = max(1, a.tokens // L)
            x = Inputs(B, H, L, DK)
            for causal in (0, 1):
                whole = bench_whole(x, causal, a.p)
                tch = bench_torch(x, causal, a.p)
                flashes = [(cfg, bench_flash(x, causal, a.p, cfg)) for cfg in cfgs]
                atomics = [(cfg, bench_atomic(x, causal, a.p, cfg)) for cfg in cfgs]
                runs = [c for c in [whole, tch] + [f for _, f in flashes + atomics] if c]
                before = gpu_state()
                run_interleaved(runs, a.reps, a.iters)
                after = gpu_state()
                print(f"DK={DK:3d} L={L:4d} B={B:3d} H={H} causal={causal} | "
                      f"gpu {before} -> {after}")
                print(f"    whole {fmt(whole and whole.median())}"
                      f" | torch {fmt(tch and tch.median())}")
                for (cfg, f), (_, at) in zip(flashes, atomics):
                    tag = ",".join(str(cfg[k]) for k in ("BK", "NWF", "NWK", "BQ"))
                    for name, c in (("flash ", f), ("atomic", at)):
                        vs = ""
                        if c and tch:
                            ratio = tch.sums() / c.sums()
                            vs = (f"  ({np.median(ratio):.2f}x vs torch, "
                                  f"range {ratio.min():.2f}-{ratio.max():.2f})")
                        if name == "atomic" and c and f:
                            sp = f.sums() / c.sums()
                            vs += f"  [{np.median(sp):.2f}x vs split]"
                        print(f"    {name}[{tag}] {fmt(c and c.median())}{vs}")
    print(f"end: {gpu_state()}")


if __name__ == "__main__":
    main()
