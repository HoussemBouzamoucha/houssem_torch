"""CUTLASS GEMMs with fused epilogues (optional; needs nvcc to build).

The kernels live in ffn_epilogue.cu (CUTLASS 2.x device API, sm_75). They
are compiled once with nvcc into a shared library, cached by a hash of the
source, the CUTLASS version and the GPU architecture, and called through
ctypes on the current stream, like cuBLASLt in driver.py:

    from houssem_torch.backends.cuda import cutlass
    cutlass.build()                  # minutes the first time, then cached
    cutlass.ffn_up_relu(h, w_up, bias, a)
    cutlass.ffn_dgrad_relu(g_y, w_down, a, g_u, scale=1 / (1 - p))

CUTLASS (header-only) comes from $CUTLASS_DIR, else a shallow git clone of
CUTLASS_TAG into the cache directory. nvcc comes from $NVCC, $PATH or
/usr/local/cuda/bin. Linux only for now.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from houssem_torch.backends.cuda import driver as drv

CUTLASS_TAG = "v3.5.1"
CUTLASS_URL = "https://github.com/NVIDIA/cutlass.git"
_SOURCE = Path(__file__).with_name("ffn_epilogue.cu")
TILES = {0: "128x128x32", 1: "128x256x32", 2: "256x128x32"}
_VERSION = 2            # ht_cutlass_version() of the current source

_lib = None
_error: str | None = None


def cache_dir() -> Path:
    root = os.environ.get("HT_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "houssem_torch")
    return Path(root)


def find_nvcc() -> str | None:
    for cand in (os.environ.get("NVCC"), shutil.which("nvcc"),
                 "/usr/local/cuda/bin/nvcc"):
        if cand and os.path.exists(cand):
            return cand
    return None


def cutlass_dir() -> Path:
    """CUTLASS headers: $CUTLASS_DIR, else a cached shallow clone."""
    env = os.environ.get("CUTLASS_DIR")
    if env:
        return Path(env)
    path = cache_dir() / f"cutlass-{CUTLASS_TAG}"
    if not (path / "include" / "cutlass" / "cutlass.h").exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--branch", CUTLASS_TAG,
                        CUTLASS_URL, str(path)], check=True)
    return path


def _arch() -> str:
    major, minor = drv.device_info().compute_capability
    return f"sm_{major}{minor}"


def library_path(arch: str | None = None) -> Path:
    arch = arch or _arch()
    h = hashlib.sha256(_SOURCE.read_bytes())
    h.update(f"{CUTLASS_TAG} {arch}".encode())
    return cache_dir() / "cutlass_build" / h.hexdigest()[:16] / "libht_cutlass.so"


def build(arch: str | None = None, verbose: bool = True) -> Path:
    """Compile ffn_epilogue.cu (if not cached) and return the library path."""
    arch = arch or _arch()
    out = library_path(arch)
    if out.exists():
        return out
    nvcc = find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found (set $NVCC or install the CUDA toolkit)")
    inc = cutlass_dir()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.so")
    cmd = [nvcc, "-O3", "-std=c++17", f"-arch={arch}", "--shared",
           "-Xcompiler", "-fPIC,-Wno-deprecated-declarations", "-DNDEBUG",
           "--expt-relaxed-constexpr",
           f"-I{inc / 'include'}", f"-I{inc / 'tools' / 'util' / 'include'}",
           str(_SOURCE), "-o", str(tmp)]
    if verbose:
        print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    tmp.replace(out)
    return out


def load(path: str | os.PathLike | None = None):
    """The ctypes library (from `path`, $HT_CUTLASS_LIB or the build cache)."""
    global _lib, _error
    if _lib is not None:
        return _lib
    import ctypes as c
    path = path or os.environ.get("HT_CUTLASS_LIB") or library_path()
    lib = c.CDLL(str(path))
    vp, i, f = c.c_void_p, c.c_int, c.c_float
    lib.ht_ffn_up_relu.argtypes = [vp, vp, vp, vp, i, i, i, vp, f, i, vp]
    lib.ht_ffn_dgrad_relu.argtypes = [vp, vp, vp, vp, i, i, i, f, i, vp]
    for fn in (lib.ht_ffn_up_relu, lib.ht_ffn_dgrad_relu, lib.ht_cutlass_version):
        fn.restype = i
    if lib.ht_cutlass_version() != _VERSION:
        raise OSError(f"{path} is an old build (version "
                      f"{lib.ht_cutlass_version()}, want {_VERSION})")
    _lib, _error = lib, None
    return lib


def ensure() -> None:
    """Load the library, building it first if it is not cached."""
    if not available():
        build()
        load()


def available() -> bool:
    """True if the library is loaded or can be loaded from the cache."""
    global _error
    if _lib is not None:
        return True
    if not drv.is_available():
        return False
    try:
        if not library_path().exists() and not os.environ.get("HT_CUTLASS_LIB"):
            return False
        load()
        return True
    except OSError as exc:
        _error = str(exc)
        return False


def _check(status, what):
    if status != 0:
        raise RuntimeError(f"CUTLASS {what} failed (status {status})")


def _half2d(b, name):
    if b.dtype != np.float16 or len(b.shape) != 2:
        raise ValueError(f"{name} must be a 2-D fp16 buffer, got {b}")


def _addr(x):
    """A device address argument: a Buffer, an address (drv.ptr) or None."""
    if x is None:
        return None
    return x.ptr if isinstance(x, drv.Buffer) else int(x)


def ffn_up_relu(h, w, bias, out, *, seed=None, p: float = 0.0,
                tile: int = 0) -> None:
    """out (M, N) = dropout_p(relu(h (M, K) · w (K, N) + bias (N,))), fp16.

    seed: device address of a uint32 dropout seed (a Buffer or drv.ptr;
    None reads as 0). The mask is a hash of the seed and each element's
    place in the launch: the backward pass must use out != 0, not
    regenerate it."""
    for b, n in ((h, "h"), (w, "w"), (out, "out")):
        _half2d(b, n)
    M, K = h.shape
    N = w.shape[1]
    if w.shape[0] != K or out.shape != (M, N) or bias.shape != (N,):
        raise ValueError(f"shapes: h {h.shape}, w {w.shape}, bias "
                         f"{bias.shape}, out {out.shape}")
    with drv._Timed("cutlass_up_relu", 2.0 * M * N * K, f"{M}x{N}x{K}"):
        _check(load().ht_ffn_up_relu(h.ptr, w.ptr, bias.ptr, out.ptr, M, N, K,
                                     _addr(seed), float(p), int(tile),
                                     drv._current_stream_ptr()),
               "ffn_up_relu")


def ffn_dgrad_relu(g_y, w_down, a, out, scale: float = 1.0,
                   tile: int = 0) -> None:
    """out (M, N) = (g_y (M, K) · w_downᵀ) ⊙ [a != 0] · scale, with w_down
    (N, K) row-major and a (M, N) the saved FFN activation."""
    for b, n in ((g_y, "g_y"), (w_down, "w_down"), (a, "a"), (out, "out")):
        _half2d(b, n)
    M, K = g_y.shape
    N = w_down.shape[0]
    if w_down.shape[1] != K or out.shape != (M, N) or a.shape != (M, N):
        raise ValueError(f"shapes: g_y {g_y.shape}, w_down {w_down.shape}, "
                         f"a {a.shape}, out {out.shape}")
    with drv._Timed("cutlass_dgrad_relu", 2.0 * M * N * K, f"{M}x{N}x{K}"):
        _check(load().ht_ffn_dgrad_relu(g_y.ptr, w_down.ptr, a.ptr, out.ptr,
                                        M, N, K, float(scale), int(tile),
                                        drv._current_stream_ptr()),
               "ffn_dgrad_relu")


# ---------------------------------------------------------------------------
# Choosing the fastest variant per shape, once per process
# ---------------------------------------------------------------------------

_CHOICES: dict = {}     # key -> chosen name
_TIMES: dict = {}       # key -> {name: us}


def pick(key, candidates: dict, reps: int = 10, rounds: int = 3):
    """The fastest of `candidates` ({name: fn queuing one run}) for `key`,
    timed on the GPU the first time a key is seen (waits), then cached.
    Each round times every candidate once; a candidate's time is its best
    round (clocks drift on the T4, so alternate rather than time in blocks).
    """
    if key in _CHOICES:
        return _CHOICES[key]
    for fn in candidates.values():
        fn()
    drv.synchronize()
    best = {name: float("inf") for name in candidates}
    for _ in range(rounds):
        for name, fn in candidates.items():
            t = drv.Timer()
            t.start()
            for _ in range(reps):
                fn()
            best[name] = min(best[name], t.stop() * 1e3 / reps)
    choice = min(best, key=best.get)
    _CHOICES[key], _TIMES[key] = choice, {k: round(v, 1) for k, v in best.items()}
    return choice


def choices() -> dict:
    """{key: {"chosen": name, "us": {name: us}}} of every pick so far."""
    return {k: {"chosen": c, "us": _TIMES[k]} for k, c in _CHOICES.items()}
