"""The compiled training step: one whole Transformer training step on a GPU.

Built once from a model and a fixed batch shape, then called every step:

    model = Transformer(cfg)                        # CPU model: config + weights
    step = TrainStep(model, batch_size=64, src_len=64, tgt_len=64)
    for src, tgt_in, tgt_out in batches:            # int arrays (B,S), (B,T), (B,T)
        step(src, tgt_in, tgt_out, lr=schedule(i))  # forward, backward, AdamW
    print(step.last_loss())
    model.load_state_dict(step.state_dict())        # weights back on the CPU

Everything is decided at startup ("specialize at startup"):
  * Memory: every buffer is allocated once. All parameters live in one
    flat fp32 buffer (master weights) plus a flat working copy in the
    compute precision; gradients and AdamW moments are flat fp32 buffers
    too, so zeroing, the gradient norm and the optimizer are one launch each.
  * Kernels: compiled with the run's sizes baked in (d_model, sequence
    lengths, activation, causal or not).
  * Order: a fixed sequence of cuBLAS multiplies and our fused kernels.
    Backward is written per layer from the formulas in ops/grads.py.

Fused kernels (see kernels.cu): embedding + LayerNorm; residual + dropout +
LayerNorm (forward) and LayerNorm backward + residual + the previous
dropout (backward); bias + activation + dropout; masked softmax + dropout;
cross-entropy forward + backward in one pass; gradient norm, loss scaling,
clipping and AdamW. Dropout masks are regenerated in backward from a hash,
never stored.

Mixed precision (precision="fp16"): activations and working weights in
fp16, all statistics and gradient accumulation in fp32, fp32 master
weights, dynamic loss scaling decided on the GPU (no host sync per step).

Matches houssem_torch's CPU Transformer (pre-norm) exactly up to float
rounding: same loss, same gradients, same AdamW update. Dropout uses the
GPU's own random masks, so with dropout > 0 individual steps differ from
the CPU while following the same distribution.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import math
import os
from pathlib import Path

import numpy as np

from houssem_torch.backends.cuda import driver as drv
from houssem_torch.models.transformer import (Transformer,
                                              sinusoidal_position_encoding)

_SOURCE = Path(__file__).with_name("kernels.cu").read_text(encoding="utf-8")
_THREADS = 256
# cuBLASLt ways to run the FFN backward (TrainStep(fused_epilogues=...)).
FFN_EPILOGUES = ("drelu_bgrad", "drelu_wgrad")
_ALIGN = 64          # parameter offsets, in elements (128 B in fp16)
_LN_EPS = 1e-5       # houssem_torch.nn.LayerNorm default
_ATT_WARPS = 4       # warps per fused-attention forward block
_ATT_BWD_WARPS = 16  # warps per fused-attention backward block (T4: 16 > 8 > 4)
_ATT_QREG = 0        # 1: forward reads Q into registers (less smem; T4: ~5 us slower)
_SMEM_LIMIT = 65536  # dynamic + static shared memory per block on sm_75
_CE_THREADS = 512    # register-resident cross-entropy block size
_N_SCALARS = 11      # device scalars, see kernels.cu ("Optimizer"); [10] = lr


def _vec_width(n, half, limit=None):
    """Widest vector (16 bytes max) whose element count divides n."""
    for w in ((8, 4, 2, 1) if half else (4, 2, 1)):
        if n % w == 0 and (limit is None or w <= limit):
            return w
    return 1


def _pad16(n):
    return -(-n // 16) * 16


def attn_smem(lq, lk, dk, qreg=_ATT_QREG):
    """(forward, backward) dynamic shared bytes of the fused attention
    kernels, and the backward's static shared bytes."""
    qp, kp = _pad16(lq), _pad16(lk)
    lds, ldp = dk + 8, kp + 8
    fwd = 2 * ((0 if qreg else qp) + 2 * kp) * lds
    bwd = 2 * ((2 * qp + 2 * kp) * lds + 2 * qp * ldp)
    static = 4 * kp + 4 * qp + 12 * dk
    return fwd, bwd, static


def flash_config(dk):
    """Tile sizes of the streamed (flash) attention kernels for head size
    dk: BK keys per tile and NWF warps per block (forward, dQ), NWK warps
    (16 keys each) per block and BQ queries per tile (dK / dV).
    HT_FLASH_CFG="BK,NWF,NWK,BQ" overrides them (tuning runs).
    32,4,4,32 is the fastest tiling measured for head sizes 64 and 128
    (T4, benchmarks/flash_bench.py, 2026-12-01: 15-28% faster than
    64,4,4,64 at d_k 64)."""
    env = os.environ.get("HT_FLASH_CFG")
    if env:
        bk, nwf, nwk, bq = (int(x) for x in env.split(","))
    else:
        bk, nwf, nwk, bq = 32, 4, 4, 32
    return dict(BK=bk, NWF=nwf, NWK=nwk, BQ=bq)


def flash_smem(dk, cfg):
    """(forward / dQ, dK dV) dynamic shared bytes of the flash kernels, and
    the largest static shared bytes among them."""
    lds = dk + 8
    fwd = 2 * 2 * cfg["BK"] * lds
    kv = 2 * (2 * 16 * cfg["NWK"] + 2 * cfg["BQ"]) * lds
    static = max(4 * cfg["BK"] + 64 * cfg["NWF"] + 4 * dk,
                 64 * cfg["NWK"] + 12 * cfg["BQ"] + 8 * dk)
    return fwd, kv, static


def flash_atomic_smem(dk, cfg):
    """(dynamic, static) shared bytes of flash_bwd_atomic: flash_bwd_kv's
    tiles plus the block's dS^T of one query tile."""
    _, kv, _ = flash_smem(dk, cfg)
    dyn = kv + 2 * 16 * cfg["NWK"] * (cfg["BQ"] + 8)
    static = 64 * cfg["NWK"] + 12 * cfg["BQ"] + 8 * dk
    return dyn, static


def attention_path(lq, lk, dk, half=True, fused_attention=True):
    """Which attention kernels a (queries, keys) shape with head size dk
    runs on: "whole" (fused, the whole sequence in shared memory), "flash"
    (fused, streamed key tiles, any length), or None (the unfused cuBLAS +
    softmax path, which stores L x L probabilities). The fused kernels need
    fp16 and dk a power of two from 8 to 256; flash also dk divisible by 16
    and its tiles in shared memory (dk <= 128)."""
    if not (fused_attention and half and dk % 8 == 0
            and dk // 8 <= 32 and (dk // 8) & (dk // 8 - 1) == 0):
        return None
    _, bwd, static = attn_smem(lq, lk, dk)
    if fused_attention != "flash" and bwd + static <= _SMEM_LIMIT:
        return "whole"
    if dk % 16:
        return None
    f_fwd, f_kv, f_static = flash_smem(dk, flash_config(dk))
    if max(f_fwd, f_kv) + f_static > _SMEM_LIMIT:
        return None
    return "flash"


def ce_register_resident(vocab_size, half=True):
    """True if the cross-entropy runs as the register-resident one-pass
    kernel (a logits row fits in one block's registers, up to ~32k classes),
    False for the generic kernel."""
    vw = _vec_width(vocab_size, half)
    return -(-vocab_size // (_CE_THREADS * vw)) * vw <= 64


def ffn_vec_width(d_ff, half=True):
    """Elements per thread access in the FFN kernels; d_ff // it must be at
    most 1024 (one block per row)."""
    return _vec_width(d_ff, half)


@dataclass
class _AttnKernels:
    """Fused attention kernels of one (queries, keys, causal) shape.
    kind "whole": attn_fwd / attn_bwd hold the whole sequence in shared
    memory (one block per batch·head). kind "flash": flash_fwd and
    flash_bwd_q / flash_bwd_kv stream tiles (grid over query or key blocks)."""
    kind: str
    fwd: object
    bwd: object                 # attn_bwd, or flash_bwd_q
    fwd_smem: int
    bwd_smem: int
    bwd_kv: object = None       # flash_bwd_kv
    kv_smem: int = 0
    cfg: dict = field(default_factory=dict)


class _Staging:
    """Two pinned host slots for small per-step uploads, used alternately.

    An upload from pinned memory is queued behind the previous step without
    the host waiting for the GPU (from pageable memory CUDA would wait), so
    the next step's launches overlap the current step. A slot is refilled
    only after the GPU has consumed its last upload.

        arrays = staging.acquire()     # host arrays of this slot
        ... fill them, queue copy_from_async uploads ...
        staging.release()              # marks the slot busy until copied
    """

    def __init__(self, specs):
        self._slots = [tuple(drv.pinned_empty(shape, dtype) for shape, dtype
                             in specs) for _ in range(2)]
        self._done = [drv.Event(), drv.Event()]
        self._used = [False, False]
        self._next = 0
        self._cur = 0

    def acquire(self):
        slot = self._cur = self._next
        self._next ^= 1
        if self._used[slot]:
            self._done[slot].synchronize()
        return self._slots[slot]

    def release(self):
        self._done[self._cur].record()
        self._used[self._cur] = True


@dataclass
class _Sub:
    """One residual sublayer: x = x + dropout(f(LayerNorm(x)) + bias)."""
    kind: str               # "self", "cross" or "ffn"
    prefix: str             # parameter prefix, e.g. "decoder.1.cross_attn"
    norm: str               # its LayerNorm, e.g. "decoder.1.norm_cross"
    causal: bool = False
    out_bias: str | None = None
    bufs: dict = field(default_factory=dict)   # saved activations


@dataclass
class _Stack:
    name: str               # "enc" or "dec"
    L: int                  # sequence length
    M: int                  # rows = batch · L
    ids: drv.Buffer         # (B, L) int32 token ids
    subs: list
    final: str              # final LayerNorm
    x: list = field(default_factory=list)      # residual stream per site
    h: list = field(default_factory=list)      # LayerNorm outputs per site
    mean: list = field(default_factory=list)
    rstd: list = field(default_factory=list)


class TrainStep:
    """One compiled forward + backward + AdamW step for a fixed batch shape.

    model:        houssem_torch Transformer (pre-norm) giving config and the
                  starting weights.
    batch_size, src_len, tgt_len: the fixed batch shape (pad batches to it).
    precision:    "fp16" (mixed precision, fp32 master weights) or "fp32".
    betas, eps, weight_decay: AdamW, same meaning and defaults as
                  houssem_torch.optim.AdamW.
    max_grad_norm: clip the global gradient norm (None: no clipping), like
                  houssem_torch.nn.clip_grad_norm.
    seed:         dropout randomness.
    init_scale, growth_interval: dynamic loss scaling (fp16 only).
    fused_attention: use the fused tensor-core attention kernels (fp16,
                  d_k a power of two from 8 to 256): the whole-sequence
                  kernels where a head fits in shared memory (up to ~64
                  tokens at d_k 64), the streamed flash kernels elsewhere
                  (d_k divisible by 16, any length). "flash": the
                  streamed kernels everywhere. False: the unfused path.
    tune_gemms:   at startup, time every cuBLAS algorithm for each of this
                  step's matrix multiply shapes and keep the fastest (one
                  extra forward + backward; choices are shared process-wide).
                  Off by default: on the T4, cuBLAS's default was already
                  the fastest for 16 of 18 shapes (2026-11-26).
    cuda_graphs:  record each kind of call (a fresh or an accumulating
                  forward + backward, the optimizer update) as a CUDA graph
                  the second time it runs and replay it afterwards: one
                  launch instead of hundreds. None: on if the environment
                  variable HT_CUDA_GRAPH is "1". Per-step values (dropout
                  seeds, the loss normaliser, the learning rate) are read by
                  the kernels from device memory in both modes, so a graph
                  step computes the same as an eager one. Evaluation and
                  `train=False` calls always run eagerly.
    cutlass_ffn:  FFN up-projection through CUTLASS GEMMs with fused
                  epilogues (fp16, ReLU only; builds the library with nvcc
                  the first time, see backends/cuda/cutlass). Forward:
                  bias + ReLU + dropout in the multiply, and no
                  pre-activation is stored. Backward: the ReLU derivative
                  and dropout mask come from the saved activation (a != 0),
                  through CUTLASS or cuBLAS + a mask kernel, whichever is
                  faster for the shape (timed at startup, like the tile).
                  Dropout masks differ from the eager kernels' (same
                  distribution). None: on if HT_CUTLASS_FFN is "1".

    `with_shape` builds another step for a different batch shape that
    trains the same parameters (see `BucketedTrainStep`).
    """

    def __init__(self, model: Transformer, batch_size: int, src_len: int,
                 tgt_len: int, *, precision: str = "fp16",
                 betas=(0.9, 0.98), eps: float = 1e-9,
                 weight_decay: float = 0.01, max_grad_norm: float | None = None,
                 seed: int = 0, init_scale: float = 2.0 ** 16,
                 growth_interval: int = 2000, device: int = 0,
                 fused_attention: bool | str = True, tune_gemms: bool = False,
                 fused_epilogues: bool | str = False,
                 cuda_graphs: bool | None = None,
                 cutlass_ffn: bool | None = None,
                 _shared: TrainStep | None = None,
                 _arena: drv.Arena | None = None):
        if not drv.is_available():
            raise RuntimeError(f"TrainStep needs a CUDA GPU and CuPy: "
                               f"{drv.unavailable_reason()}")
        if precision not in ("fp16", "fp32"):
            raise ValueError(f"precision must be 'fp16' or 'fp32', got {precision!r}")
        cfg = model.cfg
        if cfg.norm_position != "pre":
            raise NotImplementedError("the GPU step supports norm_position='pre' "
                                      "only (post-norm is not written yet)")
        if cfg.d_model % 32:
            raise ValueError("the GPU step needs d_model divisible by 32")
        if max(src_len, tgt_len) > cfg.max_len:
            raise ValueError(f"sequence length exceeds max_len {cfg.max_len}")
        drv.set_device(device)
        if cuda_graphs is None:
            cuda_graphs = os.environ.get("HT_CUDA_GRAPH", "") == "1"
        cuda_graphs = bool(cuda_graphs)
        if cutlass_ffn is None:
            cutlass_ffn = os.environ.get("HT_CUTLASS_FFN", "") == "1"
        cutlass_ffn = bool(cutlass_ffn)
        if cutlass_ffn:
            if precision != "fp16" or cfg.activation != "relu":
                raise ValueError("cutlass_ffn needs precision='fp16' and "
                                 "activation='relu'")
            if cfg.d_ff % 8 or cfg.d_model % 8:
                raise ValueError("cutlass_ffn needs d_model and d_ff "
                                 "divisible by 8")
            if fused_epilogues:
                raise ValueError("cutlass_ffn and fused_epilogues both "
                                 "replace the FFN backward: pick one")
        self._model = model
        self._options = dict(precision=precision, betas=betas, eps=eps,
                             weight_decay=weight_decay,
                             max_grad_norm=max_grad_norm, seed=seed,
                             init_scale=init_scale,
                             growth_interval=growth_interval, device=device,
                             fused_attention=fused_attention,
                             tune_gemms=tune_gemms,
                             fused_epilogues=fused_epilogues,
                             cuda_graphs=cuda_graphs,
                             cutlass_ffn=cutlass_ffn)
        self.cuda_graphs = cuda_graphs
        self.cutlass_ffn = cutlass_ffn
        self._ct = None
        if cutlass_ffn:
            from houssem_torch.backends.cuda import cutlass as ct
            ct.ensure()
            self._ct = ct
        self._graphs: dict = {}       # call kind -> drv.Graph
        self._ran: set = set()        # call kinds that ran once eagerly
        self.cfg = cfg
        self.B, self.S, self.T = batch_size, src_len, tgt_len
        self.precision = precision
        self.half = precision == "fp16"
        self.dtype = np.float16 if self.half else np.float32
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.adam_eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = max_grad_norm
        self.growth_interval = growth_interval
        if fused_attention not in (True, False, "flash"):
            raise ValueError("fused_attention must be True, False or 'flash'")
        self.fused_attention = fused_attention
        if fused_epilogues is True:
            fused_epilogues = "drelu_wgrad"
        if fused_epilogues not in (False, None) + FFN_EPILOGUES:
            raise ValueError(f"fused_epilogues must be False or one of "
                             f"{FFN_EPILOGUES}, got {fused_epilogues!r}")
        self.fused_epilogues = fused_epilogues or None
        self._training = False
        self.d = cfg.d_model
        self.H = cfg.n_heads
        self.dk = cfg.d_model // cfg.n_heads
        self.emb_scale = float(np.sqrt(cfg.d_model))
        self._rng = np.random.default_rng(seed)
        self._bufs: dict = {}
        self._arena = _arena    # where activation buffers come from (None: own)
        info = drv.device_info(device)
        self._sms = info.multiprocessors

        if _shared is None:
            self._build_parameters(model)
            # Graph capture needs a stream other than the legacy default
            # one. A blocking stream still orders against the default
            # stream, so reading results from anywhere stays correct.
            self._stream = drv.Stream(non_blocking=False) if cuda_graphs else None
            if cuda_graphs:
                drv.use_direct_gemms()
        else:
            self._share_parameters(_shared)
            if cuda_graphs and self._stream is None:
                raise ValueError("with_shape: cuda_graphs must match the "
                                 "step it shares parameters with")
        self._compile()
        self._build_plan()
        if self.lt_ffn:
            self.lt_ffn = self._probe_lt_ffn(self.lt_ffn)
        self.cutlass_plan: dict = {}    # stack -> (forward tile, backward way)
        if self.cutlass_ffn:
            self._plan_cutlass()

        if _shared is None:
            self.scalars = drv.zeros(_N_SCALARS, np.float32)
            s = np.zeros(_N_SCALARS, np.float32)
            s[0] = init_scale if self.half else 1.0
            self.scalars.copy_from(s)
        else:
            self.scalars = _shared.scalars
        # The learning rate reaches the AdamW kernel through scalars[10],
        # uploaded from one of two pinned slots before each update.
        self._lr_stage = _Staging([((1,), np.float32)])
        self._count = 1
        self._dp = None               # distributed.Context (data_parallel)
        if tune_gemms:
            self._warm_up(tune=True)

    def with_shape(self, batch_size: int, src_len: int, tgt_len: int,
                   _arena: drv.Arena | None = None) -> "TrainStep":
        """A step for another batch shape that trains the same parameters.

        It shares this step's weights, gradients, AdamW moments, loss scale
        and dropout random stream, and has its own kernels and activation
        buffers. Steps may be mixed freely, one call after another: they
        queue on the same GPU stream. Build all shapes before training.
        """
        return TrainStep(self._model, batch_size, src_len, tgt_len,
                         **self._options, _shared=self, _arena=_arena)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _build_parameters(self, model):
        self.names, self.shapes, self.offsets = [], {}, {}
        n = 0
        for name, p in model.named_parameters():
            self.names.append(name)
            self.shapes[name] = p.shape
            self.offsets[name] = n
            n += -(-int(np.prod(p.shape)) // _ALIGN) * _ALIGN
        self.n_params = n
        host = np.zeros(n, np.float32)
        for name, p in model.named_parameters():
            o = self.offsets[name]
            host[o:o + p.numpy().size] = p.numpy().reshape(-1)
        self.master = drv.from_numpy(host)
        self.work = drv.from_numpy(host, self.dtype) if self.half else self.master
        self.grad = drv.zeros(n, np.float32)
        self.m = drv.zeros(n, np.float32)
        self.v = drv.zeros(n, np.float32)
        self.W = {k: self._param_view(self.work, k) for k in self.names}
        self.G = {k: self._param_view(self.grad, k) for k in self.names}

    def _share_parameters(self, other):
        for k in ("names", "shapes", "offsets", "n_params", "master", "work",
                  "grad", "m", "v", "W", "G", "_rng", "_stream"):
            setattr(self, k, getattr(other, k))

    def _act(self, shape, dtype=None):
        """A new activation buffer (zeroed), from the arena if there is one."""
        dtype = self.dtype if dtype is None else dtype
        if self._arena is not None:
            return self._arena.take(shape, dtype)
        return drv.zeros(shape, dtype)

    def _warm_up(self, tune=False):
        """One forward + backward on a random batch: allocates every buffer
        the step uses (and tunes cuBLAS algorithms if asked). Leaves the
        gradients zero and the dropout stream untouched."""
        cfg = self.cfg
        rng = np.random.default_rng(0)

        def ids(L):
            a = rng.integers(0, cfg.vocab_size, (self.B, L))
            a[a == cfg.pad_id] = (cfg.pad_id + 1) % cfg.vocab_size
            return a

        state = self._rng.bit_generator.state
        if tune:
            with drv.gemm_tuning():
                self.forward_backward(ids(self.S), ids(self.T), ids(self.T))
        else:
            self.forward_backward(ids(self.S), ids(self.T), ids(self.T))
        self._rng.bit_generator.state = state
        self.grad.fill_(0)
        self.k_reset(1, 1, self.scalars)
        drv.synchronize()

    def _param_view(self, flat, name):
        o, shape = self.offsets[name], self.shapes[name]
        return flat[o:o + int(np.prod(shape))].view(*shape)

    def _kernel(self, name, **defines):
        return drv.compile_kernel(_SOURCE, name,
                                  {"USE_HALF": int(self.half), **defines})

    def _compile(self):
        cfg, d, half = self.cfg, self.d, self.half
        self.ln_warps = max(1, min(8, 6144 // d))
        vw = _vec_width(d // 32, half)
        evw = ffn_vec_width(cfg.d_ff, half)
        if cfg.d_ff // evw > 1024:
            raise ValueError(f"d_ff {cfg.d_ff} too wide for the FFN kernels")
        act = {"relu": 0, "gelu": 1}[cfg.activation]
        self.k_embed_ln = self._kernel("add_ln_fwd", D=d, VW=vw, MODE=0)
        self.k_res_ln = self._kernel("add_ln_fwd", D=d, VW=vw, MODE=1)
        self.k_ln_bwd = self._kernel("ln_bwd", D=d, VW=vw, LN_WARPS=self.ln_warps)
        self.k_embed_bwd = self._kernel("embed_bwd")
        self.evw = evw
        self.k_bias_act = self._kernel("bias_act_fwd", ACT=act, EVW=evw)
        self.k_act_bwd = self._kernel("act_bwd", ACT=act, EVW=evw)
        if self.cutlass_ffn:
            self.k_mask_bwd = self._kernel("relu_mask_bwd", ACT=act, EVW=evw)
        # FFN backward through cuBLASLt (ReLU gradient, dropout mask and bias
        # gradient fused into the g_y·W_downᵀ multiply): fp16 ReLU only.
        ok = (half and act == 0 and evw == 8 and cfg.d_ff % 128 == 0
              and self.fused_epilogues is not None and drv.lt_available())
        self.lt_ffn = self.fused_epilogues if ok else None
        if self.lt_ffn:
            self.k_add_f32 = self._kernel("add_into_f32", ACT=act, EVW=evw)
            self.k_acc_f32 = self._kernel("acc_f32", ACT=act, EVW=evw)
        self.k_split = self._kernel("split_heads")
        self.k_merge = self._kernel("merge_heads")
        # Attention: fused kernels per (queries, keys, causal) where they fit,
        # the unfused path (cuBLAS + softmax kernels) elsewhere.
        self.k_softmax, self.k_softmax_bwd, self.k_attn = {}, {}, {}
        for lq, lk, causal in {(self.S, self.S, 0), (self.T, self.T, 1),
                               (self.T, self.S, 0)}:
            kind = self._fused_attention_plan(lq, lk)
            base = dict(ATT=1, AQ=lq, AK=lk, AQP=_pad16(lq), AKP=_pad16(lk),
                        DK=self.dk, CAUSAL=causal)
            if kind == "whole":
                fwd_smem, bwd_smem, _ = attn_smem(lq, lk, self.dk)
                defs = dict(base, NW=_ATT_WARPS, NWB=_ATT_BWD_WARPS, QREG=_ATT_QREG)
                kf = self._kernel("attn_fwd", **defs)
                kb = self._kernel("attn_bwd", **defs)
                kf.set_max_dynamic_shared(fwd_smem)
                kb.set_max_dynamic_shared(bwd_smem)
                self.k_attn[lq, lk, causal] = _AttnKernels(
                    "whole", kf, kb, fwd_smem, bwd_smem)
            elif kind == "flash":
                fcfg = flash_config(self.dk)
                fwd_smem, kv_smem, _ = flash_smem(self.dk, fcfg)
                defs = dict(base, FLASH=1, **fcfg)
                kf = self._kernel("flash_fwd", **defs)
                kq = self._kernel("flash_bwd_q", **defs)
                kkv = self._kernel("flash_bwd_kv", **defs)
                kf.set_max_dynamic_shared(fwd_smem)
                kq.set_max_dynamic_shared(fwd_smem)
                kkv.set_max_dynamic_shared(kv_smem)
                self.k_attn[lq, lk, causal] = _AttnKernels(
                    "flash", kf, kq, fwd_smem, fwd_smem, kkv, kv_smem, fcfg)
            else:
                self.k_softmax[lk, causal] = self._kernel(
                    "softmax_fwd", LK=lk, CAUSAL=causal)
                self.k_softmax_bwd[lk, causal] = self._kernel(
                    "softmax_bwd", LK=lk, CAUSAL=causal)
        V = cfg.vocab_size
        ce_vw = _vec_width(V, half)
        if ce_register_resident(V, half):
            self.k_ce_reg = self._kernel("cross_entropy_reg", CE_V=V,
                                         CE_T=_CE_THREADS, CE_VW=ce_vw)
        else:
            self.k_ce_reg = None
        self.k_ce = self._kernel("cross_entropy")
        self.k_reset = self._kernel("reset_scalars")
        self.k_sumsq = self._kernel("sum_squares")
        self.k_sum_partials = self._kernel("sum_partials")
        self.k_prepare = self._kernel("step_prepare")
        self.k_adamw = self._kernel("adamw")

    def _fused_attention_plan(self, lq, lk):
        """See `attention_path`."""
        return attention_path(lq, lk, self.dk, self.half, self.fused_attention)

    def _attn(self, sub, st):
        """Fused kernels for this attention sublayer, or None."""
        if sub.kind not in ("self", "cross"):
            return None
        lk = self.S if sub.kind == "cross" else st.L
        return self.k_attn.get((st.L, lk, int(sub.causal)))

    def _buf(self, key, shape, dtype=None):
        """A buffer allocated on first use and reused every step."""
        dtype = self.dtype if dtype is None else dtype
        full = (key, tuple(shape), np.dtype(dtype).name)
        b = self._bufs.get(full)
        if b is None:
            b = self._bufs[full] = self._act(shape, dtype)
        return b

    def _build_plan(self):
        cfg, B, d = self.cfg, self.B, self.d
        bias = cfg.attention_bias
        self.src_ids = drv.zeros((B, self.S), np.int32)
        self.tgt_in_ids = drv.zeros((B, self.T), np.int32)
        self.tgt_out_ids = drv.zeros((B, self.T), np.int32)
        self.pe = drv.from_numpy(sinusoidal_position_encoding(cfg.max_len, d))
        ones = np.ones(B * max(self.S, self.T), self.dtype)
        self.ones = drv.from_numpy(ones)

        enc_subs, dec_subs = [], []
        for i in range(cfg.n_encoder_layers):
            p = f"encoder.{i}"
            enc_subs.append(_Sub("self", f"{p}.self_attn", f"{p}.norm_attn",
                                 out_bias=f"{p}.self_attn.w_o.bias" if bias else None))
            enc_subs.append(_Sub("ffn", f"{p}.ffn", f"{p}.norm_ffn",
                                 out_bias=f"{p}.ffn.down.bias"))
        for i in range(cfg.n_decoder_layers):
            p = f"decoder.{i}"
            dec_subs.append(_Sub("self", f"{p}.self_attn", f"{p}.norm_self",
                                 causal=True,
                                 out_bias=f"{p}.self_attn.w_o.bias" if bias else None))
            dec_subs.append(_Sub("cross", f"{p}.cross_attn", f"{p}.norm_cross",
                                 out_bias=f"{p}.cross_attn.w_o.bias" if bias else None))
            dec_subs.append(_Sub("ffn", f"{p}.ffn", f"{p}.norm_ffn",
                                 out_bias=f"{p}.ffn.down.bias"))
        self.enc = _Stack("enc", self.S, B * self.S, self.src_ids, enc_subs,
                          "encoder_norm")
        self.dec = _Stack("dec", self.T, B * self.T, self.tgt_in_ids, dec_subs,
                          "decoder_norm")

        # Dropout sites, each with a fresh seed every step.
        self._n_seeds = 0

        def slot():
            self._n_seeds += 1
            return self._n_seeds - 1

        for st in (self.enc, self.dec):
            st.emb_seed = slot()
            for sub in st.subs:
                sub.res_seed, sub.inner_seed = slot(), slot()
            # Saved activations: one residual-stream site per LayerNorm.
            for _ in range(len(st.subs) + 1):
                st.x.append(self._act((st.M, d)))
                st.h.append(self._act((st.M, d)))
                st.mean.append(self._act(st.M, np.float32))
                st.rstd.append(self._act(st.M, np.float32))
            for sub in st.subs:
                self._alloc_sub(st, sub)
        self.logits = self._act((self.dec.M, cfg.vocab_size))
        # Per-batch values the kernels read from device memory (so a
        # recorded graph picks up new ones): one dropout seed per site,
        # then 1 / target tokens as fp32 bits. Uploaded with the ids.
        self.step_vals = drv.zeros(self._n_seeds + 1, np.int32)
        self._stage = _Staging([(b.shape, np.int32) for b in
                                (self.src_ids, self.tgt_in_ids,
                                 self.tgt_out_ids, self.step_vals)])

    def _alloc_sub(self, st, sub):
        B, H, dk, d = self.B, self.H, self.dk, self.d
        BH, L = B * H, st.L
        z = lambda *shape: self._act(shape)  # noqa: E731
        if self._attn(sub, st) is not None:
            # fused: keep the raw projections, the context and one
            # log-sum-exp per query row; nothing of size L x L.
            if sub.kind == "self":
                sub.bufs.update(qkv=z(st.M, 3 * d))
            else:
                sub.bufs.update(q=z(st.M, d), kv=z(self.B * self.S, 2 * d))
            sub.bufs.update(ctx=z(st.M, d),
                            lse=self._act(2 * B * H * L, np.float32))
        elif sub.kind == "self":
            sub.bufs.update(heads=z(3, BH, L, dk), P=z(BH, L, L), Pd=z(BH, L, L),
                            ctx=z(st.M, d))
        elif sub.kind == "cross":
            S = self.S
            sub.bufs.update(qh=z(1, BH, L, dk), kvh=z(2, BH, S, dk),
                            P=z(BH, L, S), Pd=z(BH, L, S), ctx=z(st.M, d))
        else:
            dff = self.cfg.d_ff
            if self.cutlass_ffn:      # ReLU backward reads a: no u needed
                sub.bufs.update(a=z(st.M, dff))
            else:
                sub.bufs.update(u=z(st.M, dff), a=z(st.M, dff))
            if self.lt_ffn:
                sub.bufs["mask"] = self._act(st.M * dff // 32, np.int32)

    def _plan_cutlass(self):
        """Per stack shape, time the CUTLASS forward tiles and the backward
        ways (CUTLASS tiles, or cuBLAS + relu_mask_bwd) and keep the
        fastest (choices are shared process-wide per multiply shape). The
        gradient buffers are scratch here, so zero them afterwards."""
        ct, W = self._ct, self.W
        d, dff = self.d, self.cfg.d_ff
        p = float(self.cfg.ffn_dropout_rate)
        for st in (self.enc, self.dec):
            sub = next((s for s in st.subs if s.kind == "ffn"), None)
            if sub is None:
                continue
            M, pre, a = st.M, sub.prefix, sub.bufs["a"]
            h, g_y = st.h[0], st.h[1]
            seed = self._seed(sub.inner_seed)
            w_up, b_up = W[f"{pre}.up.weight"], W[f"{pre}.up.bias"]

            def fwd(tile):
                ct.ffn_up_relu(h, w_up, b_up, a, seed=seed, p=p, tile=tile)
            tile = ct.pick(("up_relu", M, dff, d),
                           {t: (lambda t=t: fwd(t)) for t in ct.TILES})
            fwd(tile)                      # a realistic mask for the backward
            g_a = self._buf(f"{st.name}.ga", (M, dff))
            ways = {"cublas": lambda: self._ffn_bwd_ct(st, sub, g_y, g_a,
                                                       "cublas", p)}
            for t in ct.TILES:
                ways[t] = lambda t=t: self._ffn_bwd_ct(st, sub, g_y, g_a, t, p)
            how = ct.pick(("dgrad_relu", M, dff, d), ways)
            self.cutlass_plan[st.name] = (tile, how)
        drv.synchronize()
        self.grad.fill_(0.0)

    def _ffn_bwd_ct(self, st, sub, g_y, g_a, how, p):
        """g_a = (g_y·W_downᵀ) ⊙ [a != 0] / (1-p), and the up-projection's
        bias gradient, the CUTLASS-forward way (`how`: a CUTLASS tile or
        "cublas")."""
        W, G, M, pre = self.W, self.G, st.M, sub.prefix
        a, scale = sub.bufs["a"], 1.0 / (1.0 - p)
        w_down, g_bias = W[f"{pre}.down.weight"], G[f"{pre}.up.bias"]
        if how == "cublas":
            drv.gemm(g_y, w_down, g_a, trans_b=True)
            blocks, threads, rpb = self._ffn_grid(M, self.cfg.d_ff)
            self.k_mask_bwd(blocks, threads, g_a, a, g_bias, M, self.cfg.d_ff,
                            rpb, scale)
        else:
            self._ct.ffn_dgrad_relu(g_y, w_down, a, g_a, scale=scale, tile=how)
            self._colsum(g_a, g_bias, M)

    def _probe_lt_ffn(self, mode):
        """Plan (and time) the fused FFN-backward multiplies once per stack
        shape; None (plain kernels) if cuBLASLt refuses them. The gradient
        buffers are used as scratch, so zero them afterwards."""
        self._p_ffn = 0.0
        try:
            for st in (self.enc, self.dec):
                sub = next(s for s in st.subs if s.kind == "ffn")
                self._ffn_bwd_lt(st, sub, st.x[0], st.h[0], mode)
            drv.synchronize()
            self.grad.fill_(0.0)
            return mode
        except (RuntimeError, StopIteration) as exc:
            import warnings
            warnings.warn(f"fused FFN epilogue disabled: {exc}")
            self.grad.fill_(0.0)
            return None

    def _ffn_bwd_lt(self, st, sub, g_y, h, mode):
        """g_u = mask ⊙ g_y·W_downᵀ / (1-p) through cuBLASLt (mask = a != 0
        covers ReLU and dropout), the up-projection's weight gradient, and
        its bias gradient from one of the two multiplies' epilogues."""
        W, G, dff, pre = self.W, self.G, self.cfg.d_ff, sub.prefix
        g_a = self._buf(f"{st.name}.ga", (st.M, dff))
        alpha = 1.0 / (1.0 - self._p_ffn)
        grid = -(-dff // _THREADS)
        if mode == "drelu_bgrad":     # bias gradient (fp16) from g_u's multiply
            db = self._buf("ffn.db", (dff,))
            drv.gemm_epilogue(g_y, W[f"{pre}.down.weight"], g_a,
                              epilogue="drelu_bgrad", bias=db,
                              aux=sub.bufs["mask"], trans_b=True, alpha=alpha)
            self.k_add_f32(grid, _THREADS, db, G[f"{pre}.up.bias"], dff)
            drv.gemm(h, g_a, G[f"{pre}.up.weight"], trans_a=True, beta=1.0)
        else:                         # bias gradient (fp32) from dW's multiply
            drv.gemm_epilogue(g_y, W[f"{pre}.down.weight"], g_a,
                              epilogue="drelu", aux=sub.bufs["mask"],
                              trans_b=True, alpha=alpha)
            db = self._buf("ffn.db32", (dff,), np.float32)
            drv.gemm_epilogue(h, g_a, G[f"{pre}.up.weight"], epilogue="bgrad_b",
                              bias=db, trans_a=True, beta=1.0)
            self.k_acc_f32(grid, _THREADS, db, G[f"{pre}.up.bias"], dff)
        return g_a

    # ------------------------------------------------------------------
    # Launch helpers
    # ------------------------------------------------------------------

    def _grid(self, n):
        return max(1, min(-(-n // _THREADS), self._sms * 32))

    def _warp_rows(self, rows):
        return -(-rows * 32 // _THREADS)

    def _ffn_grid(self, rows, cols):
        """(blocks, threads, rows per block) for bias_act_fwd / act_bwd."""
        rpb = max(1, -(-rows // (self._sms * 2)))
        return -(-rows // rpb), cols // self.evw, rpb

    def _colsum(self, g, out, rows):
        """out (fp32, (n,)) += sum of g's rows, as a cuBLAS ones-vector multiply."""
        drv.gemm(self.ones[:rows].view(1, rows), g, out.view(1, out.shape[0]),
                 beta=1.0)

    def _split(self, src, bias, dst, L, parts):
        n = self.B * L * parts * self.d
        self.k_split(self._grid(n), _THREADS, src, bias, dst, self.B, L,
                     self.H, self.dk, parts)

    def _merge(self, src, dst, L, parts):
        n = self.B * L * parts * self.d
        self.k_merge(self._grid(n), _THREADS, src, dst, self.B, L, self.H,
                     self.dk, parts)

    def _seed(self, i):
        """Kernel argument: address of dropout site i's seed for this batch."""
        return drv.ptr(self.step_vals, i)

    def _inv_count(self):
        """Kernel argument: address of 1 / target tokens for this batch."""
        return drv.ptr(self.step_vals, self._n_seeds)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _forward(self, train):
        cfg = self.cfg
        self._p_res = self._p_emb = self._p_attn = float(cfg.dropout) if train else 0.0
        self._p_ffn = float(cfg.ffn_dropout_rate) if train else 0.0
        self._training = train
        with drv.region("fwd"):
            self._fwd_stack(self.enc)
            self._fwd_stack(self.dec)
        with drv.region("fwd"), drv.region("head"):
            self._head_forward()

    def _head_forward(self):
        cfg, dec = self.cfg, self.dec
        drv.gemm(dec.h[-1], self.W["embedding.weight"], self.logits, trans_b=True)
        pad = cfg.pad_id
        args = (float(cfg.label_smoothing),
                int(cfg.label_smoothing_mode == "non_target"), pad, pad,
                self.scalars, self._inv_count(), self.scalars[2:3])
        if self.k_ce_reg is not None:
            self.k_ce_reg(dec.M, _CE_THREADS, self.logits, self.tgt_out_ids, *args)
        else:
            self.k_ce(dec.M, _THREADS, self.logits, self.tgt_out_ids,
                      cfg.vocab_size, *args)

    def _ln_names(self, st, k):
        name = st.subs[k].norm if k < len(st.subs) else st.final
        return self.W[name + ".weight"], self.W[name + ".bias"]

    def _fwd_stack(self, st):
        with drv.region(st.name):
            self._fwd_stack_inner(st)

    def _fwd_stack_inner(self, st):
        w, b = self._ln_names(st, 0)
        with drv.region("embed"):
            self._embed_ln(st, w, b)
        for k, sub in enumerate(st.subs):
            with drv.region(sub.kind):
                y = self._sub_fwd(st, k, sub)
            with drv.region("residual_ln"):
                self._residual_ln(st, k, sub, y)

    def _embed_ln(self, st, w, b):
        self.k_embed_ln(self._warp_rows(st.M), _THREADS,
                        None, None, None, st.ids, self.W["embedding.weight"],
                        self.pe, st.L, self.emb_scale,
                        st.x[0], st.h[0], st.mean[0], st.rstd[0], w, b,
                        st.M, self._seed(st.emb_seed), self._p_emb, _LN_EPS)

    def _residual_ln(self, st, k, sub, y):
        w, b = self._ln_names(st, k + 1)
        ybias = self.W[sub.out_bias] if sub.out_bias else None
        self.k_res_ln(self._warp_rows(st.M), _THREADS,
                      st.x[k], y, ybias, None, None, None, 0, 0.0,
                      st.x[k + 1], st.h[k + 1], st.mean[k + 1],
                      st.rstd[k + 1], w, b, st.M,
                      self._seed(sub.res_seed), self._p_res, _LN_EPS)

    def _sub_fwd(self, st, k, sub):
        W, d, H, dk, BH = self.W, self.d, self.H, self.dk, self.B * self.H
        h, L, M, pre = st.h[k], st.L, st.M, sub.prefix
        y = self._buf(f"{st.name}.y", (M, d))
        alpha = 1.0 / math.sqrt(dk)
        if sub.kind == "ffn" and self.cutlass_ffn:
            a = sub.bufs["a"]
            self._ct.ffn_up_relu(h, W[f"{pre}.up.weight"], W[f"{pre}.up.bias"],
                                 a, seed=self._seed(sub.inner_seed),
                                 p=self._p_ffn,
                                 tile=self.cutlass_plan[st.name][0])
            drv.gemm(a, W[f"{pre}.down.weight"], y)
            return y
        if sub.kind == "ffn":
            u, a = sub.bufs["u"], sub.bufs["a"]
            drv.gemm(h, W[f"{pre}.up.weight"], u)
            blocks, threads, rpb = self._ffn_grid(M, self.cfg.d_ff)
            mask = sub.bufs.get("mask") if self._training else None
            self.k_bias_act(blocks, threads, u, W[f"{pre}.up.bias"], a, mask,
                            M, self.cfg.d_ff, rpb, self._seed(sub.inner_seed),
                            self._p_ffn)
            drv.gemm(a, W[f"{pre}.down.weight"], y)
            return y
        fused = self._attn(sub, st)
        if fused is not None:
            return self._attn_fwd_fused(st, k, sub, fused, y)
        if sub.kind == "self":
            qkv = self._buf(f"{st.name}.qkv", (M, 3 * d))
            heads = sub.bufs["heads"]
            drv.gemm(h, W[f"{pre}.w_qkv.weight"], qkv)
            self._split(qkv, W.get(f"{pre}.w_qkv.bias"), heads, L, 3)
            q, kk, v = heads[0], heads[1], heads[2]
            kid, LK = st.ids, L
        else:  # cross: queries from the decoder, keys/values from memory
            mem, Ms = self.enc.h[-1], self.enc.M
            qbuf = self._buf("dec.q", (M, d))
            kv = self._buf("dec.kv", (Ms, 2 * d))
            drv.gemm(h, W[f"{pre}.w_q.weight"], qbuf)
            self._split(qbuf, W.get(f"{pre}.w_q.bias"), sub.bufs["qh"], L, 1)
            drv.gemm(mem, W[f"{pre}.w_kv.weight"], kv)
            self._split(kv, W.get(f"{pre}.w_kv.bias"), sub.bufs["kvh"], self.S, 2)
            q, kk, v = sub.bufs["qh"][0], sub.bufs["kvh"][0], sub.bufs["kvh"][1]
            kid, LK = self.src_ids, self.S
        P, Pd = sub.bufs["P"], sub.bufs["Pd"]
        scores = self._buf(f"scores.{L}x{LK}", (BH, L, LK))
        drv.gemm_batched(q, kk, scores, trans_b=True, alpha=alpha)
        rows = BH * L
        self.k_softmax[LK, int(sub.causal)](
            self._warp_rows(rows), _THREADS, scores, P, Pd, kid, rows, L, H,
            self.cfg.pad_id, self._seed(sub.inner_seed), self._p_attn)
        o = self._buf(f"{st.name}.o", (1, BH, L, dk))
        drv.gemm_batched(Pd, v, o[0])
        self._merge(o, sub.bufs["ctx"], L, 1)
        drv.gemm(sub.bufs["ctx"], W[f"{pre}.w_o.weight"], y)
        return y

    def _qkv_parts(self, sub):
        """Kernel arguments locating Q, K and V inside the raw projection
        outputs (fused path): pointer, row stride, bias pointer, three times."""
        W, d, pre = self.W, self.d, sub.prefix
        if sub.kind == "self":
            qkv, bias = sub.bufs["qkv"], W.get(f"{pre}.w_qkv.bias")
            srcs = [(qkv, 3 * d, i * d) for i in range(3)]
            biases = [(bias, i * d) for i in range(3)]
        else:
            q, kv = sub.bufs["q"], sub.bufs["kv"]
            bq, bkv = W.get(f"{pre}.w_q.bias"), W.get(f"{pre}.w_kv.bias")
            srcs = [(q, d, 0), (kv, 2 * d, 0), (kv, 2 * d, d)]
            biases = [(bq, 0), (bkv, 0), (bkv, d)]
        args = []
        for (buf, stride, off), (b, boff) in zip(srcs, biases):
            args += [drv.ptr(buf, off), stride,
                     drv.ptr(b, boff) if b is not None else None]
        return args

    def _attn_fwd_fused(self, st, k, sub, fused, y):
        W, d, pre = self.W, self.d, sub.prefix
        h = st.h[k]
        if sub.kind == "self":
            drv.gemm(h, W[f"{pre}.w_qkv.weight"], sub.bufs["qkv"])
            kid = st.ids
        else:
            drv.gemm(h, W[f"{pre}.w_q.weight"], sub.bufs["q"])
            drv.gemm(self.enc.h[-1], W[f"{pre}.w_kv.weight"], sub.bufs["kv"])
            kid = self.src_ids
        BH = self.B * self.H
        if fused.kind == "flash":
            nwf = fused.cfg["NWF"]
            grid, threads = (-(-st.L // (16 * nwf)), BH), 32 * nwf
        else:
            grid, threads = BH, _ATT_WARPS * 32
        fused.fwd(grid, threads, *self._qkv_parts(sub), kid,
                  sub.bufs["ctx"], d, sub.bufs["lse"], self.H, self.cfg.pad_id,
                  self._seed(sub.inner_seed), self._p_attn, 1.0 / math.sqrt(self.dk),
                  shared_mem=fused.fwd_smem)
        drv.gemm(sub.bufs["ctx"], W[f"{pre}.w_o.weight"], y)
        return y

    def _attn_bwd_fused(self, st, k, sub, fused, g_y, g_h):
        W, G, d, pre = self.W, self.G, self.d, sub.prefix
        h, M = st.h[k], st.M
        ctx = sub.bufs["ctx"]
        drv.gemm(ctx, g_y, G[f"{pre}.w_o.weight"], trans_a=True, beta=1.0)
        g_ctx = self._buf(f"{st.name}.gctx", (M, d))
        drv.gemm(g_y, W[f"{pre}.w_o.weight"], g_ctx, trans_b=True)
        if sub.kind == "self":
            g_qkv = self._buf(f"{st.name}.gqkv", (M, 3 * d))
            outs = [(g_qkv, 3 * d, i * d) for i in range(3)]
            gb = G.get(f"{pre}.w_qkv.bias")
            gbias = [(gb, i * d) for i in range(3)]
            kid = st.ids
        else:
            g_q = self._buf("dec.gq", (M, d))
            g_kv = self._buf("dec.gkv", (self.enc.M, 2 * d))
            outs = [(g_q, d, 0), (g_kv, 2 * d, 0), (g_kv, 2 * d, d)]
            gq, gkv = G.get(f"{pre}.w_q.bias"), G.get(f"{pre}.w_kv.bias")
            gbias = [(gq, 0), (gkv, 0), (gkv, d)]
            kid = self.src_ids
        out_args = []
        for buf, stride, off in outs:
            out_args += [drv.ptr(buf, off), stride]
        bias_args = [drv.ptr(b, off) if b is not None else None for b, off in gbias]
        BH, alpha = self.B * self.H, 1.0 / math.sqrt(self.dk)
        seed = self._seed(sub.inner_seed)
        qkv = self._qkv_parts(sub)
        if fused.kind == "flash":
            nwf, nwk = fused.cfg["NWF"], fused.cfg["NWK"]
            lk = self.S if sub.kind == "cross" else st.L
            D = self._buf("attn.D", (BH * max(self.S, self.T),), np.float32)
            fused.bwd((-(-st.L // (16 * nwf)), BH), 32 * nwf, *qkv, kid,
                      ctx, d, g_ctx, d, sub.bufs["lse"], *out_args[:2], bias_args[0],
                      D, self.H, self.cfg.pad_id, seed, self._p_attn, alpha,
                      shared_mem=fused.bwd_smem)
            fused.bwd_kv((-(-lk // (16 * nwk)), BH), 32 * nwk, *qkv, kid,
                         g_ctx, d, sub.bufs["lse"], D, *out_args[2:], *bias_args[1:],
                         self.H, self.cfg.pad_id, seed, self._p_attn, alpha,
                         shared_mem=fused.kv_smem)
        else:
            fused.bwd(BH, _ATT_BWD_WARPS * 32, *qkv, kid,
                      ctx, d, g_ctx, d, sub.bufs["lse"], *out_args, *bias_args,
                      self.H, self.cfg.pad_id, seed, self._p_attn, alpha,
                      shared_mem=fused.bwd_smem)
        if sub.kind == "self":
            drv.gemm(h, g_qkv, G[f"{pre}.w_qkv.weight"], trans_a=True, beta=1.0)
            drv.gemm(g_qkv, W[f"{pre}.w_qkv.weight"], g_h, trans_b=True)
        else:
            drv.gemm(h, g_q, G[f"{pre}.w_q.weight"], trans_a=True, beta=1.0)
            drv.gemm(g_q, W[f"{pre}.w_q.weight"], g_h, trans_b=True)
            drv.gemm(self.enc.h[-1], g_kv, G[f"{pre}.w_kv.weight"], trans_a=True,
                     beta=1.0)
            drv.gemm(g_kv, W[f"{pre}.w_kv.weight"], self._g_mem, trans_b=True,
                     beta=1.0)                                 # memory grad
        return g_h

    # ------------------------------------------------------------------
    # Backward
    # ------------------------------------------------------------------

    def _backward(self):
        dec, enc = self.dec, self.enc
        E, gE = self.W["embedding.weight"], self.G["embedding.weight"]
        g_h = self._buf("dec.gh_final", (dec.M, self.d))
        with drv.region("bwd"), drv.region("head"):
            drv.gemm(self.logits, E, g_h)                                # dh = dl·E
            drv.gemm(self.logits, dec.h[-1], gE, trans_a=True, beta=1.0)  # dE += dlᵀ·h
        g_mem = self._buf("enc.gh_final", (enc.M, self.d))
        with drv.region("bwd"):
            g_mem.fill_(0)
            self._g_mem = g_mem
            with drv.region("dec"):
                self._bwd_stack(dec, g_h)
            with drv.region("enc"):
                self._bwd_stack(enc, g_mem)

    def _ln_bwd(self, st, k, g_h, accum, prev_seed):
        """LayerNorm site k backward; also writes the gradient of sublayer
        k-1's output (and sums its output bias's gradient) when prev_seed
        is given."""
        name = st.subs[k].norm if k < len(st.subs) else st.final
        prev_bias = st.subs[k - 1].out_bias if k > 0 else None
        g_x = self._buf(f"{st.name}.gx", (st.M, self.d))
        g_y = self._buf(f"{st.name}.gy", (st.M, self.d))
        blocks = max(1, min(-(-st.M // self.ln_warps), self._sms * 2))
        self.k_ln_bwd(blocks, self.ln_warps * 32, g_h, st.x[k], st.mean[k],
                      st.rstd[k], self.W[name + ".weight"], g_x, int(accum),
                      self.G[name + ".weight"], self.G[name + ".bias"],
                      g_y if prev_seed is not None else None,
                      self.G[prev_bias] if (prev_seed is not None and prev_bias)
                      else None,
                      self._seed(prev_seed) if prev_seed is not None else None,
                      self._p_res, st.M)
        return g_x, g_y

    def _bwd_stack(self, st, g_h_final):
        K = len(st.subs)
        prev = st.subs[K - 1].res_seed if K else None
        with drv.region("residual_ln"):
            g_x, g_y = self._ln_bwd(st, K, g_h_final, False, prev)
        for k in range(K - 1, -1, -1):
            with drv.region(st.subs[k].kind):
                g_h = self._sub_bwd(st, k, st.subs[k], g_y)
            prev = st.subs[k - 1].res_seed if k > 0 else None
            with drv.region("residual_ln"):
                self._ln_bwd(st, k, g_h, True, prev)
        pad_idx = self.cfg.pad_id if self.cfg.embedding_padding_idx else -1
        n = st.M * self.d
        with drv.region("embed"):
            self._embed_bwd(st, g_x, n, pad_idx)

    def _embed_bwd(self, st, g_x, n, pad_idx):
        self.k_embed_bwd(self._grid(n), _THREADS, g_x, st.ids,
                         self.G["embedding.weight"], st.M, self.d,
                         self._seed(st.emb_seed), self._p_emb, self.emb_scale,
                         pad_idx)

    def _sub_bwd(self, st, k, sub, g_y):
        """g_y: gradient of the sublayer output (before its bias, after the
        residual dropout's mask). Returns the gradient of its input h."""
        W, G, d, H, dk, BH = self.W, self.G, self.d, self.H, self.dk, self.B * self.H
        h, L, M, pre = st.h[k], st.L, st.M, sub.prefix
        g_h = self._buf(f"{st.name}.gh", (M, d))
        alpha = 1.0 / math.sqrt(dk)
        # The output bias's gradient was already summed by ln_bwd.
        if sub.kind == "ffn":
            dff = self.cfg.d_ff
            drv.gemm(sub.bufs["a"], g_y, G[f"{pre}.down.weight"], trans_a=True,
                     beta=1.0)
            if self.cutlass_ffn:
                g_a = self._buf(f"{st.name}.ga", (M, dff))
                self._ffn_bwd_ct(st, sub, g_y, g_a, self.cutlass_plan[st.name][1],
                                 self._p_ffn)
                drv.gemm(h, g_a, G[f"{pre}.up.weight"], trans_a=True, beta=1.0)
            elif self.lt_ffn:
                g_a = self._ffn_bwd_lt(st, sub, g_y, h, self.lt_ffn)
            else:
                g_a = self._buf(f"{st.name}.ga", (M, dff))
                drv.gemm(g_y, W[f"{pre}.down.weight"], g_a, trans_b=True)
                blocks, threads, rpb = self._ffn_grid(M, dff)
                self.k_act_bwd(blocks, threads, g_a, sub.bufs["u"],
                               G[f"{pre}.up.bias"], M, dff, rpb,
                               self._seed(sub.inner_seed), self._p_ffn)
                drv.gemm(h, g_a, G[f"{pre}.up.weight"], trans_a=True, beta=1.0)
            drv.gemm(g_a, W[f"{pre}.up.weight"], g_h, trans_b=True)
            return g_h

        fused = self._attn(sub, st)
        if fused is not None:
            return self._attn_bwd_fused(st, k, sub, fused, g_y, g_h)
        # attention output projection
        ctx = sub.bufs["ctx"]
        drv.gemm(ctx, g_y, G[f"{pre}.w_o.weight"], trans_a=True, beta=1.0)
        g_ctx = self._buf(f"{st.name}.gctx", (M, d))
        drv.gemm(g_y, W[f"{pre}.w_o.weight"], g_ctx, trans_b=True)
        g_o = self._buf(f"{st.name}.go", (1, BH, L, dk))
        self._split(g_ctx, None, g_o, L, 1)
        if sub.kind == "self":
            heads = sub.bufs["heads"]
            q, kk, v = heads[0], heads[1], heads[2]
            kid, LK = st.ids, L
            g_heads = self._buf(f"{st.name}.gheads", (3, BH, L, dk))
            g_q, g_k, g_v = g_heads[0], g_heads[1], g_heads[2]
        else:
            q, kk, v = sub.bufs["qh"][0], sub.bufs["kvh"][0], sub.bufs["kvh"][1]
            kid, LK = self.src_ids, self.S
            g_qh = self._buf("dec.gqh", (1, BH, L, dk))
            g_kvh = self._buf("dec.gkvh", (2, BH, self.S, dk))
            g_q, g_k, g_v = g_qh[0], g_kvh[0], g_kvh[1]
        P, Pd = sub.bufs["P"], sub.bufs["Pd"]
        dP = self._buf(f"dscores.{L}x{LK}", (BH, L, LK))
        drv.gemm_batched(g_o[0], v, dP, trans_b=True)          # dPd = dO·Vᵀ
        drv.gemm_batched(Pd, g_o[0], g_v, trans_a=True)        # dV = Pdᵀ·dO
        rows = BH * L
        self.k_softmax_bwd[LK, int(sub.causal)](
            self._warp_rows(rows), _THREADS, dP, P, kid, rows, L, H,
            self.cfg.pad_id, self._seed(sub.inner_seed), self._p_attn)
        drv.gemm_batched(dP, kk, g_q, alpha=alpha)             # dQ = a·dS·K
        drv.gemm_batched(dP, q, g_k, trans_a=True, alpha=alpha)  # dK = a·dSᵀ·Q

        if sub.kind == "self":
            g_qkv = self._buf(f"{st.name}.gqkv", (M, 3 * d))
            self._merge(g_heads, g_qkv, L, 3)
            if f"{pre}.w_qkv.bias" in G:
                self._colsum(g_qkv, G[f"{pre}.w_qkv.bias"], M)
            drv.gemm(h, g_qkv, G[f"{pre}.w_qkv.weight"], trans_a=True, beta=1.0)
            drv.gemm(g_qkv, W[f"{pre}.w_qkv.weight"], g_h, trans_b=True)
            return g_h

        mem, Ms = self.enc.h[-1], self.enc.M
        g_qm = self._buf("dec.gq", (M, d))
        self._merge(g_qh, g_qm, L, 1)
        if f"{pre}.w_q.bias" in G:
            self._colsum(g_qm, G[f"{pre}.w_q.bias"], M)
        drv.gemm(h, g_qm, G[f"{pre}.w_q.weight"], trans_a=True, beta=1.0)
        drv.gemm(g_qm, W[f"{pre}.w_q.weight"], g_h, trans_b=True)
        g_kv = self._buf("dec.gkv", (Ms, 2 * d))
        self._merge(g_kvh, g_kv, self.S, 2)
        if f"{pre}.w_kv.bias" in G:
            self._colsum(g_kv, G[f"{pre}.w_kv.bias"], Ms)
        drv.gemm(mem, g_kv, G[f"{pre}.w_kv.weight"], trans_a=True, beta=1.0)
        drv.gemm(g_kv, W[f"{pre}.w_kv.weight"], self._g_mem, trans_b=True,
                 beta=1.0)                                     # memory grad
        return g_h

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _on_stream(self):
        """Context running this step's work on its own stream (graph mode)."""
        return self._stream if self._stream is not None else contextlib.nullcontext()

    def _run(self, kind, fn):
        """Queue fn's GPU work: eagerly, or (graph mode) as a replay of its
        recording. The first call of each kind runs eagerly (it allocates
        any buffer made on first use), the second records then replays."""
        if not self.cuda_graphs or drv.profiling():
            fn()
            return
        g = self._graphs.get(kind)
        if g is None:
            if kind not in self._ran:
                self._ran.add(kind)
                fn()
                return
            g = self._graphs[kind] = drv.capture(self._stream, fn)
        g.launch()

    def _load_batch(self, src, tgt_in, tgt_out, tokens=None, seeds=None):
        """Queue the uploads of a batch's ids, its dropout seeds (None:
        zeros) and 1 / its target tokens (`tokens`, default counted)."""
        src, tgt_in, tgt_out = (np.asarray(a) for a in (src, tgt_in, tgt_out))
        want = {"src": (self.B, self.S), "tgt_in": (self.B, self.T),
                "tgt_out": (self.B, self.T)}
        for name, a in zip(want, (src, tgt_in, tgt_out)):
            if a.shape != want[name]:
                raise ValueError(f"{name} must have shape {want[name]} (the "
                                 f"shape this step was built for), got {a.shape}")
        if tokens is None:
            self._count = target_tokens(tgt_out, self.cfg.pad_id)
        else:
            self._count = max(int(tokens), 1)
        host = self._stage.acquire()
        for h, a in zip(host, (src, tgt_in, tgt_out)):
            h[...] = a
        vals = host[3]
        vals[:-1] = 0 if seeds is None else seeds.view(np.int32)
        vals[-1:].view(np.float32)[0] = 1.0 / self._count
        for h, buf in zip(host, (self.src_ids, self.tgt_in_ids,
                                 self.tgt_out_ids, self.step_vals)):
            buf.copy_from_async(h)
        self._stage.release()

    def forward_backward(self, src, tgt_in, tgt_out, train: bool = True, *,
                         accumulate: bool = False,
                         tokens: int | None = None) -> None:
        """Loss and gradients for one batch (no parameter update).

        accumulate: add to the gradients and loss already held (the second
            and later micro-batches of one optimizer step) instead of
            starting from zero.
        tokens: the loss is the sum over target tokens divided by this
            (default: this batch's own target tokens). For accumulation pass
            the target tokens of all the micro-batches together, so the sum
            is the mean over the whole batch. See `accumulate_step`.
        """
        seeds = self._rng.integers(0, 2 ** 32, size=self._n_seeds,
                                   dtype=np.uint32)
        with self._on_stream():
            self._load_batch(src, tgt_in, tgt_out, tokens, seeds)
            if train:
                self._run(("fb", bool(accumulate)),
                          lambda: self._fb_device(accumulate, True))
            else:
                self._fb_device(accumulate, False)

    def _fb_device(self, accumulate, train):
        """The GPU work of forward_backward (the batch already uploaded)."""
        if not accumulate:
            with drv.region("optimizer"):
                self.grad.fill_(0)
                self.k_reset(1, 1, self.scalars)
        self._forward(train)
        self._backward()

    def update(self, lr: float) -> None:
        """Gradient norm, loss-scale bookkeeping, clipping and AdamW (data
        parallel: after summing gradients and loss over all ranks)."""
        with self._on_stream():
            (host,) = self._lr_stage.acquire()
            host[0] = lr
            self.scalars[10:11].copy_from_async(host)
            self._lr_stage.release()
            with drv.region("optimizer"):
                if self._dp is not None:
                    self._dp_reduce()
                self._run("update", self._update)

    def data_parallel(self, ctx) -> None:
        """Train as one of ctx.world replicas, one per GPU (see
        houssem_torch.backends.cuda.distributed): every update first sums
        the gradients and the loss over all ranks, so every rank applies
        the same update and the weights stay identical.

        Pass each forward_backward the target tokens of all ranks' batches
        (`tokens=distributed.target_tokens(batches, pad)`): the step then
        equals one batch holding every rank's rows. Call this once, before
        training, on every rank; it copies rank 0's weights to all of them
        and gives each rank its own dropout stream.
        """
        self._dp = ctx
        with self._on_stream():
            ctx.broadcast(self.master)
            if self.work is not self.master:
                ctx.broadcast(self.work)
        # Same seed on every rank -> same draw; mixed with the rank it gives
        # each rank its own stream (shared in place with with_shape steps).
        base = int(self._rng.integers(0, 2 ** 63))
        self._rng.bit_generator.state = np.random.default_rng(
            [base, ctx.rank]).bit_generator.state
        if ctx.grad_dtype == "fp16" and ctx.world > 1:
            self._grad_half = drv.empty(self.n_params, np.float16)
            self.k_to_half = self._kernel("grad_to_half")
            self.k_from_half = self._kernel("grad_from_half")
        drv.synchronize()

    def _dp_reduce(self):
        ctx = self._dp
        if ctx.world > 1:
            if ctx.grad_dtype == "fp16":
                # Pre-divide by the world size so the fp16 sum cannot
                # overflow where every term fits.
                n4 = self.n_params // 4
                grid = self._grid(n4)
                self.k_to_half(grid, _THREADS, self.grad, self._grad_half, n4,
                               1.0 / ctx.world)
                ctx.all_reduce(self._grad_half)
                self.k_from_half(grid, _THREADS, self._grad_half, self.grad, n4,
                                 float(ctx.world))
            else:
                ctx.all_reduce(self.grad)
            ctx.all_reduce(self.scalars[2:3])      # loss

    def _update(self):
        n = self.n_params
        n4 = n // 4
        grid = self._grid(n4)
        if getattr(self, "_partials", None) is None or self._partials.size < grid:
            self._partials = drv.zeros(grid, np.float32)
        self.k_sumsq(grid, _THREADS, self.grad, n4, self._partials)
        self.k_sum_partials(1, _THREADS, self._partials, grid, self.scalars[1:2])
        self.k_prepare(1, 1, self.scalars, self.beta1, self.beta2,
                       float(self.max_grad_norm or 0.0), int(self.half),
                       int(self.growth_interval))
        self.k_adamw(self._grid(n4), _THREADS, self.master, self.grad, self.m,
                     self.v, self.work, n4, self.scalars, self.beta1,
                     self.beta2, self.adam_eps, self.weight_decay, 1)

    def __call__(self, src, tgt_in, tgt_out, lr: float) -> None:
        """One training step. Queued on the GPU: returns without waiting."""
        self.forward_backward(src, tgt_in, tgt_out, train=True)
        self.update(lr)

    def accumulate_step(self, micro_batches, lr: float) -> None:
        """One optimizer step over several micro-batches (gradient
        accumulation): the same update as one batch holding all their rows,
        with the activation memory of one micro-batch.

            step.accumulate_step([(src, tgt_in, tgt_out), ...], lr)
        """
        accumulate_step(self, micro_batches, lr, self.cfg.pad_id)

    def evaluate(self, src, tgt_in, tgt_out) -> float:
        """Loss without dropout and without updating anything (waits)."""
        with self._on_stream():
            self._load_batch(src, tgt_in, tgt_out)
            self.k_reset(1, 1, self.scalars)
            self._forward(train=False)
        return float(self.scalars[2:3].numpy()[0])

    def encode(self, src) -> drv.Buffer:
        """The encoder's output (B·S, d) for a source batch (B, S), without
        dropout, as used by decoding. The buffer is reused by the next call."""
        src = np.asarray(src)
        if src.shape != (self.B, self.S):
            raise ValueError(f"src must have shape {(self.B, self.S)}, "
                             f"got {src.shape}")
        self.src_ids.copy_from(src)
        self._p_res = self._p_emb = self._p_attn = self._p_ffn = 0.0
        self._training = False
        self._fwd_stack(self.enc)
        return self.enc.h[-1]

    def last_loss(self) -> float:
        """Loss of the most recent step (waits for the GPU)."""
        return float(self.scalars[2:3].numpy()[0])

    def stats(self) -> dict:
        """Loss, gradient norm, loss scale, skipped flag and step count."""
        s = self.scalars.numpy()
        return {"loss": float(s[2]), "grad_norm": float(s[9]),
                "loss_scale": float(s[0]), "skipped": bool(s[4]),
                "steps": int(s[5])}

    def gradients(self) -> dict:
        """{name: fp32 gradient} of the last forward_backward, unscaled."""
        scale = float(self.scalars[0:1].numpy()[0])
        flat = self.grad.numpy() / scale
        return {k: flat[self.offsets[k]:self.offsets[k] + int(np.prod(s))]
                .reshape(s) for k, s in self.shapes.items()}

    def state_dict(self) -> dict:
        """{name: fp32 master weights}, loadable into the CPU Transformer."""
        return self._split_flat(self.master.numpy())

    def load_state_dict(self, weights: dict) -> None:
        """Overwrite the weights with {name: array} (e.g. a CPU
        Transformer's state_dict or `state_dict()` of an earlier run).
        The optimizer state (AdamW moments, step count, loss scale) is left
        as it is; to resume a run use a checkpoint
        (houssem_torch.backends.cuda.engine.save / load)."""
        self._check_names(weights, "weights")
        drv.synchronize()
        self.master.copy_from(self._flat(weights))
        if self.work is not self.master:
            self.work.copy_from(self.master.numpy().astype(self.dtype))
        drv.synchronize()

    def _check_names(self, arrays, what):
        missing = sorted(set(self.names) - set(arrays))
        extra = sorted(set(arrays) - set(self.names))
        if missing or extra:
            raise ValueError(f"{what} do not match this model: missing "
                             f"{missing[:5]}, unexpected {extra[:5]}")
        for k in self.names:
            if tuple(np.shape(arrays[k])) != tuple(self.shapes[k]):
                raise ValueError(f"{what}: {k} has shape "
                                 f"{tuple(np.shape(arrays[k]))}, the model "
                                 f"needs {tuple(self.shapes[k])}")

    def _flat(self, arrays):
        """{name: array} -> one flat fp32 host buffer in this step's layout
        (alignment padding zero)."""
        host = np.zeros(self.n_params, np.float32)
        for k in self.names:
            o = self.offsets[k]
            a = np.asarray(arrays[k], np.float32).reshape(-1)
            host[o:o + a.size] = a
        return host

    def _split_flat(self, flat):
        return {k: flat[self.offsets[k]:self.offsets[k] + int(np.prod(s))]
                .reshape(s).copy() for k, s in self.shapes.items()}

    def engine_state(self) -> tuple[dict, dict]:
        """Everything training needs to continue exactly: ({"weights",
        "adam_m", "adam_v"}: {name: fp32 array}, {"scalars": [...] (loss
        scale, step count, bias corrections, good steps), "rng": dropout
        random state, "precision"}). Waits for the GPU. Used by
        engine.save; the gradients are not part of it (every step starts
        them from zero)."""
        drv.synchronize()
        arrays = {"weights": self._split_flat(self.master.numpy()),
                  "adam_m": self._split_flat(self.m.numpy()),
                  "adam_v": self._split_flat(self.v.numpy())}
        meta = {"scalars": [float(x) for x in self.scalars.numpy()],
                "rng": self._rng.bit_generator.state,
                "precision": self.precision}
        return arrays, meta

    def load_engine_state(self, arrays: dict, meta: dict) -> None:
        """Restore `engine_state()` output (also into a step of other batch
        shapes or engine options: only the model must match). In data
        parallel each rank then derives its own dropout stream from the
        saved one, as `data_parallel` does."""
        for part in ("weights", "adam_m", "adam_v"):
            self._check_names(arrays[part], f"checkpoint {part}")
        drv.synchronize()
        self.master.copy_from(self._flat(arrays["weights"]))
        if self.work is not self.master:
            self.work.copy_from(self.master.numpy().astype(self.dtype))
        self.m.copy_from(self._flat(arrays["adam_m"]))
        self.v.copy_from(self._flat(arrays["adam_v"]))
        self.grad.fill_(0)
        s = np.asarray(meta["scalars"], np.float32)
        if s.shape != (_N_SCALARS,):
            raise ValueError(f"checkpoint scalars have shape {s.shape}, "
                             f"expected ({_N_SCALARS},)")
        s = s.copy()
        if not self.half:
            s[0], s[8] = 1.0, 0.0             # no loss scaling in fp32
        elif meta.get("precision") != "fp16":
            s[0], s[8] = self._options["init_scale"], 0.0
        self.scalars.copy_from(s)
        # In place: with_shape steps share this generator object.
        self._rng.bit_generator.state = meta["rng"]
        if self._dp is not None:
            base = int(self._rng.integers(0, 2 ** 63))
            self._rng.bit_generator.state = np.random.default_rng(
                [base, self._dp.rank]).bit_generator.state
        drv.synchronize()

    def memory_bytes(self) -> int:
        """Device memory held by this step's buffers."""
        return drv.memory_in_use()


def target_tokens(tgt_out, pad) -> int:
    """Non-padding target tokens (the loss normaliser), at least 1."""
    return max(int((np.asarray(tgt_out) != pad).sum()), 1)


def accumulate_step(step, micro_batches, lr, pad) -> None:
    """Gradient accumulation for TrainStep and BucketedTrainStep: forward
    and backward every micro-batch into the same gradients, each loss term
    divided by the target tokens of all of them, then one update."""
    micro_batches = [tuple(b) for b in micro_batches]
    if not micro_batches:
        raise ValueError("accumulate_step needs at least one micro-batch")
    total = sum(target_tokens(b[2], pad) for b in micro_batches)
    for i, b in enumerate(micro_batches):
        step.forward_backward(*b, train=True, accumulate=i > 0, tokens=total)
    step.update(lr)


def _used_width(a, pad):
    """Columns up to the last one holding a non-padding token in any row."""
    cols = np.flatnonzero((a != pad).any(axis=0))
    return int(cols[-1]) + 1 if cols.size else 1


def _fit_width(a, width, pad):
    if a.shape[1] >= width:
        return a[:, :width]
    out = np.full((a.shape[0], width), pad, a.dtype)
    out[:, :a.shape[1]] = a
    return out


class BucketedTrainStep:
    """Training on length buckets: one `TrainStep` per batch shape, all
    training the same parameters.

    Padding every batch to the longest allowed sentence wastes most of the
    work on real data. Here each batch runs on the smallest bucket that
    holds its longest source and target, so short batches cost less:

        step = BucketedTrainStep(model, 64, [(16, 16), (32, 32), (64, 64)])
        for src, tgt_in, tgt_out in batches:   # padded to any width
            step(src, tgt_in, tgt_out, lr=schedule(i))

    buckets: (src_len, tgt_len) pairs using `batch_size` rows, or
             (batch_size, src_len, tgt_len) triples (e.g. more rows for
             shorter buckets, for a steady number of tokens per step).
    share_memory: all buckets carve their activation buffers from one block
             the size of the largest bucket's (they never run at the same
             time: steps queue on one GPU stream). False: one set each.
    options: TrainStep keyword arguments (precision, betas, seed, ...).

    Inputs may be padded to any width: columns that are padding in every row
    are dropped, or padding columns added, to reach the bucket's width.
    Padding is masked everywhere, so a bucketed step gives the same loss and
    gradients as a full-width one up to rounding (dropout masks differ:
    they depend on positions).
    """

    def __init__(self, model: Transformer, batch_size: int, buckets, *,
                 share_memory: bool = True, **options):
        shapes = set()
        for b in buckets:
            b = tuple(int(x) for x in b)
            shapes.add(b if len(b) == 3 else (int(batch_size), *b))
        if not shapes:
            raise ValueError("give at least one bucket")
        # Least work first, so the first bucket that fits is the cheapest.
        self.buckets = sorted(shapes, key=lambda s: (s[0] * (s[1] + s[2]), s))
        self.pad = model.cfg.pad_id
        self.arena = None
        self.bucket_bytes = {}      # activation bytes of each bucket
        if share_memory:
            # Measure each bucket's activations (a warm-up pass allocates the
            # buffers made on first use), then build them all in one block.
            meter_main = None
            for shape in reversed(self.buckets):
                meter = drv.Arena()
                if meter_main is None:
                    step = meter_main = TrainStep(model, *shape, **options,
                                                  _arena=meter)
                else:
                    step = meter_main.with_shape(*shape, _arena=meter)
                step._warm_up()
                self.bucket_bytes[shape] = meter.used
                del step
            del meter_main
            drv.synchronize()
            self.arena = drv.Arena(max(self.bucket_bytes.values()))
        largest = self.buckets[-1]
        cursor = (lambda: self.arena.cursor()) if share_memory else (lambda: None)
        main = TrainStep(model, *largest, **options, _arena=cursor())
        self.steps = {largest: main}
        for shape in self.buckets[:-1]:
            self.steps[shape] = main.with_shape(*shape, _arena=cursor())
        self.main = main
        self.counts = dict.fromkeys(self.buckets, 0)   # batches per bucket

    def bucket(self, src, tgt_in, tgt_out) -> tuple[int, int, int]:
        """(batch_size, src_len, tgt_len) of the bucket this batch runs on."""
        rows = np.shape(src)[0]
        s = _used_width(np.asarray(src), self.pad)
        t = max(_used_width(np.asarray(tgt_in), self.pad),
                _used_width(np.asarray(tgt_out), self.pad))
        for shape in self.buckets:
            if shape[0] == rows and shape[1] >= s and shape[2] >= t:
                return shape
        raise ValueError(f"no bucket holds a batch of {rows} rows with "
                         f"{s} source and {t} target tokens; buckets: "
                         f"{self.buckets}")

    def _route(self, src, tgt_in, tgt_out):
        src, tgt_in, tgt_out = (np.asarray(a) for a in (src, tgt_in, tgt_out))
        shape = self.bucket(src, tgt_in, tgt_out)
        _, S, T = shape
        return shape, (_fit_width(src, S, self.pad),
                       _fit_width(tgt_in, T, self.pad),
                       _fit_width(tgt_out, T, self.pad))

    def forward_backward(self, src, tgt_in, tgt_out, train: bool = True, *,
                         accumulate: bool = False,
                         tokens: int | None = None) -> None:
        """See TrainStep.forward_backward. Micro-batches of one accumulated
        step may fall in different buckets: all buckets share the
        gradients."""
        shape, batch = self._route(src, tgt_in, tgt_out)
        self.counts[shape] += 1
        self.steps[shape].forward_backward(*batch, train=train,
                                           accumulate=accumulate,
                                           tokens=tokens)

    def update(self, lr: float) -> None:
        self.main.update(lr)

    def data_parallel(self, ctx) -> None:
        """See TrainStep.data_parallel (all buckets share the gradients)."""
        self.main.data_parallel(ctx)

    def __call__(self, src, tgt_in, tgt_out, lr: float) -> None:
        """One training step on the batch's bucket (queued, does not wait)."""
        self.forward_backward(src, tgt_in, tgt_out, train=True)
        self.update(lr)

    def accumulate_step(self, micro_batches, lr: float) -> None:
        """One optimizer step over several micro-batches, each on its own
        bucket (see TrainStep.accumulate_step)."""
        accumulate_step(self, micro_batches, lr, self.pad)

    def evaluate(self, src, tgt_in, tgt_out) -> float:
        shape, batch = self._route(src, tgt_in, tgt_out)
        return self.steps[shape].evaluate(*batch)

    def last_loss(self) -> float:
        return self.main.last_loss()

    def stats(self) -> dict:
        return self.main.stats()

    def gradients(self) -> dict:
        return self.main.gradients()

    def state_dict(self) -> dict:
        return self.main.state_dict()

    def load_state_dict(self, weights: dict) -> None:
        self.main.load_state_dict(weights)

    def engine_state(self) -> tuple[dict, dict]:
        return self.main.engine_state()

    def load_engine_state(self, arrays: dict, meta: dict) -> None:
        self.main.load_engine_state(arrays, meta)

    def memory_bytes(self) -> int:
        return self.main.memory_bytes()
