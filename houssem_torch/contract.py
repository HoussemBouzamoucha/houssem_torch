"""The contract between a model project and houssem_torch's engine.

A model project (it owns the architecture, the data and the training loop)
describes what it wants computed in one JSON file; houssem_torch reads it,
checks it, and builds the fastest engine it has for exactly those shapes.
Nothing else crosses the boundary: per step the project hands over token-id
batches and a learning rate, and reads back the loss and statistics.

    {
      "format": "houssem_torch.contract",
      "version": 1,
      "model": {                      # TransformerConfig fields
        "vocab_size": 16384, "d_model": 512, "n_heads": 8, "d_ff": 2048,
        "n_encoder_layers": 6, "n_decoder_layers": 6, "dropout": 0.1,
        "max_len": 128, "label_smoothing": 0.1,
        "pad_id": 0, "bos_id": 1, "eos_id": 2
      },
      "batches": [[128, 32, 32], [64, 64, 64]],   # (rows, src_len, tgt_len)
      "precision": "fp16",
      "optimizer": {"betas": [0.9, 0.98], "eps": 1e-9,
                    "weight_decay": 0.01, "max_grad_norm": 1.0},
      "loss_scale": {"init": 65536, "growth_interval": 2000},
      "seed": 0
    }

model:      every architecture field of `TransformerConfig` (unknown keys
            are an error; missing optional ones take their defaults).
batches:    the batch shapes the project will send. Each batch runs on the
            smallest shape that holds it (padding columns are dropped or
            added); one shape gives a plain step, several give length
            buckets sharing the parameters. Kernels are compiled for these
            exact sizes at startup.
precision:  "fp16" (mixed precision, fp32 master weights) or "fp32".
optimizer:  AdamW settings (the learning rate is passed every step).
loss_scale: dynamic loss scaling (fp16 only).
seed:       dropout randomness.

How the engine runs (fused kernels, CUDA graphs, ...) is houssem_torch's
business and is not part of the contract: it always picks the fastest path
it has for the shapes, and `houssem_torch.backends.cuda.engine.plan`
reports which one each shape gets.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

from houssem_torch.models.transformer import TransformerConfig

FORMAT = "houssem_torch.contract"
VERSION = 1
PRECISIONS = ("fp16", "fp32")

_OPTIMIZER_DEFAULTS = {"betas": (0.9, 0.98), "eps": 1e-9,
                       "weight_decay": 0.01, "max_grad_norm": None}
_LOSS_SCALE_DEFAULTS = {"init": 2.0 ** 16, "growth_interval": 2000}
_TOP_KEYS = {"format", "version", "model", "batches", "precision",
             "optimizer", "loss_scale", "seed"}


def _check_keys(section, values, allowed):
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ValueError(f"contract: unknown {section} keys {unknown}; "
                         f"allowed: {sorted(allowed)}")


@dataclass(frozen=True)
class Contract:
    """A parsed, checked contract (see the module docstring)."""
    model: TransformerConfig
    batches: tuple                  # ((rows, src_len, tgt_len), ...)
    precision: str = "fp16"
    betas: tuple = (0.9, 0.98)
    eps: float = 1e-9
    weight_decay: float = 0.01
    max_grad_norm: float | None = None
    init_scale: float = 2.0 ** 16
    growth_interval: int = 2000
    seed: int = 0

    def __post_init__(self):
        cfg = self.model
        if self.precision not in PRECISIONS:
            raise ValueError(f"contract: precision must be one of "
                             f"{PRECISIONS}, got {self.precision!r}")
        if not self.batches:
            raise ValueError("contract: give at least one batch shape")
        shapes = []
        for b in self.batches:
            if len(b) != 3 or not all(isinstance(x, int) and x > 0 for x in b):
                raise ValueError(f"contract: each batch shape is "
                                 f"[rows, src_len, tgt_len] of positive "
                                 f"integers, got {list(b)}")
            if max(b[1], b[2]) > cfg.max_len:
                raise ValueError(f"contract: batch shape {list(b)} is longer "
                                 f"than model.max_len {cfg.max_len}")
            shapes.append(tuple(b))
        if len(set(shapes)) != len(shapes):
            raise ValueError(f"contract: duplicate batch shapes in {shapes}")
        object.__setattr__(self, "batches", tuple(shapes))
        if len(self.betas) != 2 or not all(0.0 <= b < 1.0 for b in self.betas):
            raise ValueError(f"contract: optimizer.betas must be two numbers "
                             f"in [0, 1), got {self.betas}")
        object.__setattr__(self, "betas", tuple(float(b) for b in self.betas))
        if self.eps <= 0 or self.weight_decay < 0:
            raise ValueError("contract: optimizer.eps must be > 0 and "
                             "weight_decay >= 0")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("contract: optimizer.max_grad_norm must be > 0 "
                             "or null")
        if self.init_scale < 1 or self.growth_interval < 1:
            raise ValueError("contract: loss_scale.init must be >= 1 and "
                             "growth_interval >= 1")

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, values: dict) -> "Contract":
        values = dict(values)
        _check_keys("top-level", values, _TOP_KEYS)
        fmt = values.pop("format", FORMAT)
        if fmt != FORMAT:
            raise ValueError(f"contract: format must be {FORMAT!r}, got {fmt!r}")
        version = values.pop("version", VERSION)
        if version != VERSION:
            raise ValueError(f"contract: version {version} is not supported "
                             f"(this houssem_torch reads version {VERSION})")
        if "model" not in values or "batches" not in values:
            raise ValueError("contract: 'model' and 'batches' are required")
        model = values["model"]
        if isinstance(model, dict):
            model = TransformerConfig.from_dict(model)
        opt = dict(_OPTIMIZER_DEFAULTS, **values.get("optimizer", {}))
        _check_keys("optimizer", opt, _OPTIMIZER_DEFAULTS)
        ls = dict(_LOSS_SCALE_DEFAULTS, **values.get("loss_scale", {}))
        _check_keys("loss_scale", ls, _LOSS_SCALE_DEFAULTS)
        return cls(model=model,
                   batches=tuple(tuple(b) for b in values["batches"]),
                   precision=values.get("precision", "fp16"),
                   betas=tuple(opt["betas"]), eps=float(opt["eps"]),
                   weight_decay=float(opt["weight_decay"]),
                   max_grad_norm=(None if opt["max_grad_norm"] is None
                                  else float(opt["max_grad_norm"])),
                   init_scale=float(ls["init"]),
                   growth_interval=int(ls["growth_interval"]),
                   seed=int(values.get("seed", 0)))

    @classmethod
    def from_json(cls, path) -> "Contract":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def load(cls, source) -> "Contract":
        """A Contract from a Contract, a dict or a JSON file path."""
        if isinstance(source, Contract):
            return source
        if isinstance(source, dict):
            return cls.from_dict(source)
        return cls.from_json(source)

    def to_dict(self) -> dict:
        return {"format": FORMAT, "version": VERSION,
                "model": self.model.to_dict(),
                "batches": [list(b) for b in self.batches],
                "precision": self.precision,
                "optimizer": {"betas": list(self.betas), "eps": self.eps,
                              "weight_decay": self.weight_decay,
                              "max_grad_norm": self.max_grad_norm},
                "loss_scale": {"init": self.init_scale,
                               "growth_interval": self.growth_interval},
                "seed": self.seed}

    def to_json(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.write("\n")

    def step_options(self) -> dict:
        """TrainStep keyword arguments this contract fixes."""
        return dict(precision=self.precision, betas=self.betas, eps=self.eps,
                    weight_decay=self.weight_decay,
                    max_grad_norm=self.max_grad_norm, seed=self.seed,
                    init_scale=self.init_scale,
                    growth_interval=self.growth_interval)
