"""Data-parallel training on two GPUs (distributed.launch + data_parallel).

A data-parallel step where rank r trains on batch r must equal one
gradient-accumulation step over all the batches on a single GPU, and the
ranks must end with identical weights. Skipped without two GPUs and NCCL.
"""
import numpy as np
import pytest

import houssem_torch as ht
from houssem_torch.backends.cuda import distributed, driver

pytestmark = pytest.mark.skipif(
    not driver.is_available() or distributed.device_count() < 2
    or not distributed.nccl_available(),
    reason="needs two CUDA GPUs and NCCL")

B, S, T, STEPS, LR = 4, 9, 7, 3, 1e-3


def small_config(**over):
    from houssem_torch.models import TransformerConfig
    base = dict(vocab_size=61, d_model=64, n_heads=4, d_ff=96,
                n_encoder_layers=2, n_decoder_layers=2, dropout=0.0,
                max_len=16, label_smoothing=0.1)
    base.update(over)
    return TransformerConfig(**base)


def batch(cfg, seed):
    rng = np.random.default_rng(seed)
    src = rng.integers(3, cfg.vocab_size, (B, S))
    tgt = rng.integers(3, cfg.vocab_size, (B, T + 1))
    src[0, 5:] = cfg.pad_id
    tgt[1, 4:] = cfg.pad_id          # ranks get different token counts
    tgt[:, 0] = cfg.bos_id
    return src, tgt[:, :-1], tgt[:, 1:]


def make_step(cfg, precision, device):
    from houssem_torch.backends.cuda.train_step import TrainStep
    from houssem_torch.models import Transformer
    ht.manual_seed(0)
    return TrainStep(Transformer(cfg), B, S, T, precision=precision,
                     max_grad_norm=1.0, seed=0, device=device)


def global_batches(cfg, i, world):
    return [batch(cfg, 100 * i + r) for r in range(world)]


def dp_worker(ctx, precision, perturb):
    """Train STEPS data-parallel steps; return the weights and losses."""
    cfg = small_config()
    step = make_step(cfg, precision, ctx.rank)
    if perturb and ctx.rank == 1:
        # Start rank 1 from other weights: data_parallel must overwrite them.
        step.master.copy_from(step.master.numpy() + 1.0)
    step.data_parallel(ctx)
    losses, first_grads = [], None
    for i in range(STEPS):
        batches = global_batches(cfg, i, ctx.world)
        step.forward_backward(*batches[ctx.rank],
                              tokens=distributed.target_tokens(batches, cfg.pad_id))
        step.update(LR)
        losses.append(step.last_loss())
        if i == 0:
            first_grads = step.gradients()     # summed over the ranks
    return dict(master=step.master.numpy(), losses=losses, stats=step.stats(),
                grads=first_grads)


@pytest.mark.parametrize("precision,grad_dtype", [("fp32", "fp32"),
                                                  ("fp16", "fp16"),
                                                  ("fp16", "fp32")])
def test_data_parallel_equals_accumulation(precision, grad_dtype):
    cfg = small_config()
    r0, r1 = distributed.launch(dp_worker, precision, True, nprocs=2,
                                grad_dtype=grad_dtype)
    # Identical summed gradients and weights on every rank, bit for bit.
    for name in r0["grads"]:
        g0, g1 = r0["grads"][name], r1["grads"][name]
        assert np.array_equal(g0, g1), (
            f"{name}: summed gradients differ across ranks at "
            f"{int((g0 != g1).sum())} entries, max {np.abs(g0 - g1).max()}")
    diff = r0["master"] != r1["master"]
    assert not diff.any(), (f"weights differ across ranks at {int(diff.sum())} "
                            f"entries, max {np.abs(r0['master'] - r1['master']).max()}")
    assert r0["losses"] == r1["losses"]

    # One GPU, gradient accumulation over the same two batches per step.
    ref = make_step(cfg, precision, 0)
    ref_losses = []
    for i in range(STEPS):
        ref.accumulate_step(global_batches(cfg, i, 2), LR)
        ref_losses.append(ref.last_loss())
        if i == 0:
            ref_grads = ref.gradients()
    want = ref.master.numpy()
    tol = 1e-5 if precision == "fp32" else 2e-3
    np.testing.assert_allclose(r0["losses"], ref_losses, rtol=tol, atol=tol)
    assert r0["stats"]["steps"] == STEPS

    # The summed gradients of the first step (same weights on both sides):
    # what the exchange itself must get right. Later steps start from weights
    # that AdamW has already moved apart a little (see below).
    g_tol = 1e-5 if grad_dtype == "fp32" else 2e-3
    for name, g in ref_grads.items():
        scale = np.abs(g).max() + 1e-12
        np.testing.assert_allclose(r0["grads"][name], g, rtol=0, atol=g_tol * scale,
                                   err_msg=name)

    # Weights after the AdamW updates. AdamW divides each gradient by its own
    # running size, so a gradient that is pure rounding noise (the attention
    # key bias: softmax ignores a per-row constant, its true gradient is 0)
    # turns a different summation order into a +-lr step. Compare on average.
    moved = np.abs(want - make_step(cfg, precision, 0).master.numpy())
    err = np.abs(r0["master"] - want)
    worst = int(err.argmax())
    worst_name = max((o, n) for n, o in ref.offsets.items() if o <= worst)[1]
    assert err.mean() <= 1e-2 * moved.mean(), (err.mean(), moved.mean(), worst_name)
