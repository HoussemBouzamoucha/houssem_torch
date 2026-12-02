"""Contract-built engines and checkpoints on the GPU.

* A restored checkpoint holds exactly the saved state (weights, AdamW
  moments, step count, loss scale, dropout random state).
* N steps + save + resume + M steps trains like N + M steps straight
  (plain, bucketed, CUDA-graph and fp16 steps), also into new buckets.
* The engine built from a contract runs the kernels `plan` announces.
Skipped without CuPy and a CUDA GPU (the two-GPU test needs two and NCCL).
"""
import numpy as np
import pytest

from houssem_torch.backends.cuda import distributed, driver

pytestmark = pytest.mark.skipif(not driver.is_available(),
                                reason="needs CuPy and a CUDA GPU")

from houssem_torch.backends.cuda import engine  # noqa: E402
from houssem_torch.contract import Contract  # noqa: E402

B, S, T = 3, 7, 5


def contract(batches=((B, S, T),), precision="fp16", dropout=0.1, **model):
    m = dict(vocab_size=61, d_model=64, n_heads=4, d_ff=96,
             n_encoder_layers=2, n_decoder_layers=2, dropout=dropout,
             max_len=16, label_smoothing=0.1)
    m.update(model)
    return Contract.from_dict({"model": m, "batches": [list(b) for b in batches],
                               "precision": precision,
                               "optimizer": {"max_grad_norm": 1.0},
                               "loss_scale": {"init": 1024,
                                              "growth_interval": 2},
                               "seed": 5})


def batch(seed, vocab=61, rows=B, s=S, t=T, s_used=None, t_used=None):
    rng = np.random.default_rng(seed)
    src = rng.integers(3, vocab, (rows, s))
    tgt = rng.integers(3, vocab, (rows, t + 1))
    s_used, t_used = s_used or s, t_used or t
    src[:, s_used:] = 0
    src[0, s_used - 2:] = 0
    tgt[:, t_used:] = 0             # tgt_in uses t_used columns
    tgt[1, 3:] = 0
    tgt[:, 0] = 1
    return src, tgt[:, :-1], tgt[:, 1:]


def lr(i):
    return 2e-3 * (i + 1) / 8


def train(step, seeds, **kw):
    losses = []
    for i in seeds:
        step(*batch(i, **kw), lr=lr(i))
        losses.append(step.last_loss())
    return losses


def assert_trained_alike(got, want, start):
    """Weights after the same steps, up to float atomics (bias gradients):
    AdamW turns rounding-only gradients into +-lr steps, so compare the
    error with how far training moved the weights, on average."""
    g, w, s0 = (np.concatenate([a[k].ravel() for k in sorted(a)])
                for a in (got.state_dict(), want.state_dict(), start))
    moved = np.abs(w - s0).mean()
    assert np.abs(g - w).mean() <= 2e-2 * moved, (np.abs(g - w).mean(), moved)


def test_restore_is_exact(tmp_path):
    c = contract()
    a = engine.build(c)
    train(a, range(3))
    path = tmp_path / "ck.npz"
    engine.save(a, path, extra={"step": 3, "data": [1, 2]})
    b = engine.build(c)
    assert engine.load(b, path) == {"step": 3, "data": [1, 2]}
    (arr_a, meta_a), (arr_b, meta_b) = a.engine_state(), b.engine_state()
    for part in arr_a:
        for k in arr_a[part]:
            assert np.array_equal(arr_a[part][k], arr_b[part][k]), (part, k)
    assert meta_a == meta_b
    np.testing.assert_array_equal(a.work.numpy(), b.work.numpy())
    assert b.stats()["steps"] == 3
    # Same dropout masks next: the same batch gives the same loss.
    a.forward_backward(*batch(10))
    b.forward_backward(*batch(10))
    assert a.last_loss() == pytest.approx(b.last_loss(), rel=1e-3)


@pytest.mark.parametrize("precision,graphs", [("fp16", False), ("fp32", False),
                                              ("fp16", True)])
def test_resume_equals_straight_run(tmp_path, precision, graphs):
    c = contract(precision=precision)
    straight = engine.build(c, cuda_graphs=graphs)
    start = straight.state_dict()
    want = train(straight, range(6))

    first = engine.build(c, cuda_graphs=graphs)
    got = train(first, range(3))
    path = tmp_path / "ck.npz"
    engine.save(first, path, extra={"next": 3})
    del first
    resumed, extra = engine.resume(path, cuda_graphs=graphs)
    got += train(resumed, range(extra["next"], 6))

    tol = 2e-3 if precision == "fp16" else 1e-5
    np.testing.assert_allclose(got, want, rtol=tol)
    s, r = straight.stats(), resumed.stats()
    assert r["steps"] == s["steps"] == 6
    assert r["loss_scale"] == s["loss_scale"]   # growth every 2 good steps
    if precision == "fp16":
        assert r["loss_scale"] > 1024
    assert_trained_alike(resumed, straight, start)


def test_bucketed_resume_into_new_buckets(tmp_path):
    """Save from a bucketed engine, resume with other buckets (same model):
    only the model is bound to the checkpoint. Dropout off: its masks
    depend on positions, so the same batch on another bucket width draws
    other masks."""
    c = contract(batches=[(B, 4, 3), (B, S, T)], dropout=0.0)
    a = engine.build(c)
    assert len(a.steps) == 2
    short = dict(s_used=4, t_used=3)
    train(a, range(2), **short)
    train(a, range(2, 4))
    path = tmp_path / "ck.npz"
    engine.save(a, path)
    c2 = contract(batches=[(B, 5, 4), (B, S, T), (6, S, T)], dropout=0.0)
    b, extra = engine.resume(path, contract=c2)
    assert extra is None and set(b.steps) == {(B, 5, 4), (B, S, T), (6, S, T)}
    assert b.stats()["steps"] == 4
    ref = engine.build(c)
    engine.load(ref, path)
    for step in (b, ref):
        train(step, range(4, 6), **short)
    np.testing.assert_allclose(b.last_loss(), ref.last_loss(), rtol=2e-3)


def test_precision_change_and_model_mismatch(tmp_path):
    path = tmp_path / "ck.npz"
    a = engine.build(contract(precision="fp16"))
    train(a, range(3))
    engine.save(a, path)
    b = engine.build(contract(precision="fp32"))
    engine.load(b, path)
    assert b.stats()["loss_scale"] == 1.0 and b.stats()["steps"] == 3
    np.testing.assert_array_equal(b.master.numpy(), a.master.numpy())
    with pytest.raises(ValueError, match="d_ff"):
        engine.load(engine.build(contract(d_ff=128)), path)
    with pytest.raises(ValueError, match="n_heads"):
        engine.load(engine.build(contract(n_heads=2)), path)
    # Training-only settings may change between runs (e.g. less dropout).
    c = engine.build(contract(dropout=0.0, label_smoothing=0.0))
    engine.load(c, path)
    assert c.stats()["steps"] == 3


def test_start_from_given_weights():
    """build(weights=...) starts from the project's weights, fresh optimizer."""
    import houssem_torch as ht
    from houssem_torch.models import Transformer
    c = contract()
    ht.manual_seed(123)
    w = Transformer(c.model).state_dict()
    step = engine.build(c, weights=w)
    got = step.state_dict()
    for k in w:
        np.testing.assert_array_equal(got[k], w[k])
    np.testing.assert_array_equal(
        step.work.numpy(), step.master.numpy().astype(np.float16))
    assert step.stats()["steps"] == 0
    with pytest.raises(ValueError, match="missing"):
        step.load_state_dict({k: v for k, v in list(w.items())[1:]})


def test_engine_runs_the_planned_kernels():
    """Long sentences with head size 128 and short ones with head size 128:
    the built engine uses exactly the kernels plan() announced (flash for
    the long bucket, whole-sequence for the short one), and trains."""
    c = contract(batches=[(2, 80, 72), (4, 16, 16)], d_model=128, n_heads=1,
                 max_len=96, vocab_size=64)
    p = engine.plan(c)
    assert p.fast, str(p)
    assert p.shapes[(2, 80, 72)] == ["flash"] * 3
    assert p.shapes[(4, 16, 16)] == ["whole"] * 3
    step = engine.build(c)
    for shape, paths in p.shapes.items():
        st = step.steps[shape]
        kinds = [st.k_attn[(shape[1], shape[1], 0)].kind,
                 st.k_attn[(shape[2], shape[2], 1)].kind,
                 st.k_attn[(shape[2], shape[1], 0)].kind]
        assert kinds == paths, shape
    losses = train(step, range(3), vocab=64, rows=2, s=80, t=72)
    losses += train(step, range(3), vocab=64, rows=4, s=16, t=16)
    assert np.all(np.isfinite(losses))


def test_strict_build_rejects_lost_fast_paths():
    c = contract(d_model=96, n_heads=2)     # head size 48: unfused attention
    assert not engine.plan(c).fast
    with pytest.raises(ValueError, match="strict"):
        engine.build(c, strict=True)
    with pytest.raises(ValueError, match="set by the contract"):
        engine.build(contract(), seed=1)


# ---------------------------------------------------------------------------
# Two GPUs: save on rank 0, resume on both
# ---------------------------------------------------------------------------

def dp_resume_worker(ctx, c_dict, path, phase):
    c = Contract.from_dict(c_dict)
    if phase == "first":
        step = engine.build(c, device=ctx.rank)
        step.data_parallel(ctx)
    else:
        step = engine.build(c, device=ctx.rank)
        step.data_parallel(ctx)
        engine.load(step, path)
    seeds = range(2) if phase == "first" else range(2, 4)
    for i in seeds:
        batches = [batch(10 * i + r) for r in range(ctx.world)]
        step.forward_backward(*batches[ctx.rank],
                              tokens=distributed.target_tokens(batches, 0))
        step.update(lr(i))
    if phase == "first" and ctx.rank == 0:
        engine.save(step, path, extra={"next": 2})
    ctx.barrier()
    return dict(master=step.master.numpy(), stats=step.stats())


@pytest.mark.skipif(distributed.device_count() < 2
                    or not distributed.nccl_available(),
                    reason="needs two CUDA GPUs and NCCL")
def test_data_parallel_resume(tmp_path):
    c = contract().to_dict()
    path = str(tmp_path / "ck.npz")
    distributed.launch(dp_resume_worker, c, path, "first", nprocs=2)
    assert engine.read_checkpoint(path)["extra"] == {"next": 2}
    r0, r1 = distributed.launch(dp_resume_worker, c, path, "second", nprocs=2)
    assert np.array_equal(r0["master"], r1["master"])   # ranks stay identical
    assert r0["stats"]["steps"] == r1["stats"]["steps"] == 4


def test_export_and_load_final_model(tmp_path):
    c = contract()
    step = engine.build(c)
    train(step, range(4))
    want = step.state_dict()
    for dtype in ("fp32", "fp16"):
        path = tmp_path / f"model_{dtype}.npz"
        engine.export(step, path, dtype=dtype, extra={"note": dtype})
        m = engine.read_model(path)
        assert m["contract"] == c and m["extra"] == {"note": dtype}
        for k in want:
            if dtype == "fp32":
                np.testing.assert_array_equal(m["weights"][k], want[k])
            else:
                np.testing.assert_array_equal(
                    m["weights"][k], want[k].astype(np.float16).astype(np.float32))
    ck = tmp_path / "ck.npz"
    engine.save(step, ck)
    assert (tmp_path / "model_fp16.npz").stat().st_size < ck.stat().st_size / 4
    # An fp16 export evaluates like the engine it came from (the fp16
    # engine computes with these very weights).
    m = engine.read_model(tmp_path / "model_fp16.npz")
    again = engine.build(m["contract"], weights=m["weights"])
    b = batch(50)
    assert again.evaluate(*b) == pytest.approx(step.evaluate(*b), rel=1e-3)
    model = engine.cpu_model(tmp_path / "model_fp32.npz")
    for k, v in model.state_dict().items():
        np.testing.assert_array_equal(v, want[k])


def test_save_keep_last(tmp_path):
    step = engine.build(contract())
    for i in range(1, 6):
        train(step, [i])
        engine.save(step, tmp_path / f"ckpt_step{i}.npz", extra={"step": i},
                    keep_last=2)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["ckpt_step4.npz",
                                                          "ckpt_step5.npz"]
    assert engine.read_checkpoint(tmp_path / "ckpt_step5.npz")["extra"] == {"step": 5}
