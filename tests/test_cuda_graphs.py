"""CUDA Graphs for the training step: a graph-replayed step must train
exactly like an eager one (same dropout masks, learning rates, loss
normalisers), for plain, accumulated and bucketed steps.
Skipped without CuPy and a CUDA GPU.
"""
import numpy as np
import pytest

from houssem_torch.backends.cuda import driver

pytestmark = pytest.mark.skipif(not driver.is_available(),
                                reason="needs CuPy and a CUDA GPU")

from tests.test_cuda_train_step import (B, S, T, batch, bucketed,  # noqa: E402
                                        build, short_batch, small_config)


def assert_states_close(a, b, rtol=1e-4, atol=1e-5):
    got, ref = a.state_dict(), b.state_dict()
    for k in ref:   # float atomics (bias gradients, loss): rounding only
        np.testing.assert_allclose(got[k], ref[k], rtol=rtol, atol=atol,
                                   err_msg=k)


def lrs(n):
    return [3e-3 * (i + 1) / n for i in range(n)]   # a changing schedule


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_graph_steps_match_eager_steps(precision):
    """Dropout on, a new batch, learning rate and token count every step:
    all of them reach the replayed kernels through device memory."""
    cfg = small_config(dropout=0.2, attention_bias=False)
    data = [batch(cfg, s) for s in range(6)]
    _, eager = build(cfg, precision=precision, cuda_graphs=False)
    _, graph = build(cfg, precision=precision, cuda_graphs=True)
    losses = {"eager": [], "graph": []}
    for b, lr in zip(data, lrs(len(data))):
        for name, step in (("eager", eager), ("graph", graph)):
            step(*b, lr=lr)
            losses[name].append(step.last_loss())
    # 1st call eager, 2nd records + replays, later ones replay.
    assert set(graph._graphs) == {("fb", False), "update"}
    assert not eager._graphs
    rel = 2e-3 if precision == "fp16" else 1e-5
    np.testing.assert_allclose(losses["graph"], losses["eager"], rtol=rel)
    assert graph.stats()["steps"] == eager.stats()["steps"] == len(data)
    if precision == "fp32":
        assert_states_close(graph, eager)
    else:
        assert_states_close(graph, eager, rtol=1e-2, atol=1e-3)


def test_queued_graph_steps_match_synchronized_ones():
    """Replays queued back to back (no host sync between steps) use each
    step's own uploads: the two-slot staging must not be overwritten early."""
    cfg = small_config(dropout=0.1, attention_bias=False)
    data = [batch(cfg, s) for s in range(8)]
    _, queued = build(cfg, cuda_graphs=True)
    _, synced = build(cfg, cuda_graphs=True)
    for b, lr in zip(data, lrs(len(data))):
        queued(*b, lr=lr)
        synced(*b, lr=lr)
        synced.last_loss()
    assert queued.last_loss() == pytest.approx(synced.last_loss(), rel=1e-5)
    assert_states_close(queued, synced)


def test_graph_accumulation_matches_eager():
    """Accumulation records a second forward + backward graph (no gradient
    zeroing); different token totals per step reach the loss kernel."""
    cfg = small_config(dropout=0.1, attention_bias=False)
    _, eager = build(cfg, cuda_graphs=False)
    _, graph = build(cfg, cuda_graphs=True)
    for s, lr in zip(range(4), lrs(4)):
        micro = [batch(cfg, 2 * s), short_batch(cfg, 2 * s + 1)]
        eager.accumulate_step(micro, lr=lr)
        graph.accumulate_step(micro, lr=lr)
        assert graph.last_loss() == pytest.approx(eager.last_loss(), rel=1e-5)
    assert set(graph._graphs) == {("fb", False), ("fb", True), "update"}
    assert_states_close(graph, eager)


def test_graph_bucketed_training_matches_eager():
    """One graph per bucket shape, all over the shared activation block."""
    cfg = small_config(dropout=0.1, attention_bias=False)
    data = [short_batch(cfg, s) if s % 2 else batch(cfg, s) for s in range(8)]
    eager = bucketed(cfg, [(4, 3), (S, T)], precision="fp32", cuda_graphs=False)
    graph = bucketed(cfg, [(4, 3), (S, T)], precision="fp32", cuda_graphs=True)
    for b, lr in zip(data, lrs(len(data))):
        eager(*b, lr=lr)
        graph(*b, lr=lr)
    for shape in graph.buckets:
        assert ("fb", False) in graph.steps[shape]._graphs, shape
    assert graph.last_loss() == pytest.approx(eager.last_loss(), rel=1e-5)
    assert_states_close(graph, eager)
    src, tgt_in, tgt_out = short_batch(cfg)
    assert graph.evaluate(src, tgt_in, tgt_out) == \
        pytest.approx(eager.evaluate(src, tgt_in, tgt_out), rel=1e-5)


def test_evaluate_between_graph_steps():
    """Evaluation runs eagerly on the step's stream and sees the weights
    the replayed updates wrote."""
    cfg = small_config(dropout=0.2)
    _, graph = build(cfg, precision="fp16", cuda_graphs=True)
    _, eager = build(cfg, precision="fp16", cuda_graphs=False)
    src, tgt_in, tgt_out = batch(cfg)
    first = graph.evaluate(src, tgt_in, tgt_out)
    for _ in range(20):
        graph(src, tgt_in, tgt_out, lr=3e-3)
        eager(src, tgt_in, tgt_out, lr=3e-3)
        assert graph.evaluate(src, tgt_in, tgt_out) == pytest.approx(
            eager.evaluate(src, tgt_in, tgt_out), rel=1e-2)
    assert graph.evaluate(src, tgt_in, tgt_out) < 0.7 * first


def test_profiler_runs_graph_steps_eagerly():
    cfg = small_config()
    _, step = build(cfg, cuda_graphs=True)
    b = batch(cfg)
    for _ in range(3):
        step(*b, lr=1e-3)
    with driver.Profiler() as prof:
        step(*b, lr=1e-3)
    assert any(r.name == "adamw" for r in prof.records())


def test_environment_switch(monkeypatch):
    cfg = small_config()
    monkeypatch.setenv("HT_CUDA_GRAPH", "1")
    _, on = build(cfg)
    monkeypatch.setenv("HT_CUDA_GRAPH", "0")
    _, off = build(cfg)
    assert on.cuda_graphs and not off.cuda_graphs
    assert on.with_shape(B, 4, 3).cuda_graphs
