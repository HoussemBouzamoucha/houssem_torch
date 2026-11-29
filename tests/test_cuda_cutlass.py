"""CUTLASS fused-epilogue GEMMs against NumPy references.
Skipped without a CUDA GPU, or when the library is neither cached nor
buildable (no nvcc).
"""
import numpy as np
import pytest

from houssem_torch.backends.cuda import driver as drv

pytestmark = pytest.mark.skipif(not drv.is_available(),
                                reason="needs CuPy and a CUDA GPU")


@pytest.fixture(scope="module")
def ct():
    from houssem_torch.backends.cuda import cutlass
    if not cutlass.available():
        if cutlass.find_nvcc() is None:
            pytest.skip("no nvcc to build the CUTLASS library")
        cutlass.build()
        cutlass.load()
    return cutlass


def rand(rng, *shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float16)


@pytest.mark.parametrize("tile", [0, 1, 2])
@pytest.mark.parametrize("M", [192, 512])
def test_up_relu_matches_numpy(ct, tile, M):
    rng = np.random.default_rng(tile + M)
    K, N = 64, 256
    h, w, bias = rand(rng, M, K), rand(rng, K, N, scale=0.2), rand(rng, N)
    out = drv.zeros((M, N), np.float16)
    ct.ffn_up_relu(drv.from_numpy(h), drv.from_numpy(w), drv.from_numpy(bias),
                   out, tile=tile)
    ref = np.maximum(h.astype(np.float32) @ w.astype(np.float32)
                     + bias.astype(np.float32), 0.0)
    got = out.numpy().astype(np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)
    assert (got == 0).mean() > 0.2          # ReLU actually cut something


@pytest.mark.parametrize("tile", [0, 1, 2])
@pytest.mark.parametrize("M", [192, 512])
def test_dgrad_relu_mask_matches_numpy(ct, tile, M):
    rng = np.random.default_rng(10 + tile + M)
    K, N, scale = 64, 256, 1.0 / 0.9
    g_y, w_down = rand(rng, M, K), rand(rng, N, K, scale=0.2)
    a = np.maximum(rand(rng, M, N), 0).astype(np.float16)   # ~half zeros
    out = drv.zeros((M, N), np.float16)
    ct.ffn_dgrad_relu(drv.from_numpy(g_y), drv.from_numpy(w_down),
                      drv.from_numpy(a), out, scale=scale, tile=tile)
    ref = (g_y.astype(np.float32) @ w_down.astype(np.float32).T) \
        * (a != 0) * scale
    got = out.numpy().astype(np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)
    assert np.all(got[a == 0] == 0)


def test_rejects_bad_shapes(ct):
    h = drv.zeros((64, 32), np.float16)
    w = drv.zeros((16, 64), np.float16)
    with pytest.raises(ValueError):
        ct.ffn_up_relu(h, w, drv.zeros(64, np.float16),
                       drv.zeros((64, 64), np.float16))


def test_runs_inside_graph_capture(ct):
    """The kernels launch on the current stream, so a graph can record them."""
    rng = np.random.default_rng(3)
    M, K, N = 256, 64, 128
    h = drv.from_numpy(rand(rng, M, K))
    w = drv.from_numpy(rand(rng, K, N, scale=0.2))
    bias = drv.from_numpy(rand(rng, N))
    eager, graphed = (drv.zeros((M, N), np.float16) for _ in range(2))
    ct.ffn_up_relu(h, w, bias, eager)
    stream = drv.Stream(non_blocking=False)
    g = drv.capture(stream, lambda: ct.ffn_up_relu(h, w, bias, graphed))
    assert not graphed.numpy().any()        # recorded, not run
    with stream:
        g.launch()
    stream.synchronize()
    np.testing.assert_array_equal(graphed.numpy(), eager.numpy())


# ---------------------------------------------------------------------------
# Dropout in the forward epilogue
# ---------------------------------------------------------------------------

def seed_buf(value):
    return drv.from_numpy(np.array([value], np.uint32).view(np.int32))


def up(ct, h, w, bias, seed, p, tile=0):
    out = drv.zeros((h.shape[0], w.shape[1]), np.float16)
    ct.ffn_up_relu(h, w, bias, out, seed=seed, p=p, tile=tile)
    return out.numpy().astype(np.float32)


@pytest.mark.parametrize("tile", [0, 1, 2])
def test_up_relu_dropout(ct, tile):
    rng = np.random.default_rng(7)
    M, K, N, p = 384, 64, 512, 0.25
    h = drv.from_numpy(rand(rng, M, K))
    w = drv.from_numpy(rand(rng, K, N, scale=0.2))
    bias = drv.from_numpy(rand(rng, N))
    ref = up(ct, h, w, bias, None, 0.0, tile)
    s1, s2 = seed_buf(123), seed_buf(456)
    a = up(ct, h, w, bias, s1, p, tile)
    pos = ref > 1e-2
    kept = a[pos] != 0
    assert abs(kept.mean() - (1 - p)) < 0.02, kept.mean()
    np.testing.assert_allclose(a[pos][kept], ref[pos][kept] / (1 - p),
                               rtol=2e-3, atol=2e-3)
    assert np.all(a[ref == 0] == 0)
    np.testing.assert_array_equal(up(ct, h, w, bias, s1, p, tile), a)
    b = up(ct, h, w, bias, s2, p, tile)
    assert ((a != 0) != (b != 0)).mean() > 0.1      # another seed, other mask
    # Neighbouring draws are independent (a bad hash key would repeat the
    # mask across lanes, threads or rows): P(both kept) = (1-p)^2.
    keep = a != 0
    for di, dj in ((0, 1), (0, 8), (1, 0), (8, 0), (0, 128), (128, 0)):
        both = pos[: M - di, : N - dj] & pos[di:, dj:]
        k2 = keep[: M - di, : N - dj] & keep[di:, dj:]
        assert abs(k2[both].mean() - (1 - p) ** 2) < 0.03, (di, dj)


def test_dropout_seed_is_read_at_run_time(ct):
    """The seed comes from device memory: a recorded graph replays with the
    seed the buffer holds at launch."""
    rng = np.random.default_rng(8)
    M, K, N, p = 256, 64, 256, 0.5
    h = drv.from_numpy(rand(rng, M, K))
    w = drv.from_numpy(rand(rng, K, N, scale=0.2))
    bias = drv.from_numpy(np.abs(rand(rng, N)) + np.float16(1.0))  # all > 0
    seed = seed_buf(1)
    out = drv.zeros((M, N), np.float16)
    stream = drv.Stream(non_blocking=False)
    g = drv.capture(stream, lambda: ct.ffn_up_relu(h, w, bias, out, seed=seed,
                                                   p=p))
    masks = []
    for value in (1, 2, 1):
        seed.copy_from(np.array([value], np.uint32).view(np.int32))
        with stream:
            g.launch()
        stream.synchronize()
        masks.append(out.numpy() != 0)
    np.testing.assert_array_equal(masks[0], masks[2])
    assert (masks[0] != masks[1]).mean() > 0.3


# ---------------------------------------------------------------------------
# In the TrainStep
# ---------------------------------------------------------------------------

def test_train_step_matches_plain_without_dropout(ct):
    from tests.test_cuda_train_step import (assert_grads_close, batch, build,
                                            small_config)
    cfg = small_config(d_ff=96)
    _, plain = build(cfg, precision="fp16")
    _, fused = build(cfg, precision="fp16", cutlass_ffn=True)
    assert set(fused.cutlass_plan) == {"enc", "dec"}
    assert all("u" not in s.bufs for st in (fused.enc, fused.dec)
               for s in st.subs)
    assert not fused.grad.numpy().any()             # planning left nothing
    b = batch(cfg)
    plain.forward_backward(*b)
    fused.forward_backward(*b)
    assert fused.last_loss() == pytest.approx(plain.last_loss(), rel=2e-3)
    assert_grads_close(fused.gradients(), plain.gradients(), 2e-2)


@pytest.mark.parametrize("cutlass_ffn", [True, False])
def test_train_step_dropout_gradients_match_finite_differences(ct, cutlass_ffn):
    """Dropout on: the gradient must be the derivative of the step's own
    loss under the same masks (the forward mask is a hash of the seed, the
    backward reads it back from a != 0). fp16 (CUTLASS needs it): the loss
    carries ~1e-3 of rounding noise, so measure along the gradient itself,
    where the derivative is |g|, not along a random direction (~|g|/sqrt(n),
    lost in the noise). The plain fp16 step is the control."""
    from tests.test_cuda_train_step import batch, build, small_config
    cfg = small_config(d_ff=96, dropout=0.2)
    _, step = build(cfg, precision="fp16", cutlass_ffn=cutlass_ffn,
                    init_scale=1.0)

    def loss_at(flat):
        step.master.copy_from(flat)
        step.work.copy_from(flat)
        step._rng = np.random.default_rng(123)
        step.forward_backward(*batch(cfg))
        return step.last_loss()

    p0 = step.master.numpy()
    loss_at(p0)
    g = step.grad.numpy() / float(step.scalars[0:1].numpy()[0])
    assert np.isfinite(g).all() and np.abs(g).max() > 0
    gnorm = float(np.linalg.norm(g))
    v = g / gnorm
    for eps in (2e-2, 5e-2):
        fd = (loss_at(p0 + eps * v) - loss_at(p0 - eps * v)) / (2 * eps)
        assert fd == pytest.approx(gnorm, rel=1e-1), (eps, fd, gnorm)
    # Only the FFN weights: the CUTLASS path's own gradients.
    ffn = np.zeros_like(g)
    for name in step.names:
        if ".ffn.up." in name:
            o = step.offsets[name]
            n = int(np.prod(step.shapes[name]))
            ffn[o:o + n] = g[o:o + n]
    fnorm = float(np.linalg.norm(ffn))
    assert fnorm > 0
    fd = (loss_at(p0 + 5e-2 * ffn / fnorm)
          - loss_at(p0 - 5e-2 * ffn / fnorm)) / 1e-1
    assert fd == pytest.approx(fnorm, rel=1.5e-1), (fd, fnorm)


def test_train_step_with_graphs_matches_eager(ct):
    from tests.test_cuda_train_step import batch, build, small_config
    cfg = small_config(d_ff=96, dropout=0.1, attention_bias=False)
    data = [batch(cfg, s) for s in range(6)]
    _, eager = build(cfg, precision="fp16", cutlass_ffn=True)
    _, graph = build(cfg, precision="fp16", cutlass_ffn=True, cuda_graphs=True)
    first = eager.evaluate(*data[0])
    for b in data * 3:
        eager(*b, lr=3e-3)
        graph(*b, lr=3e-3)
        assert graph.last_loss() == pytest.approx(eager.last_loss(), rel=1e-2)
    assert ("fb", False) in graph._graphs
    assert eager.evaluate(*data[0]) < first


def test_cutlass_ffn_rejects_unsupported(ct):
    from tests.test_cuda_train_step import build, small_config
    with pytest.raises(ValueError):
        build(small_config(), precision="fp32", cutlass_ffn=True)
    with pytest.raises(ValueError):
        build(small_config(activation="gelu"), precision="fp16",
              cutlass_ffn=True)
