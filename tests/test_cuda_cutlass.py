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
