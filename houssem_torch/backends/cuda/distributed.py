"""Data-parallel training on the GPUs of one machine (NCCL).

One process per GPU, as with torchrun: each process drives its own GPU from
its own Python interpreter, so host-side launch work runs in parallel. The
processes exchange gradients with NCCL (through CuPy's bindings).

    from houssem_torch.backends.cuda import distributed

    def worker(ctx, data_path):             # runs once per GPU
        step = TrainStep(model, ..., device=ctx.rank)   # same init everywhere
        step.data_parallel(ctx)
        for i in range(n_steps):
            batches = global_batches(i)     # one batch per rank, same on all
            src, tgt_in, tgt_out = batches[ctx.rank]
            step.forward_backward(src, tgt_in, tgt_out,
                                  tokens=distributed.target_tokens(batches, pad))
            step.update(lr)
        return result                       # picklable; launch returns them

    if __name__ == "__main__":
        results = distributed.launch(worker, "data.npz", nprocs=2)

Every rank must make the same calls in the same order (each update is a
collective). The worker function must be importable (defined at module
level), and the launching script must guard its own work with
`if __name__ == "__main__":`, since each process imports it again.
"""
from __future__ import annotations

import multiprocessing as mp
import traceback

import numpy as np

from houssem_torch.backends.cuda import driver as drv


def device_count() -> int:
    if not drv.is_available():
        return 0
    import cupy
    return cupy.cuda.runtime.getDeviceCount()


def nccl_available() -> bool:
    try:
        from cupy.cuda import nccl  # noqa: F401
        return True
    except Exception:  # noqa: BLE001  (ImportError or a missing library)
        return False


def target_tokens(batches, pad) -> int:
    """Non-padding target tokens of all ranks' batches together: the loss
    normaliser that makes the data-parallel step equal to one big batch."""
    return max(sum(int((np.asarray(b[2]) != pad).sum()) for b in batches), 1)


class Context:
    """This process's place in the group: rank (also its GPU), world size,
    and collectives on the current stream.

    grad_dtype: "fp16" sends gradients as half precision (half the bytes;
        overflow becomes inf, which the loss scaler skips like any other),
        "fp32" sends them unchanged.
    """

    def __init__(self, rank: int, world: int, comm, grad_dtype: str = "fp16"):
        if grad_dtype not in ("fp16", "fp32"):
            raise ValueError("grad_dtype must be 'fp16' or 'fp32'")
        self.rank, self.world, self.comm = rank, world, comm
        self.grad_dtype = grad_dtype

    @staticmethod
    def _nccl_type(dtype):
        from cupy.cuda import nccl
        return {np.dtype(np.float32): nccl.NCCL_FLOAT32,
                np.dtype(np.float16): nccl.NCCL_FLOAT16,
                np.dtype(np.int32): nccl.NCCL_INT32}[np.dtype(dtype)]

    def all_reduce(self, buf: drv.Buffer) -> None:
        """In-place sum of `buf` over all ranks, queued on the current stream."""
        from cupy.cuda import nccl
        self.comm.allReduce(buf.ptr, buf.ptr, buf.size, self._nccl_type(buf.dtype),
                            nccl.NCCL_SUM, drv._current_stream_ptr())

    def broadcast(self, buf: drv.Buffer, root: int = 0) -> None:
        """Overwrite `buf` with rank `root`'s, queued on the current stream."""
        self.comm.broadcast(buf.ptr, buf.ptr, buf.size, self._nccl_type(buf.dtype),
                            root, drv._current_stream_ptr())

    def barrier(self) -> None:
        """Wait until every rank gets here (and its queued work is done)."""
        x = drv.zeros(1, np.float32)
        self.all_reduce(x)
        drv.synchronize()


def _entry(rank, world, uid, grad_dtype, fn, args, queue):
    try:
        drv.set_device(rank)
        from cupy.cuda import nccl
        comm = nccl.NcclCommunicator(world, uid, rank)
        result = fn(Context(rank, world, comm, grad_dtype), *args)
        drv.synchronize()
        queue.put((rank, "ok", result))
    except BaseException:  # noqa: BLE001  (report every failure to the parent)
        queue.put((rank, "error", traceback.format_exc()))
        raise


def launch(fn, *args, nprocs: int | None = None, grad_dtype: str = "fp16"):
    """Run fn(ctx, *args) in `nprocs` processes, one per GPU (default: every
    GPU), and return their return values by rank. Raises if any fails."""
    if not nccl_available():
        raise RuntimeError("NCCL is not available through CuPy")
    nprocs = device_count() if nprocs is None else int(nprocs)
    if nprocs < 1 or nprocs > device_count():
        raise ValueError(f"nprocs={nprocs}, but {device_count()} GPUs are visible")
    from cupy.cuda import nccl
    uid = nccl.get_unique_id()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_entry, daemon=False,
                         args=(r, nprocs, uid, grad_dtype, fn, args, queue))
             for r in range(nprocs)]
    for p in procs:
        p.start()
    results, errors = {}, {}
    for _ in range(nprocs):
        rank, status, value = queue.get()
        if status == "ok":
            results[rank] = value
        else:
            errors[rank] = value
            break                   # the others may wait on it forever
    if errors:
        for p in procs:
            if p.is_alive():
                p.terminate()
    for p in procs:
        p.join()
    if errors:
        rank, tb = next(iter(errors.items()))
        raise RuntimeError(f"rank {rank} failed:\n{tb}")
    return [results[r] for r in range(nprocs)]
