"""One-call eager path for the fused operator.

The point of this module is that tests and benchmarks share *one* staging
sequence.  Getting the staging wrong -- building a second copy of the registered
Host pool, or building the Hot image before the mapping exists -- is what turns a
correctness failure into an allocator failure, so the sequence is written once
here instead of being re-derived per script.

Order matters and is not incidental:

1. build the plan on the host, keep the CPU copy (the oracle needs it);
2. build the Hot image on the device **before** registering the Host pool, so
   the two large allocations do not overlap;
3. register the Host pool and fill it in place -- never ``copy_`` a second 690 MB
   CPU buffer into it;
4. call the kernel, then ``synchronize`` before reading anything back.
"""

from dataclasses import dataclass, field

import torch

from . import cases, workload
from .config import RECORD_BYTES, TOPK
from .kernels import run_full_miss_fused
from .records import MappedHost


@dataclass
class Staged:
    """Everything one eager case needs, with the Host mapping still open."""

    row: dict
    shapes: dict
    ratio: float
    device: torch.device
    q: torch.Tensor
    hot: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    counts: torch.Tensor
    host: MappedHost
    scale: float
    plan_cpu: tuple = field(default=())
    extra: dict = field(default_factory=dict)

    @property
    def hot_rows(self):
        return int(self.hot.shape[0]) * int(self.hot.shape[1])

    @property
    def kwargs(self):
        """Keyword arguments that keep the kernel on the fused full-miss path."""
        return {
            "softmax_scale": self.scale,
            "miss_counts": self.counts,
            "sparse_mode": 3,
            "decode_batch": int(self.q.shape[0]) > 1,
        }

    def host_copy(self):
        """CPU copy of the Live Host rows, for the oracle.

        Only the rows the plan names are ever read, so this copies the pool
        view directly instead of retracing the generator.
        """
        return self.host.tensor.clone()

    def close(self):
        self.host.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def stage(uuid, device=0, *, host_pool=True, row=None):
    """Materialise one workload case.

    ``host_pool=False`` skips the CPU-side Hot image, which a caller that already
    has the device image would otherwise build twice.
    """
    row = workload.find(uuid) if row is None else row
    shapes = workload.shapes_of(row)
    ratio = workload.ratio_of(row)
    torch_device = torch.device(f"npu:{device}")

    src_cpu, dst_cpu, counts_cpu, _ = cases.plan(shapes, "cpu", ratio)
    src = src_cpu.to(torch_device)
    dst = dst_cpu.to(torch_device)
    counts = counts_cpu.to(torch_device)

    hot_flat = cases.build_hot_image(shapes, dst_cpu, device=torch_device)
    hot = hot_flat.view(int(shapes["hot_records"][0]) // 128, 128, 1, RECORD_BYTES)

    host = MappedHost(int(shapes["host_records"][0]), RECORD_BYTES) if host_pool else None
    if host is not None:
        cases.fill_host_pool(shapes, src_cpu, host_target=host.tensor)
    q = cases.build_query(shapes).to(torch_device)
    return Staged(
        row=row, shapes=shapes, ratio=ratio, device=torch_device, q=q, hot=hot,
        src=src, dst=dst, counts=counts, host=host,
        scale=float(workload.shapes_of(row)["softmax_scale"]),
        plan_cpu=(src_cpu, dst_cpu, counts_cpu),
    )


def call(staged, **overrides):
    """Invoke the fused kernel on a staged case."""
    kwargs = staged.kwargs
    kwargs.update(overrides)
    return run_full_miss_fused(
        staged.q, staged.host.device_ptr, int(staged.host.tensor.shape[0]), staged.hot,
        staged.src, staged.dst, **kwargs,
    )


def run_once(uuid, device=0, **overrides):
    """Stage, run and synchronise one case, closing the Host mapping afterwards."""
    staged = stage(uuid, device)
    try:
        out = call(staged, **overrides)
        torch.npu.synchronize()
        return out.clone()
    finally:
        staged.close()


def warm(staged, calls=3):
    """Run the operator a few times so executor and launch caches are populated.

    The first call also refills Hot, so it sees a different Hot state than the
    steady state every later call sees -- comparisons must sample calls >= 2.
    """
    for _ in range(int(calls)):
        call(staged)
    torch.npu.synchronize()


def topk_of(staged):
    """Selection width of a staged case (``TOPK`` in every shipped case)."""
    return int(staged.src.shape[1]) or TOPK
