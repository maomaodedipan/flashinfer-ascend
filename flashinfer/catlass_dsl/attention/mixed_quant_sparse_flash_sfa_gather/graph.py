"""NPU-graph support: capture the fused operator once, replay with fresh contents.

A captured graph bakes every device address it saw at capture time.  The contract
the engine must therefore honour is **same tensors, fresh contents**: rewriting
``q``, ``hot`` or the plan *in place* is picked up by replay, while swapping an
input's storage has to be refused rather than silently replayed against the old
address.

Two consequences worth knowing before using this:

* The registered Host address is part of the graph, so the ``MappedHost`` used at
  capture must stay alive for the graph's whole life.  :class:`GraphOperator`
  keeps it and tears the graph down before unregistering it.
* The operator refills Hot, so the first eager call after staging sees a
  different Hot state than later calls.  All equalities here are against the
  *steady state* (calls >= 2), never against the first call.

:func:`capture` stages a case and captures it in one go.  Callers that already
staged a case -- the conformance and benchmark harnesses both do, because they
need the eager numbers too -- must use :func:`capture_staged`.  Staging twice
would hold two registered Host pools and two Hot images at once, which is ~1 GB
at ``T=240`` and enough to fail before any check runs.

``GraphCapability`` note: this operator *is* capturable and the tests prove it,
so it must not be registered as ``NOT_CAPTURABLE``.  See ``README.md``.
"""

from dataclasses import dataclass

import torch

from . import eager as eager_ops
from .kernels import GraphRun, capture_full_miss_graph


@dataclass
class GraphOperator:
    """A captured ``run_full_miss_fused`` plus the staging that keeps it valid."""

    run: GraphRun
    staged: eager_ops.Staged

    @property
    def output(self):
        return self.run.output

    @property
    def hot(self):
        return self.staged.hot

    def replay(self, *, sync=True):
        """Replay the graph and return the captured output buffer.

        Replay reuses the output tensor, so a caller that needs independent
        results must clone it.
        """
        out = self.run.replay()
        if sync:
            torch.npu.synchronize()
        return out

    __call__ = replay

    def check_inputs(self, **tensors):
        """Raise if any named tensor no longer points at its captured storage."""
        return self.run.check_inputs(**tensors)

    def close(self):
        # The graph references the mapping's device address, so it must be torn
        # down before the mapping is unregistered.
        self.run = None
        self.staged.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def capture_staged(staged, *, warmup=0, pool=None):
    """Capture an already-staged case.

    ``run_full_miss_fused`` is capture-safe: it resolves the live stream and
    submits exactly one kernel launch with no host/device wait inside, which is
    why the whole operator fits in one graph instead of forcing a break.

    ``warmup=0`` is correct when the caller already ran the operator -- the
    conformance and benchmark harnesses warm first -- because lowering, executor
    and per-pointer output caches are populated and the capture contains only the
    launch.  A fresh case needs ``warmup >= 1`` or capture swallows compilation.
    """
    run = capture_full_miss_graph(
        staged.q, staged.host.device_ptr, int(staged.host.tensor.shape[0]),
        staged.hot, staged.src, staged.dst, warmup=warmup, pool=pool, **staged.kwargs,
    )
    return GraphOperator(run=run, staged=staged)


def capture(uuid, device=0, *, warmup=3, pool=None):
    """Stage one case and capture it.  Closes the staging if capture fails."""
    staged = eager_ops.stage(uuid, device)
    try:
        return capture_staged(staged, warmup=warmup, pool=pool)
    except Exception:
        staged.close()
        raise
