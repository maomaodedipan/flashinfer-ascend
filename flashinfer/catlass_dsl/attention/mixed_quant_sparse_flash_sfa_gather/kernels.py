"""CATLASS DSL entry points for the fused gather + QSFA kernel.

The kernel body lives in :mod:`kernel` because it is 3000 lines of DSL that is
generated and reviewed as a unit; this module is the stable surface the rest of
the package (and the tests) call.

Two entry points:

``run``
    The production-shaped ``quant_mode=2`` dispatcher.  Takes TND BF16 queries,
    paged FP8 KV and logical top-k indices, and does attention only.
``run_full_miss_fused``
    The fused entry: consumes a compact miss plan, gathers the missing rows from
    the registered Host pool into Hot, then attends over the full ``topk``.  This
    is the operator this package is about.

Both are re-exported as-is; the kernel resolves its launch, executor cache and
``NPUGraph`` support internally.
"""

from .config import MAX_HEADS, NPU_ARCH, Q_TILE, TOLERANCE
from .kernel import (
    HEAD_DIM,
    KV_BLOCK,
    GraphRun,
    capture_full_miss_graph,
    capture_graph,
    run,
    run_full_miss_fused,
    sparse_flash_mla_quant_mode2_kernel,
)

__all__ = [
    "HEAD_DIM",
    "KV_BLOCK",
    "MAX_HEADS",
    "NPU_ARCH",
    "Q_TILE",
    "TOLERANCE",
    "GraphRun",
    "capture_full_miss_graph",
    "capture_graph",
    "run",
    "run_full_miss_fused",
    "sparse_flash_mla_quant_mode2_kernel",
]
