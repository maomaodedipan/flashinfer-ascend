"""Mixed-quant sparse flash attention fused with the Hot-cache gather.

The operator: one CATLASS DSL launch takes a HiSparse compact miss plan, gathers
the missing packed KV records from the registered Host pool into the NPU Hot
cache, and attends over the full ``topk`` selection with ``quant_mode=2`` FP8 KV.

Module map (import what you need; the package root stays dependency-free so the
workload and the oracle can be read without torch or an NPU):

==========================  ====================================================
``config``                  record layout, top-k, pool arithmetic, tolerance
``records``                 pack/decode 656-byte records, register the Host pool
``workload``                the frozen 34-case workload (stdlib only)
``cases``                   deterministic input builders
``oracle``                  Torch reference (refill + QSFA)
``kernel``                  the CATLASS DSL kernel itself
``kernels``                 the stable entry-point surface
``eager``                   one-call staging + launch (the non-graph path)
``graph``                   capture/replay (the graph path)
``tests``                   correctness harness, kernel vs oracle
``conformance``             graph-contract tests
``bench``                   eager-vs-graph timing
==========================  ====================================================

The operators, kernel surfaces and harnesses are imported lazily: importing this
package must not pull in torch, torch_npu or catlass, because the workload, the
record layout and the config are needed by host-only tooling.
"""

__all__ = ["bench", "cases", "config", "conformance", "eager", "graph", "kernels",
           "oracle", "records", "tests", "workload"]

_KERNEL_MODULES = frozenset({"kernels", "eager", "graph", "tests", "conformance", "bench"})


def __getattr__(name):
    """Import submodules on demand, keeping the root import dependency-free."""
    if name in __all__:
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
