#!/usr/bin/env python3
"""Eager-vs-graph benchmark for the fused operator.

For each case the script captures a graph, then times on the same card in
alternating order:

* ``eager`` -- ``run_full_miss_fused`` including its per-call host work (head
  padding copy, output allocation is cached, DLPack binding, launch);
* ``graph`` -- one ``graph.replay()``, i.e. the same device work with the host
  sequence already recorded.

``end2end_us`` is wall time around ``N`` submissions divided by ``N``, so it
includes host cost exactly once per call -- that is the number graph mode is
supposed to improve.  ``device_us`` is reported separately for attribution, so a
speedup that comes from the device instead of the host is visible as such.

The speedup is only meaningful when the case has a non-trivial host share.  Large
shapes are device-bound and should land near 1.0 by design, not because graph mode
failed.  Saying otherwise would be inventing a win.

Usage::

    python -m flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_sfa_gather.bench \\
        --device 0 --uuids b01-kv64k-h16-m100 --iters 30 --out out.json
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from . import cases, eager as eager_ops, graph as graph_ops

DEFAULT_UUIDS = "b01-kv64k-h16-m100,b16-kv64k-h16-m100,b40-kv1m-h16-m100"


def _time_calls(fn, iters):
    """Median per-call microseconds and the raw sample list."""
    samples = []
    for _ in range(int(iters)):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1e6)
    return statistics.median(samples), samples


def bench_case(uuid, device, iters=30, reps=5):
    """Alternate eager and graph timing so drift hits both arms equally."""
    staged = eager_ops.stage(uuid, device)
    operator = None
    try:
        eager_ops.warm(staged, calls=3)
        # Capture from this staging, not a second one: two live Host pools plus
        # two Hot images is ~1 GB at T=240.
        operator = graph_ops.capture_staged(staged, warmup=0)
        eager_us, graph_us = [], []
        for _ in range(int(reps)):
            eager_us.append(_time_calls(lambda: eager_ops.call(staged), iters)[0])
            graph_us.append(_time_calls(operator.replay, iters)[0])

        # Device-only time: one synchronised call per arm, host excluded.
        torch.npu.synchronize()
        started = time.perf_counter()
        eager_ops.call(staged)
        torch.npu.synchronize()
        eager_device = (time.perf_counter() - started) * 1e6
        started = time.perf_counter()
        operator.replay(sync=False)
        torch.npu.synchronize()
        graph_device = (time.perf_counter() - started) * 1e6

        eager = statistics.median(eager_us)
        graph = statistics.median(graph_us)
        return {
            "uuid": uuid,
            "T": int(staged.q.shape[0]),
            "H": int(staged.q.shape[1]),
            "host_pool_rows": int(staged.host.tensor.shape[0]),
            "hot_pool_rows": staged.hot_rows,
            "miss_count": int(staged.counts[0].item()),
            "eager_end2end_us": eager,
            "graph_end2end_us": graph,
            "eager_device_us": eager_device,
            "graph_device_us": graph_device,
            "host_share_us": eager - eager_device,
            "speedup": (eager / graph) if graph else None,
            "samples": {"eager": eager_us, "graph": graph_us},
        }
    finally:
        if operator is not None:
            operator.close()
        else:
            staged.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--uuids", default="")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", required=False, default="")
    args = parser.parse_args(argv)
    torch.npu.set_device(args.device)

    if args.all:
        uuids = [row["uuid"] for row in cases.load_cases()]
    elif args.uuids:
        uuids = [u for u in args.uuids.split(",") if u.strip()]
    else:
        uuids = [u for u in DEFAULT_UUIDS.split(",") if u]

    results = []
    for uuid in uuids:
        try:
            row = bench_case(uuid, args.device, args.iters, args.reps)
        except Exception as error:  # noqa: BLE001 - one bad case must not hide others
            row = {"uuid": uuid, "status": "failed", "error": f"{type(error).__name__}: {error}"}
        results.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    speeds = [r["speedup"] for r in results if r.get("speedup")]
    summary = {
        "cases": len(results),
        "failed": [r["uuid"] for r in results if r.get("status") == "failed"],
        "min": min(speeds) if speeds else None,
        "median": statistics.median(speeds) if speeds else None,
        "max": max(speeds) if speeds else None,
        "cases_detail": results,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "cases_detail"}, sort_keys=True))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
