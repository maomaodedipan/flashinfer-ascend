#!/usr/bin/env python3
"""Correctness harness: fused kernel vs the Torch oracle, one case per process.

Usage::

    python -m flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_sfa_gather.tests \\
        --device 0 --uuid b16-kv64k-h16-m100
    python ...tests --device 0 --all --output out.json

Why one case per process: every case registers its own Host mapping and keeps a
Hot image alive, so running the whole workload in one process accumulates
mappings and allocator state until the next case fails for reasons unrelated to
the kernel.  ``--all`` therefore fans out into one child per case.

What is compared
----------------
* **refilled Hot** -- byte-exact.  Refill is a copy, so any difference is a bug,
  not precision.
* **attention output** -- by the workload row's tolerance, reported as
  ``max_abs`` / ``max_rel`` / ``matched_ratio``.

Both must pass: a case that gets attention right while copying the wrong bytes is
failing, even if the numeric tolerance would absorb it.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from . import cases, workload, eager as eager_ops, oracle
from .config import RECORD_BYTES


def check_case(uuid, device):
    """Run one case against the oracle and return a result dict.

    The oracle runs first and its large intermediates are released before the
    kernel staging starts.  A 1M-token case holds a ~690 MB Host pool and a
    ~320 MB Hot image; overlapping them with the oracle's copies is how this
    harness used to get killed at ``T=240`` rather than fail a comparison.
    """
    row = workload.find(uuid)
    shapes = workload.shapes_of(row)
    ratio = workload.ratio_of(row)
    tolerance = row["tolerance"]
    scale = shapes["softmax_scale"]

    src_cpu, dst_cpu, counts_cpu, _ = cases.plan(shapes, "cpu", ratio)
    hot_cpu = cases.build_hot_image(shapes, dst_cpu)
    host_cpu = cases.fill_host_pool(shapes, src_cpu)
    q_cpu = cases.build_query(shapes)
    ref_out, ref_hot = oracle.run(
        q_cpu, host_cpu, hot_cpu, src_cpu, dst_cpu, counts_cpu, float(scale), owned=True,
    )
    ref_out = ref_out.float()
    del host_cpu, q_cpu
    torch.npu.empty_cache()

    staged = eager_ops.stage(uuid, device, row=row)
    try:
        started = time.time()
        out = eager_ops.call(staged)
        torch.npu.synchronize()
        kernel_s = time.time() - started
        got = out.float().cpu()
        hot_after = staged.hot.view(-1, RECORD_BYTES).cpu()
    finally:
        staged.close()
    torch.npu.empty_cache()

    result = {
        "uuid": uuid,
        "T": int(shapes["q"][0]),
        "H": int(shapes["q"][1]),
        "host_pool_rows": int(shapes["host_records"][0]),
        "hot_pool_rows": int(shapes["hot_records"][0]),
        "miss_count": int(counts_cpu[0].item()),
        "kernel_s": kernel_s,
        "hot_exact": bool(torch.equal(ref_hot, hot_after)),
    }
    result.update(oracle.compare(got, ref_out, tolerance))
    ok = result["hot_exact"] and result["ok"]
    result["status"] = "passed" if ok else "failed"
    return result


def _run_child(args):
    result = check_case(args.uuid, args.device)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


def _run_all(args):
    """Fan out one child process per case and collect JSON lines.

    Cases are one execution unit each: a case that hangs or dies must not take
    the suite with it, so every child gets its own hard ``--case-timeout`` wall
    clock and a crash is recorded as that case's failure.  ``--shard i/n`` splits
    the workload so a caller can run slices under separate budgets.
    """
    uuids = [row["uuid"] for row in workload.load_cases()]
    if args.shard:
        index, total = (int(part) for part in args.shard.split("/"))
        uuids = [uuid for position, uuid in enumerate(uuids) if position % total == index]
    results = []
    for uuid in uuids:
        command = [
            sys.executable, "-m", __package__ + ".tests",
            "--device", str(args.device), "--uuid", uuid, "--child",
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=args.case_timeout)
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        if lines:
            row = json.loads(lines[-1])
        else:
            row = {"uuid": uuid, "status": "no_output", "stderr": completed.stderr[-1500:]}
        row["exit"] = completed.returncode
        results.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    summary = {
        "cases": len(results),
        "passed": sum(1 for item in results if item.get("status") == "passed"),
        "failed": [item["uuid"] for item in results if item.get("status") != "passed"],
        "hot_exact": sum(1 for item in results if item.get("hot_exact")),
        "max_abs": max((item.get("max_abs", 0.0) for item in results), default=0.0),
        "min_matched": min((item.get("matched_ratio", 1.0) for item in results), default=1.0),
        "cases_detail": results,
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases_detail"}, sort_keys=True))
    return 0 if summary["passed"] == summary["cases"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--uuid", default="b16-kv64k-h16-m100")
    parser.add_argument("--all", action="store_true", help="run every case in the frozen workload")
    parser.add_argument("--output", default="")
    parser.add_argument("--shard", default="", help="i/n: run a slice of the workload")
    parser.add_argument("--case-timeout", type=int, default=60)
    parser.add_argument("--child", action="store_true", help="internal: this process is one case")
    args = parser.parse_args(argv)
    torch.npu.set_device(args.device)
    if args.child:
        return _run_child(args)
    if args.all:
        return _run_all(args)
    result = check_case(args.uuid, args.device)
    print(json.dumps(result, indent=1, sort_keys=True))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=1) + "\n")
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
