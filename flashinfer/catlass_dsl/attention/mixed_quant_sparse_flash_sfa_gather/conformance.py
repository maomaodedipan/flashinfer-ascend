#!/usr/bin/env python3
"""Graph-mode conformance: prove the operator behaves as a capturable kernel.

Five checks, each pinning one part of the graph contract:

``eager_steady``
    Two consecutive eager calls after warmup agree.  Guards every later
    comparison: if the operator is not deterministic in steady state, nothing
    downstream is meaningful.  (The first call after staging differs by design --
    it is the one that refills Hot.)
``capture``
    ``capture_full_miss_graph`` builds an ``NPUGraph`` without a graph break.
``replay_exact``
    The output buffer is poisoned with NaN, then replay must reproduce the
    steady-state eager result bit for bit.  Poisoning first means a no-op replay
    cannot pass by luck.
``contents_refresh``
    Rewriting ``q`` in place must change the replay result: the graph has to read
    data, not stale bytes.
``pointer_guard``
    Handing ``check_inputs`` a tensor with different storage must raise.  A
    silently replayed stale address would return plausible but wrong numbers.
``shape_recapture``
    A different case gets its own graph and stays correct: graphs are per static
    shape, not per operator.

Usage::

    python -m flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_sfa_gather.conformance \\
        --device 0 --uuids b01-kv64k-h16-m100,b16-kv64k-h16-m100

Run one case at a time under the caller's 60 s single-run budget; a captured
graph and a registered Host pool per case is what makes ``--all`` unsuitable
inside one process.
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from . import cases, workload, eager as eager_ops, graph as graph_ops

DEFAULT_UUIDS = "b01-kv64k-h16-m100,b16-kv64k-h16-m100"


def _check(name, ok, detail):
    return {"name": name, "ok": bool(ok), "detail": detail}


def conformance(uuid, device):
    """Run every check on one case.

    One staging is shared by the eager arm and the graph arm: staging the case a
    second time would keep two registered Host pools and two Hot images alive,
    which is ~1 GB at ``T=240`` and fails long before a check does.  Metadata is
    snapshotted up front because ``close()`` releases the mapping.
    """
    checks = []
    staged = eager_ops.stage(uuid, device)
    operator = None
    try:
        rows = int(staged.q.shape[0])
        eager_ops.warm(staged, calls=3)
        first = eager_ops.call(staged).clone()
        torch.npu.synchronize()
        second = eager_ops.call(staged).clone()
        torch.npu.synchronize()
        checks.append(_check(
            "eager_steady", torch.equal(first, second),
            f"max_abs={float((first.float() - second.float()).abs().max())}",
        ))

        # The operator is already warm, so capture contains only the launch.
        operator = graph_ops.capture_staged(staged, warmup=0)
        checks.append(_check("capture", True, "NPUGraph built"))

        out = operator.output
        for _ in range(2):
            out.fill_(float("nan"))
            torch.npu.synchronize()
            operator.replay()
        checks.append(_check(
            "replay_exact", torch.equal(out, second),
            f"max_abs={float((out.float() - second.float()).abs().max())}",
        ))

        # Contents refresh: rewrite q in place, replay must follow the new data.
        saved = staged.q.clone()
        staged.q.mul_(0.5)
        torch.npu.synchronize()
        operator.replay()
        changed = operator.output.clone()
        staged.q.copy_(saved)
        torch.npu.synchronize()
        operator.replay()
        checks.append(_check(
            "contents_refresh", not torch.equal(changed, operator.output),
            f"changed={not torch.equal(changed, operator.output)}",
        ))

        # Pointer guard: replacing storage must raise, not silently replay.
        try:
            operator.check_inputs(q=torch.zeros_like(staged.q))
            guarded, detail = False, "no error raised"
        except ValueError as error:
            guarded, detail = True, str(error)[:160]
        checks.append(_check("pointer_guard", guarded, detail))
    finally:
        if operator is not None:
            operator.close()   # tears the graph down, then closes the staging
        else:
            staged.close()

    # Shape recapture: a different case must get its own graph and stay correct.
    other, detail = _recapture(other_uuid(uuid), device)
    checks.append(_check("shape_recapture", other, detail))
    passed = all(item["ok"] for item in checks)
    return {
        "uuid": uuid,
        "T": rows,
        "checks": checks,
        "status": "passed" if passed else "failed",
    }


def other_uuid(uuid):
    """Pick a different case so ``shape_recapture`` is not a same-shape no-op."""
    for row in workload.load_cases():
        if row["uuid"] != uuid:
            return row["uuid"]
    return uuid


def _recapture(uuid, device):
    """Capture a second case and require it to reproduce the eager result.

    This is a separate staging by design -- the point is a *different* static
    shape getting its own graph -- so the first case's staging must already be
    closed before this runs.
    """
    staged = eager_ops.stage(uuid, device)
    operator = None
    try:
        eager_ops.warm(staged, calls=2)
        expected = eager_ops.call(staged).clone()
        torch.npu.synchronize()
        operator = graph_ops.capture_staged(staged, warmup=0)
        operator.replay()
        delta = float((operator.output.float() - expected.float()).abs().max())
        return torch.equal(operator.output, expected), f"{uuid} max_abs={delta}"
    finally:
        if operator is not None:
            operator.close()
        else:
            staged.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--uuids", default=DEFAULT_UUIDS)
    parser.add_argument("--out", default="")
    parser.add_argument("--case", default="", help="internal: run one uuid")
    args = parser.parse_args(argv)
    torch.npu.set_device(args.device)

    uuids = [args.case] if args.case else [u for u in args.uuids.split(",") if u.strip()]
    results = []
    for uuid in uuids:
        try:
            results.append(conformance(uuid.strip(), args.device))
        except Exception as error:  # noqa: BLE001 - one bad case must not hide others
            results.append({
                "uuid": uuid, "status": "failed",
                "checks": [_check("exception", False, f"{type(error).__name__}: {error}")],
            })
    payload = {
        "cases": len(results),
        "passed": sum(1 for item in results if item["status"] == "passed"),
        "results": results,
    }
    print(json.dumps(payload, indent=1, sort_keys=True))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0 if payload["passed"] == payload["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
