"""Frozen workload for the fused gather + QSFA operator.

Standard library only: this runs on any host, with no torch, no NPU and no
CATLASS install.  ``python -m ...workload --write`` regenerates the shipped
``workload.jsonl``; the tests read that file instead of importing this module,
so a change here is a deliberate workload change, not a silent test drift.

Axes covered
------------
``batch``  1..40 grouped requests, each owning ``q_span`` query rows.
``mtp``    the row count is not the batch count.  With Multi-Token Prediction the
           served ``T`` is ``batch * (1 + mtp)`` with ``mtp = 5`` -- one target
           token plus five speculative tokens per request -- so the real range
           is ``T = 6 .. 240``, not ``1 .. 40``.  ``q_span`` stays overridable so
           a case can pin a non-MTP row split.
``kv``     64K / 128K / 1M logical KV tokens: the registered Host pool extent.
``miss``   Hot-miss share of the 2048-token selection: 0 / 50 / 90 / 100 %.
``heads``  8 / 16 / 32 / 64 query heads.

The miss ratio controls refill traffic only: the attention span is always the
full ``TOPK`` selection, which is why ``m000`` cases still do all the attention
work and only skip the Host read.
"""

import json
import sys
from pathlib import Path

from .config import QUERY_DIM, RECORD_BYTES, TOLERANCE, TOPK, host_rows, hot_rows, q_tile

#: Speculative tokens per request.  The served row count is ``batch * (1 + mtp)``.
MTP = 5

_HERE = Path(__file__).resolve().parent
WORKLOAD_PATH = _HERE / "workload.jsonl"


def case(uuid, batch, kv, heads, miss, q_span=None, mtp=MTP):
    """One workload row.

    ``q_span`` is the number of query rows one request owns.  Omitted, the case
    uses the MTP decode shape ``1 + mtp``, which is what production runs.
    """
    span = (1 + mtp) if q_span is None else q_span
    rows = batch * span
    return {
        "uuid": uuid,
        "origin": "agent_supplemented",
        "inputs": {
            "q": {
                "type": "custom", "shape": [rows, heads, QUERY_DIM], "dtype": "bfloat16",
                "batch": batch, "q_span": span, "mtp": mtp, "heads": heads,
                "q_tile": q_tile(heads),
            },
            "host_records": {
                "type": "custom", "shape": [host_rows(kv), RECORD_BYTES], "dtype": "uint8",
                "kv_tokens": kv,
            },
            "hot_records": {
                "type": "custom", "shape": [hot_rows(rows), RECORD_BYTES], "dtype": "uint8",
                "kv_tokens": kv,
            },
            "miss_src": {"type": "custom", "shape": [rows, TOPK], "dtype": "int32"},
            "miss_dst": {"type": "custom", "shape": [rows, TOPK], "dtype": "int32"},
            "miss_counts": {
                "type": "custom", "shape": [rows], "dtype": "int32",
                "ratio": miss, "count": int(round(TOPK * miss)),
            },
            "softmax_scale": {"type": "scalar", "value": 1.0 / (QUERY_DIM ** 0.5)},
        },
        "tolerance": dict(TOLERANCE),
    }


CASES = (
    # ---- row axis: batch x (1 + mtp=5), the served T range 6..240
    case("b01-kv64k-h16-m100", 1, 65536, 16, 1.0),          # T=6   lower bound
    case("b02-kv64k-h16-m100", 2, 65536, 16, 1.0),          # T=12
    case("b03-kv64k-h16-m100", 3, 65536, 16, 1.0),          # T=18
    case("b04-kv64k-h16-m100", 4, 65536, 16, 1.0),          # T=24
    case("b06-kv64k-h16-m100", 6, 65536, 16, 1.0),          # T=36  first > core count
    case("b08-kv64k-h16-m100", 8, 65536, 16, 1.0),          # T=48
    case("b12-kv64k-h16-m100", 12, 65536, 16, 1.0),         # T=72
    case("b16-kv64k-h16-m100", 16, 65536, 16, 1.0),         # T=96
    case("b24-kv64k-h16-m100", 24, 65536, 16, 1.0),         # T=144
    case("b32-kv64k-h16-m100", 32, 65536, 16, 1.0),         # T=192
    case("b40-kv64k-h16-m100", 40, 65536, 16, 1.0),         # T=240 upper bound
    # ---- tail rows: a row count that is not a core multiple
    case("b37-kv64k-h16-m100", 37, 65536, 16, 1.0),         # T=222, seven waves
    # ---- KV axis at both ends of the row axis
    case("b16-kv128k-h16-m100", 16, 131072, 16, 1.0),       # T=96
    case("b40-kv128k-h16-m100", 40, 131072, 16, 1.0),       # T=240
    case("b01-kv1m-h16-m100", 1, 1048576, 16, 1.0),         # T=6
    case("b16-kv1m-h16-m100", 16, 1048576, 16, 1.0),        # T=96
    case("b40-kv1m-h16-m100", 40, 1048576, 16, 1.0),        # T=240
    # ---- miss axis (refill traffic only; the span stays full TOPK)
    case("b16-kv64k-h16-m000", 16, 65536, 16, 0.0),         # T=96
    case("b16-kv64k-h16-m050", 16, 65536, 16, 0.5),         # T=96
    case("b16-kv64k-h16-m090", 16, 65536, 16, 0.9),         # T=96
    case("b01-kv64k-h16-m000", 1, 65536, 16, 0.0),          # T=6
    case("b40-kv1m-h16-m000", 40, 1048576, 16, 0.0),        # T=240
    case("b40-kv1m-h16-m050", 40, 1048576, 16, 0.5),        # T=240
    case("b40-kv1m-h16-m090", 40, 1048576, 16, 0.9),        # T=240
    # ---- head axis: 8 / 32 / 64 at the upper bound and mid range
    case("b16-kv64k-h08-m100", 16, 65536, 8, 1.0),          # T=96
    case("b16-kv64k-h32-m100", 16, 65536, 32, 1.0),         # T=96
    case("b16-kv64k-h64-m100", 16, 65536, 64, 1.0),         # T=96
    case("b40-kv64k-h64-m100", 40, 65536, 64, 1.0),         # T=240
    case("b40-kv1m-h64-m100", 40, 1048576, 64, 1.0),        # T=240
    case("b08-kv128k-h64-m090", 8, 131072, 64, 0.9),        # T=48
    case("b01-kv64k-h08-m000", 1, 65536, 8, 0.0),           # T=6
    # ---- grouped requests: q_span decoupled from MTP
    case("b16-kv64k-h16-m100-q04", 16, 65536, 16, 1.0, q_span=4),   # T=64
    case("b08-kv128k-h08-m050-q04", 8, 131072, 8, 0.5, q_span=4),   # T=32
    case("b40-kv64k-h32-m090-q02", 40, 65536, 32, 0.9, q_span=2),   # T=80
)


def rows():
    """Materialise the case list (a tuple, so callers cannot mutate the frozen set)."""
    return CASES


def as_jsonl(cases=None):
    """Serialise cases as one compact JSON object per line, sorted keys."""
    payload = CASES if cases is None else cases
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in payload)


def shapes_of(row):
    """Project one workload row to ``{name: shape}`` for the builders."""
    shapes = {"softmax_scale": row["inputs"]["softmax_scale"]["value"]}
    for name, spec in row["inputs"].items():
        if spec.get("type") == "custom":
            shapes[name] = tuple(spec["shape"])
    return shapes


def ratio_of(row):
    """Hot-miss share of one workload row."""
    return float(row["inputs"]["miss_counts"]["ratio"])


def load_cases(path=None):
    """Read the frozen workload file back into a list of dicts."""
    source = Path(path) if path is not None else WORKLOAD_PATH
    return [json.loads(line) for line in source.read_text().splitlines() if line.strip()]


def find(uuid, path=None):
    """Look up one case by uuid; raises ``KeyError`` when it is not in the workload."""
    for row in load_cases(path):
        if row["uuid"] == uuid:
            return row
    raise KeyError(uuid)


def write(path=None, cases=None):
    """Regenerate the frozen workload file and return its path."""
    target = Path(path) if path is not None else WORKLOAD_PATH
    target.write_text(as_jsonl(cases), encoding="utf-8")
    return target


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--write" in argv:
        path = write()
        print(f"wrote {path} cases={len(CASES)}")
        return 0
    print(as_jsonl(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
