"""Torch oracle for compact-plan refill followed by ``quant_mode=2`` QSFA.

Semantics (math, not implementation)
------------------------------------
1. **Refill** -- the HiSparse resolver emits two compact plans,
   ``swap_host_physical_rows`` and ``swap_device_physical_rows``.  For query row
   ``r`` only the first ``miss_counts[r]`` entries are live: they name the
   ``(host physical row, hot physical row)`` pairs that must be copied from the
   registered Host pool into the Hot cache.  Entries at or past
   ``miss_counts[r]`` are Hot-resident hits and are *not* copied -- whatever the
   caller already left in ``hot_records`` at those rows is what attention reads.
2. **QSFA** -- every query row attends over all ``topk`` Hot rows named by its
   own plan.  The miss ratio therefore controls refill traffic only; it never
   shrinks the attention span.

Numeric contract
----------------
The dequantized latent is **stored as BF16**: that is the ``quant_mode=2`` ABI
the product QSFA kernel consumes (``npu_kv_quant_sparse_flash_attention`` with
``key_quant_mode=2``), so ``fp8 * scale`` is rounded to BF16 once, after the
scale multiply.  Scores, softmax statistics and the PV accumulator are FP32.
Probabilities are rounded to BF16 before PV, again the ABI's P handling.  The
output is written once as BF16.

This is a reference, not a fast path: it dequantizes one query row at a time,
which is ``O(rows * topk * LATENT)`` of device work.  Run it in a subprocess,
away from the kernel under test.
"""

import torch

from .config import LATENT, RECORD_BYTES
from .records import decode, fp8_table, live_mask

#: Refill is applied in fixed-size chunks.  ``rows * topk`` records is ~320 MB
#: at ``T=240``; chunking keeps the oracle's peak flat next to ``hot.clone()``.
REFILL_CHUNK = 32768


def refill(hot_records, host_records, miss_src, miss_dst, miss_counts, *, owned=False):
    """Apply the live part of one compact plan to the Hot pool.

    ``hot_records`` is mutated in place when ``owned`` is true, otherwise a copy
    is returned.  Live pairs are applied in ascending ``(row, column)`` order, so
    a repeated destination is won by the later entry.
    """
    hot = hot_records if owned else hot_records.clone()
    topk = int(miss_dst.shape[1])
    rows = int(miss_dst.shape[0])
    flat = hot.reshape(-1, RECORD_BYTES)
    host_flat = host_records.reshape(-1, RECORD_BYTES)
    hot_rows = int(flat.shape[0])
    host_rows = int(host_flat.shape[0])

    src_all = miss_src.long()
    dst_all = miss_dst.long()
    write = live_mask(miss_counts, topk) & (src_all >= 0) & (dst_all >= 0) & (dst_all < hot_rows)
    if bool(write.any()):
        src_flat = src_all.reshape(-1)
        dst_flat = dst_all.reshape(-1)
        index = torch.arange(src_flat.numel(), device=flat.device)[write.reshape(-1)]
        for start in range(0, int(index.numel()), REFILL_CHUNK):
            picked = index[start:start + REFILL_CHUNK]
            src_idx = src_flat[picked]
            dst_idx = dst_flat[picked]
            in_range = src_idx < host_rows
            payload = torch.zeros((int(picked.numel()), RECORD_BYTES), dtype=flat.dtype, device=flat.device)
            if bool(in_range.any()):
                payload[in_range] = host_flat[src_idx[in_range]]
            flat[dst_idx] = payload
            del src_idx, dst_idx, payload
        del index, src_flat, dst_flat
    return hot


def run(q, host_records, hot_records, miss_src, miss_dst, miss_counts, softmax_scale, *,
        owned=False):
    """Return ``(attention_output, refilled_hot)``.

    ``q [T, H, 576]`` BF16 -> ``output [T, H, 512]`` BF16.  ``hot_records`` is
    returned as a new tensor unless the caller hands ownership over with
    ``owned=True``, which avoids a second ``T * topk`` row copy.
    """
    hot = refill(hot_records, host_records, miss_src, miss_dst, miss_counts, owned=owned)
    rows = int(q.shape[0])
    table = fp8_table(hot.device)
    flat = hot.reshape(-1, RECORD_BYTES)
    scale = float(softmax_scale)
    dst_all = miss_dst.long()

    out = torch.empty((rows, int(q.shape[1]), LATENT), dtype=torch.bfloat16, device=q.device)
    for row in range(rows):
        latent, rope = decode(flat[dst_all[row]], table)
        query = q[row].float()
        scores = (query[:, :LATENT] @ latent.T + query[:, LATENT:] @ rope.T) * scale
        probs = torch.softmax(scores, dim=-1)
        # P is rounded to the ABI's input dtype before the PV matmul.
        probs16 = probs.to(torch.bfloat16).float()
        out[row] = (probs16 @ latent).to(torch.bfloat16)
    return out, hot


def compare(output, reference_output, tolerance):
    """Apply one workload row's tolerance to a kernel output.

    Returns the fields the harness reports: ``max_abs``, ``max_rel``,
    ``matched_ratio`` and the pass/fail verdict.  ``matched_ratio`` is the share
    of elements inside ``atol + rtol * |ref|``.
    """
    ref = reference_output.float()
    got = output.float()
    if got.shape != ref.shape:
        raise ValueError(f"shape mismatch: kernel {tuple(got.shape)} vs ref {tuple(ref.shape)}")
    diff = (got - ref).abs()
    rel = diff / ref.abs().clamp_min(1e-6)
    matched = (diff <= tolerance["max_atol"] + tolerance["max_rtol"] * ref.abs()).float().mean().item()
    max_abs = float(diff.max())
    return {
        "max_abs": max_abs,
        "max_rel": float(rel.max()),
        "matched_ratio": matched,
        "ok": matched >= tolerance["required_matched_ratio"] and max_abs <= tolerance["max_error_cap"],
    }
