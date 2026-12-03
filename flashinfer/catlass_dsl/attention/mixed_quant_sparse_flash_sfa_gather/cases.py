"""Deterministic input builder for gather + QSFA cases.

Everything is derived from the declared shapes, so a workload row is
self-executing: no uuid lookup, no side table.  Derivations::

    rows  = q.shape[0]              batch * q_span independent query rows
    heads = q.shape[1]              8 / 16 / 32 / 64
    pool  = host_records.shape[0]   logical KV + the resolver's reserved page
    hot   = hot_records.shape[0]    rows * topk destinations, page aligned

The plan is built to exercise a genuinely scattered read stream:

* ``miss_src`` strides across the whole Host pool (``pool // TOPK``) with a
  per-pick jitter, then a resolver-style page permutation is applied on top, so
  a 1M-token pool spreads 2048 picks over ~2048 distinct pages instead of
  reading one contiguous run.
* ``miss_dst`` is a slice of one global permutation of the *Hot* pool, so every
  query row owns 2048 scattered destinations.

Record content: every row a plan can read gets a finite payload, in both the
Host pool (rows ``miss_src`` names) and the Hot pool (rows ``miss_dst`` names).
Below a 1.0 miss ratio the untouched Hot rows keep that payload, which is
exactly HiSparse's "Hot-resident hit" behaviour: the resolver lists the token as
a hit, no byte moves, and attention reads what was already there.

Memory discipline matters here more than it looks.  At ``T=240`` with a 1M-token
extent the Host pool is ~690 MB and each Hot image is ~320 MB, and a single
``randn((rows * topk, LATENT))`` temporary is ~1 GB.  Every builder therefore
works in chunks and every ``index_copy`` target is built in place.  Callers that
stage their own buffers use :func:`plan`, :func:`fill_host_pool` and
:func:`build_hot_image` instead of :func:`build_case`.
"""

import torch

from .config import PAGE, QUERY_DIM, RECORD_BYTES
from .records import PAYLOAD_CHUNK, random_records

#: Fixed default seed.  The oracle and the kernel must see byte-identical input,
#: so nothing may depend on the ambient RNG state.
SEED = 20261202


def plan(shapes, device, ratio=1.0, seed=SEED):
    """Build ``(miss_src, miss_dst, miss_counts, generator)`` for one case.

    The returned generator is the one the plan consumed, so a caller can keep
    drawing payload from the same stream.
    """
    rows = int(shapes["q"][0])
    topk = int(shapes["miss_src"][1])
    pool = int(shapes["host_records"][0])
    hot = int(shapes["hot_records"][0])
    generator = torch.Generator().manual_seed(seed)

    stride = max(1, pool // topk)
    jitter = torch.randint(0, stride, (rows, topk), generator=generator, dtype=torch.int32)
    logical = torch.arange(topk, dtype=torch.int32)[None, :] * stride + jitter
    logical.remainder_(pool)
    page_map = torch.randperm(pool // PAGE, generator=generator).to(torch.int32)
    src = page_map[logical // PAGE]
    src.mul_(PAGE)
    src.add_(logical.remainder_(PAGE))
    del logical, jitter

    dst = torch.randperm(hot, generator=generator)[: rows * topk]
    dst = dst.view(rows, topk).to(torch.int32)
    counts = torch.full((rows,), int(round(topk * float(ratio))), dtype=torch.int32)
    return src.to(device), dst.to(device), counts.to(device), generator


def build_query(shapes, seed=SEED):
    """The ``q`` operand, reproducible on its own.

    ``q`` gets its own generator so rebuilding the pools between the oracle and
    the kernel cannot shift the random stream.
    """
    rows = int(shapes["q"][0])
    heads = int(shapes["q"][1])
    generator = torch.Generator().manual_seed(seed + 1)
    return (torch.randn((rows, heads, QUERY_DIM), generator=generator) * 0.15).to(torch.bfloat16)


def fill_host_pool(shapes, src, seed=SEED, host_target=None):
    """Fill only the Host rows a plan names.

    ``host_target`` is an optional CPU ``uint8[pool, 656]`` buffer to fill in
    place -- pass ``MappedHost.tensor`` so the registered pool is populated
    directly instead of being copied in from a second 690 MB buffer.  Untouched
    rows are never read, so the buffer is not zeroed.
    """
    pool = int(shapes["host_records"][0])
    generator = torch.Generator().manual_seed(seed)
    if host_target is None:
        host_records = torch.empty((pool, RECORD_BYTES), dtype=torch.uint8)
    else:
        if tuple(host_target.shape) != (pool, RECORD_BYTES):
            raise ValueError(f"host_target must be [{pool}, {RECORD_BYTES}]")
        host_records = host_target
    touched = torch.unique(src.detach().cpu().reshape(-1))
    for start in range(0, int(touched.numel()), PAYLOAD_CHUNK):
        stop = min(start + PAYLOAD_CHUNK, int(touched.numel()))
        payload = random_records(stop - start, generator)
        host_records.index_copy_(0, touched[start:stop].long(), payload)
        del payload
    del touched
    return host_records


def build_hot_image(shapes, dst, seed=SEED, device=None):
    """Build one Hot image: ``0xA5`` everywhere, real payload where the plan points.

    ``0xA5`` is the "Hot-resident hit" marker -- it is deliberately not valid FP8
    payload, so a case that silently copies a hit row produces visibly wrong
    attention output instead of a near-miss.

    With ``device`` the image is built on the accelerator through one reusable
    staging buffer: allocating a fresh device tensor per chunk leaves 30 small
    allocations outstanding and the next ~320 MB image then fails to fit.
    """
    hot = int(shapes["hot_records"][0])
    generator = torch.Generator().manual_seed(seed)
    # Sort on the host: ``dst`` may live on the device and a device-side unique
    # over ``rows * topk`` entries needs a large temporary.  Ascending (row,
    # column) order keeps "later entry wins" intact for repeated destinations.
    dst_cpu = dst.detach().cpu() if dst.device.type != "cpu" else dst
    touched = torch.unique(dst_cpu.reshape(-1))
    del dst_cpu

    target = torch.device(device) if device is not None else torch.device("cpu")
    if target.type == "cpu":
        image = torch.full((hot, RECORD_BYTES), 0xA5, dtype=torch.uint8)
        staging = None
    else:
        image = torch.empty((hot, RECORD_BYTES), dtype=torch.uint8, device=target)
        image.fill_(0xA5)
        staging = torch.empty(
            (min(PAYLOAD_CHUNK, int(touched.numel()) or 1), RECORD_BYTES),
            dtype=torch.uint8, device=target,
        )

    for start in range(0, int(touched.numel()), PAYLOAD_CHUNK):
        stop = min(start + PAYLOAD_CHUNK, int(touched.numel()))
        width = stop - start
        payload = random_records(width, generator)
        index = touched[start:stop].long()
        if staging is None:
            image.index_copy_(0, index, payload)
        else:
            staging[:width].copy_(payload.to(target))
            image.index_copy_(0, index.to(target), staging[:width])
        del payload
    del touched, staging
    return image


def build_case(shapes, device, ratio=1.0, seed=SEED, host_target=None):
    """Return the positional operands for one case, in definition order.

    ``(q, host_records, hot_records, miss_src, miss_dst, miss_counts, scale)``.

    This materialises everything including the Host pool, so it is the right
    entry for a small case or the oracle.  A harness that stages its own
    registered Host mapping should use the finer-grained helpers instead.
    """
    src, dst, counts, generator = plan(shapes, device, ratio, seed)
    del generator
    hot_records = build_hot_image(shapes, dst, seed)
    host_records = fill_host_pool(shapes, src, seed, host_target)
    if device is not None and host_target is None:
        hot_records = hot_records.to(device)
        host_records = host_records.to(device)
    return (
        build_query(shapes).to(device), host_records, hot_records, src, dst, counts,
        1.0 / (QUERY_DIM ** 0.5),
    )


def realized(shapes):
    """Reporting-only summary of what one case actually materialises."""
    rows = int(shapes["q"][0])
    pool = int(shapes["host_records"][0])
    hot = int(shapes["hot_records"][0])
    topk = int(shapes["miss_src"][1])
    stride = max(1, pool // topk)
    pages = pool // PAGE
    return {
        "rows": rows,
        "heads": int(shapes["q"][1]),
        "host_rows": pool,
        "host_pages": pages,
        "hot_rows": hot,
        "topk": topk,
        "src_stride": stride,
        "src_touched_pages": min(pages, topk * (1 + (stride + PAGE - 1) // PAGE)),
        "host_read_bytes": rows * topk * RECORD_BYTES,
        "host_write_bytes": rows * topk * RECORD_BYTES,
        "host_pool_bytes": pool * RECORD_BYTES,
    }
