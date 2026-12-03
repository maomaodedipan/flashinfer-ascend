"""Static contract of the quant_mode=2 fused gather + QSFA operator.

Every constant here is part of the operator's ABI, not a tuning knob: the packed
KV record layout, the top-k span and the query width are what the CATLASS DSL
kernel and the Torch oracle both encode.  Changing one without changing the
other silently produces plausible but wrong numbers, so they live in one module
and are imported by both sides.

Packed 656-byte ``quant_mode=2`` KV record::

    [0, 512)      C8 latent   -- FP8 E4M3FN, 4 dequant groups of 128
    [512, 640)    RoPE        -- BF16, 64 values
    [640, 656)    group scales-- FP32, 4 values (one per latent group)

``q`` is BF16 ``[T, H, 576]``: the first 512 lanes contract against the
dequantized latent, the last 64 against the RoPE slice.
"""

LATENT = 512
ROPE = 64
QUERY_DIM = LATENT + ROPE
RECORD_BYTES = 656
SCALE_OFFSET = 640
GROUPS = 4
HEAD_DIM = LATENT

#: Page granularity of both KV pools.  Host and Hot extents are page aligned.
PAGE = 128
#: Sparse selection width.  The miss ratio only changes refill traffic; the
#: attention span is always ``TOPK``.
TOPK = 2048
#: The CATLASS DSL kernel is compiled for one head count at a time and pads the
#: query tile to a 16-row fractal.
MAX_HEADS = 64
Q_TILE = 16

#: NPU arch string handed to ``catlass.tla.compile``.
NPU_ARCH = "--npu-arch 3510"

#: Torch-oracle acceptance bound for the delivered kernel.  Refill is compared
#: byte-exactly; this only covers the attention output.
TOLERANCE = {
    "max_atol": 0.08,
    "max_rtol": 0.02,
    "required_matched_ratio": 0.999,
    "max_error_cap": 0.25,
    "allow_negative_inf": False,
}


def page_align(rows):
    """Round a row count up to a whole KV page."""
    return -(-int(rows) // PAGE) * PAGE


def host_rows(kv_tokens):
    """Registered Host pool rows: logical KV length plus the reserved page zero.

    The HiSparse resolver reserves physical page zero, so a ``kv``-token run
    needs ``kv + PAGE`` rows regardless of how the plan permutes pages.
    """
    return page_align(int(kv_tokens) + PAGE)


def hot_rows(rows):
    """Hot pool rows: one private ``TOPK`` window per query row, plus one spare.

    The spare row keeps a destination from aliasing the end of the pool when a
    plan is built as one global permutation.
    """
    return page_align(int(rows) * TOPK + 1)


def q_tile(heads):
    """Cube-fractal aligned M tile for a head count (the fractal is 16 rows)."""
    return max(Q_TILE, -(-int(heads) // Q_TILE) * Q_TILE)
