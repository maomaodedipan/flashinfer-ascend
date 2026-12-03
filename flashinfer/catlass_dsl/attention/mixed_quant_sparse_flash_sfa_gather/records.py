"""Pack and unpack ``quant_mode=2`` KV records, plus the Host pool registration.

Two unrelated jobs share this module because both are about the byte layout of
the KV cache:

* :func:`random_records` / :func:`decode` -- build and read the 656-byte packed
  record.  The builder is what tests and benchmarks use to fill pools; the
  decoder is what the Torch oracle uses to consume them.
* :class:`MappedHost` -- pin a host buffer and hand the device its address via
  ``aclrtHostRegister``.  This is the production ``MappedHostTensor`` contract:
  the kernel reads Host KV by raw device address, so the pool must be registered
  and page-aligned before it is passed in.

Nothing here runs on the NPU: the FP8 table is built on the host and the packed
records are assembled with plain tensor copies.
"""

import ctypes
import math
import mmap

import torch

from .config import GROUPS, LATENT, RECORD_BYTES, ROPE, SCALE_OFFSET, TOPK

#: Chunk width for payload generation.  A single ``randn((rows, 512))`` over a
#: ``T=240`` plan is a ~500 MB float32 temporary; filling in chunks keeps the
#: peak flat no matter how many rows a plan names.
PAYLOAD_CHUNK = 16384


def random_records(rows, generator, *, chunk=PAYLOAD_CHUNK):
    """Build ``rows`` packed records with finite payload.

    The magnitudes are chosen so the oracle stays well inside the FP8 range
    (``|latent| <~ 5``) and the scales are small and positive, which is what a
    real KV cache looks like after calibration.
    """
    rows = int(rows)
    records = torch.empty((rows, RECORD_BYTES), dtype=torch.uint8)
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        n = stop - start
        fp8 = (torch.randn((n, LATENT), generator=generator) * 0.75).to(torch.float8_e4m3fn)
        rope = (torch.randn((n, ROPE), generator=generator) * 0.25).to(torch.bfloat16)
        scales = (torch.rand((n, GROUPS), generator=generator) * 0.02 + 0.005).to(torch.float32)
        records[start:stop, :LATENT].copy_(fp8.view(torch.uint8))
        records[start:stop, LATENT:SCALE_OFFSET].copy_(rope.view(torch.uint8).reshape(n, ROPE * 2))
        records[start:stop, SCALE_OFFSET:].copy_(scales.view(torch.uint8).reshape(n, GROUPS * 4))
    return records


def fp8_table(device):
    """Exact E4M3FN byte -> float32 table.

    Built on the host because device-side float8 casts are not uniformly
    supported; only the lookup itself needs to happen on the accelerator.
    """
    codes = torch.arange(256, dtype=torch.uint8)
    return codes.view(torch.float8_e4m3fn).to(torch.float32).to(device)


def decode(records, table):
    """``[n, 656]`` uint8 -> ``(latent [n,512] f32, rope [n,64] f32)``.

    The dequantized latent is rounded to BF16 before being handed back: that is
    the ``quant_mode=2`` ABI the product QSFA kernel consumes, so ``fp8 * scale``
    is rounded once, after the scale multiply.
    """
    rows = int(records.shape[0])
    fp8 = table[records[:, :LATENT].long()]
    scales = records[:, SCALE_OFFSET:RECORD_BYTES].contiguous().view(torch.float32)
    scales = scales.reshape(rows, GROUPS)
    dequant = fp8.reshape(rows, GROUPS, LATENT // GROUPS) * scales[:, :, None]
    latent = dequant.reshape(rows, LATENT).to(torch.bfloat16).float()
    rope = records[:, LATENT:SCALE_OFFSET].contiguous().view(torch.bfloat16).float()
    return latent, rope


class MappedHost:
    """A page-aligned host buffer registered with the Ascend runtime.

    ``device_ptr`` is the address the kernel reads Host KV from.  Views into
    :attr:`tensor` keep working through :meth:`address_of`, which is the
    interface the production ``MappedHostTensor`` exposes.

    The pinning matters: ``aclrtHostRegister`` only accepts memory the runtime
    can lock, so an unpinned ``torch.empty`` is rejected.  ``pin_memory`` in turn
    needs ``RLIMIT_MEMLOCK`` headroom -- a 1M-token pool is ~690 MB, so a shell
    capped at the default 64 MB lock limit fails here, not in the kernel.
    """

    def __init__(self, rows, row_bytes=RECORD_BYTES):
        nbytes = int(rows) * int(row_bytes)
        allocated = math.ceil(nbytes / mmap.PAGESIZE) * mmap.PAGESIZE
        owner = torch.empty(allocated + mmap.PAGESIZE - 1, dtype=torch.uint8, pin_memory=True)
        offset = (-owner.data_ptr()) % mmap.PAGESIZE
        self.owner = owner
        self.raw = owner[offset:offset + allocated]
        self.tensor = self.raw[:nbytes].view(int(rows), int(row_bytes))
        self.host_address = self.raw.data_ptr()
        self.nbytes = allocated
        self.device = torch.device("npu", torch.npu.current_device())
        self.closed = False
        self.lib = ctypes.CDLL("libascendcl.so")
        self.lib.aclrtHostRegister.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.aclrtHostRegister.restype = ctypes.c_int
        self.lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
        self.lib.aclrtHostUnregister.restype = ctypes.c_int
        mapped = ctypes.c_void_p()
        status = self.lib.aclrtHostRegister(self.raw.data_ptr(), allocated, 0, ctypes.byref(mapped))
        if status or mapped.value is None:
            raise RuntimeError(f"aclrtHostRegister failed: {status}")
        self.device_ptr = int(mapped.value)

    def address_of(self, tensor):
        """Device address of a contiguous view inside the registered buffer."""
        offset = tensor.data_ptr() - self.host_address
        size = tensor.numel() * tensor.element_size()
        if self.closed or tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError("source must be a contiguous view of a live mapped allocation")
        if offset < 0 or offset + size > self.nbytes:
            raise ValueError("source is outside its registered host allocation")
        return self.device_ptr + offset

    def close(self):
        if self.raw is not None:
            torch.npu.synchronize()
            status = self.lib.aclrtHostUnregister(self.raw.data_ptr())
            self.raw = None
            self.closed = True
            if status:
                raise RuntimeError(f"aclrtHostUnregister failed: {status}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def live_mask(miss_counts, topk=TOPK):
    """Boolean ``[rows, topk]``: which plan columns are live misses.

    Columns at or past ``miss_counts[r]`` are Hot-resident hits.  They are not
    copied, and the caller's existing Hot bytes are what attention reads.
    """
    counts = miss_counts.long().clamp(0, int(topk))
    columns = torch.arange(int(topk), device=miss_counts.device)[None, :]
    return columns < counts[:, None]
