# mixed_quant_sparse_flash_sfa_gather

Mixed-quant (`quant_mode=2`) sparse flash attention fused with the HiSparse
Hot-cache gather, in one CATLASS DSL kernel.

One launch does two things that used to be separate operators:

1. **Gather** — consume the compact miss plan from the HiSparse resolver and copy
   the missing 656-byte KV records from the registered Host pool into the NPU Hot
   cache.
2. **Attend** — QSFA over the full 2048-token selection, with FP8 latent KV
   dequantized on the fly and FP32 softmax.

Fusing them removes the standalone gather launch, the extra Hot read-back, and
the wait between the two kernels.

## The operator contract

| item | value |
| --- | --- |
| device | Ascend950 (`--npu-arch 3510`) |
| query | BF16 `[T, H, 576]`, `T = batch × (1 + mtp)` |
| rows | `T = 6 … 240` with `mtp = 5`; `q_span` may pin a non-MTP split |
| heads | 8 / 16 / 32 / 64 |
| KV record | 656 bytes: FP8 E4M3FN latent `[0,512)`, BF16 RoPE `[512,640)`, FP32 scales `[640,656)` |
| selection | `topk = 2048` logical indices, padded with `-1` |
| Host pool | `kv + 128` rows at 656 bytes, registered via `aclrtHostRegister` |
| Hot pool | `page_align(T × 2048 + 1)` rows at 656 bytes |
| miss ratio | share of the 2048 selection that must be gathered; changes refill traffic only, never the attention span |
| output | BF16 `[T, H, 512]` |

`miss_counts[r]` is the per-row live-miss count. Plan columns at or past it are
*Hot-resident hits*: those bytes are not copied, and whatever the caller already
left in Hot is what attention reads. That is the HiSparse behaviour, and it is
what makes a `m000` case meaningful — it does all the attention work and no Host
read at all.

## Layout

```
mixed_quant_sparse_flash_sfa_gather/
├── config.py       record layout, topk, pool arithmetic, tolerance   (stdlib only)
├── records.py      pack/decode records, MappedHost registration      (host only)
├── workload.py     the frozen 34-case workload                       (stdlib only)
├── workload.jsonl  the same cases, generated, read by the harnesses
├── cases.py        deterministic input builders                      (torch, host)
├── oracle.py       Torch reference: refill + QSFA                    (torch)
├── kernel.py       the CATLASS DSL kernel                            (catlass + torch_npu)
├── kernels.py      stable entry-point surface
├── eager.py        staging + launch, the non-graph path
├── graph.py        capture/replay, the graph path
├── tests.py        correctness harness: kernel vs oracle
├── conformance.py  graph-contract tests
└── bench.py        eager-vs-graph timing
```

`config`, `records` and `workload` are importable without torch or an NPU, so
tooling can read the contract and the case set on any host.

## Running tests

Environment used for the recorded results:

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0-beta.2   # CANN set_env.sh
export PYTHONPATH=/path/to/flashinfer-ascend

P=/root/miniforge3/envs/flashinfer-a5/bin/python   # the interpreter that has torch_npu + catlass
PKG=flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_sfa_gather
```

### 1. Not-in-graph (eager) correctness — one case

```bash
timeout -k 5 60s $P -m $PKG.tests --device 0 --uuid b16-kv64k-h16-m100
```

Prints one JSON object. A case passes only when **both** hold:

* `hot_exact: true` — the refilled Hot pool is byte-identical to the oracle's.
  Refill is a copy, so any difference is a bug, not precision.
* `matched_ratio ≥ 0.999` and `max_abs ≤ 0.25` — the attention output sits inside
  `atol 0.08 + rtol 0.02·|ref|` for at least 99.9 % of elements.

A case that gets attention right but copies the wrong bytes still fails.

### 2. Not-in-graph (eager) correctness — the whole workload

Every case registers its own Host mapping and keeps a Hot image alive, so the
suite cannot share one process. `--all` fans out one child per case, and
`--shard i/n` runs a slice so each slice can carry its own budget:

```bash
# slice 0 of 3, then 1 of 3, then 2 of 3 — one command each
timeout -k 5 900s $P -m $PKG.tests --device 0 --all --shard 0/3 --output /tmp/eager-0.json

# or all 34 in one call (~34 x up to 60 s)
timeout -k 5 2400s $P -m $PKG.tests --device 0 --all --output /tmp/eager-all.json
```

Per-case budget is `--case-timeout` (default 60 s) and applies per child: a case
that hangs fails on its own instead of stalling the suite. The outer `timeout` is
the **slice** bound, not a per-case allowance — do not raise it to make one slow
case pass.

A single case is also runnable directly, which is the fastest loop while
debugging:

```bash
for u in b01-kv64k-h16-m100 b16-kv64k-h16-m100 b40-kv1m-h16-m100; do
  timeout -k 5 60s $P -m $PKG.tests --device 0 --uuid $u
done
```

### 3. In-graph (NPU graph) conformance

```bash
timeout -k 5 60s $P -m $PKG.conformance --device 0 \
    --uuids b01-kv64k-h16-m100,b16-kv64k-h16-m100 --out /tmp/graph.json
```

Five checks, each pinning one part of the graph contract:

| check | what it proves |
| --- | --- |
| `eager_steady` | two consecutive eager calls after warmup agree — without this, nothing downstream means anything |
| `capture` | `capture_full_miss_graph` builds an `NPUGraph` with no graph break |
| `replay_exact` | output poisoned with NaN, then replay reproduces the steady-state eager result bit for bit |
| `contents_refresh` | rewriting `q` in place changes the replay result — the graph reads data, not stale bytes |
| `pointer_guard` | handing `check_inputs` a tensor with different storage raises instead of replaying a stale address |
| `shape_recapture` | a different case gets its own graph and stays correct |

Notes that matter when you write your own graph tests:

* **Steady state only.** The first eager call after staging is the one that
  refills Hot, so it sees a different Hot state than every later call. Compare
  calls ≥ 2.
* **Poison before replay.** Filling the output with NaN first means a no-op
  replay cannot pass by luck.
* **Keep the mapping alive.** The registered Host address is baked into the
  graph. `GraphOperator` holds the `MappedHost` and tears the graph down before
  unregistering it.
* **Clone on replay.** Replay returns the same output buffer every time; a caller
  that needs independent results must clone.
* **Capture from an existing staging.** Use `graph.capture_staged(staged)` when you
  already staged the case (the harnesses do, because they need eager numbers too).
  Calling `graph.capture(uuid)` stages a *second* copy — two registered Host pools
  plus two Hot images, ~1 GB at `T=240` — and fails before any check runs.

### 4. Graph capability declaration

This operator **is** capturable and `conformance.py` proves it, so it must not be
registered as `NOT_CAPTURABLE`. Registering it needs a `GraphCapability` value
that reflects verified capture/replay, plus a `KernelDescriptor` and an inventory
row of its own. Those registration edits are deliberately **not** made here:
`tests/production_inventory.py` and the inventory modules pin exact kernel sets,
and adding a kernel to them is a reviewed change, not a side effect of adding a
source tree. The package therefore stands alone until that registration lands.

## Running the benchmark

```bash
# one case
timeout -k 5 600s $P -m $PKG.bench --device 0 --uuids b16-kv64k-h16-m100 \
    --iters 30 --reps 5 --out /tmp/bench-one.json

# the default trio (small / mid / largest)
timeout -k 5 1800s $P -m $PKG.bench --device 0 --out /tmp/bench-default.json

# every case, one at a time
timeout -k 5 3600s $P -m $PKG.bench --device 0 --all --iters 30 --reps 5 \
    --out /tmp/bench-all.json
```

Reported per case:

* `eager_end2end_us` — **device-synchronised** wall time per `run_full_miss_fused`
  call, host work included (head padding copy, DLPack binding, launch);
* `graph_end2end_us` — device-synchronised wall time per `graph.replay()`;
* `eager_enqueue_us` / `graph_enqueue_us` — host-side submission only, no device
  wait. This is the cost graph mode actually removes: one replay instead of
  rebuilding the launch payload per call;
* `eager_device_us` / `graph_device_us` — one synchronised call per arm, so a
  speedup caused by the device rather than the host is visible as such;
* `host_share_us` — `eager_end2end - eager_device`;
* `speedup` — `eager_end2end / graph_end2end`; `enqueue_speedup` — the same ratio
  on enqueue time.

Every timed sample synchronises the device before stopping the clock. Timing a
launch *without* a wait measures enqueue only — an early version of this script
did exactly that and reported 139 us for a call whose device time was 5701 us. Do
not compare end-to-end against enqueue.

Eager and graph are timed in alternating order across `--reps` so drift hits both
arms equally. **A speedup near 1.0 is the correct result for large shapes**: they
are device-bound, so there is no host work left for a graph to remove. Reporting
those as a win would be inventing one.

## Workload

34 cases over four axes, frozen in `workload.jsonl`:

| axis | values |
| --- | --- |
| rows (`batch × 6`) | `T = 6, 12, 18, 24, 36, 48, 72, 96, 144, 192, 222, 240` |
| KV extent | 64K / 128K / 1M tokens |
| miss ratio | 0 / 50 / 90 / 100 % |
| heads | 8 / 16 / 32 / 64 |
| grouped | `q_span` decoupled from MTP (`T = 64, 32, 80`) |

`T = 6` and `T = 240` are the bounds that `mtp = 5` produces for `batch = 1` and
`batch = 40`; the row axis is exercised on that scale, not on `1 … 40`. `T = 222`
is the tail case (not a multiple of the 32 core count) and `T = 36` is the first
case that needs a second wave.

Regenerate the file after editing `CASES`:

```bash
python -m $PKG.workload --write    # host only: no torch, no NPU
```

## Memory discipline

At `T = 240` with a 1M-token extent the Host pool is ~690 MB and each Hot image is
~320 MB, and a single `randn((T·topk, 512))` temporary is ~1 GB. Three rules keep a
run inside a normal budget, and each of them was a real failure before it was a
rule:

1. **Fill the registered mapping in place.** `cases.fill_host_pool(..., host_target=host.tensor)`
   writes through `MappedHost.tensor`. Never `copy_` a second 690 MB buffer in.
2. **Chunk payload generation.** `records.random_records` and the image builders
   work in `PAYLOAD_CHUNK` slices, and device images stage through one reusable
   buffer. Allocating a fresh device tensor per chunk leaves small allocations
   outstanding and the next image fails to fit.
3. **Order the phases and release between them.** Build the Hot image before
   registering the Host pool; run the oracle first and drop its intermediates
   before staging the kernel.

One environment prerequisite is easy to miss: `pin_memory` needs
`RLIMIT_MEMLOCK` headroom, and `aclrtHostRegister` rejects memory the runtime
cannot lock. A shell capped at the default 64 MB fails on a 690 MB pool, and the
failure looks like an allocator bug rather than a ulimit:

```bash
ulimit -l unlimited    # before launching; verify with: ulimit -l
```

## Known limits

* Attention dequantizes to BF16 and accumulates in FP32; probabilities are
  rounded to BF16 before PV, matching the `quant_mode=2` ABI. The oracle encodes
  the same rounding, so a mismatch is a real deviation, not a tolerance choice.
* The oracle dequantizes one query row at a time — it is a reference, not a fast
  path. Keep it out of the timing process.
* Only `quant_mode=2` is implemented; `run()` raises `NotImplementedError`
  otherwise.
* `sparse_mode` must be 0 or 3, and `topk_value_mode` 1 (logical top-k indices).
