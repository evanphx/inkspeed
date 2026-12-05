# Low-memory mode (automatic, or `INKSPEED_LOWMEM=1`)

Both models have it: the routed experts stay on disk, and each MoE layer keeps a fixed number of
them in memory, loading the rest as routing needs them. Inkling first, then Qwen4.

## Inkling 2 Mini

It turns on by itself when the machine has under 24 GiB (MTPLX's floor for this pack) or under
~19 GB available when the model loads (normal mode peaks near 17 GB). It keeps as many experts a
layer as half the machine affords after ~2.5 GB of non-expert weights and runtime, from 32 to 96.
32 is the floor because a 4-row verify can route to 32 distinct experts. Prompt pieces shrink
with the slots (slots / 8 rows), for the same reason.

| machine (`INKSPEED_ASSUME_MEM_GB`) | slots | `generate` | `speculate -d 3` | peak footprint gen / spec |
|---|---|---|---|---|
| 24 GiB+ with memory free | off | 86 | 133 | ~16.9 GB |
| 16 GB | 51 | 24.6 | 40.7 | 7.5 / 8.4 GB |
| 12 GB and below | 32 | ~21 | ~36 | 5.4 / 6.4 GB |

Of the ~16 GB the model takes, 13.8 GB is the routed experts: 24 MoE layers x 128 experts x
4.48 MB. Low-memory mode keeps 48 slots per layer (5.2 GB; `INKSPEED_EXPERT_SLOTS=N` for another
count) and leaves the expert tensors unread on disk:
- Each expert visit routes first, and the CPU reads back the routed ids (one sync a visit).
- `ExpertCache::ensure` (`src/expert_cache.cpp`) then `pread`s any missing experts from the
  safetensors shards straight into free or least-recently-used slots.
- The expert kernels address weights through a 128-entry expert -> slot table. Normal mode
  passes an identity table, so it is one code path.
- Prompts run as 8-row pieces of the fused path: the reference path would read every expert.
- No memory wiring, and MLX's buffer cache is capped at 256 MB.

Picking the size came from routing traces (`INKSPEED_ROUTELOG`, `bench/routesim.py`):
- Consecutive visits of a layer share ~48% of their experts.
- Per-layer LRU at 48 slots hits 88-91%, within a few points of optimal (Belady).
- A static hot set ranked on a warm-up loses: routing drifts over a text.

Measured (same prompts, depth 3):

| | normal | low-memory |
|---|---|---|
| peak (process footprint) | ~16.9 GB | 7.6 GB generate / 8.2 GB (7.6 GiB) speculate |
| `generate` | 86 tok/s | 25 tok/s |
| `speculate -d 3` code / prose | 133 / 107 | 45 / 36 |

Decode output is identical to normal mode given the same (chunked) prefill. Prompts differ
only because they go through the fused path instead of the reference one, which rounds
differently. Against MTPLX that shows at a few uncertain prompt rows; see "One row vs. several"
in [findings](findings.md).

The cost per step is ~48 syncs (the CPU must see each visit's routing) plus the expert loads:
~250 MB a token at 86-82% hits, which came from the OS file cache here (18-29 GB/s). On a
machine without spare memory those reads hit the SSD. At ~6 GB/s that adds ~40 ms a token,
so expect roughly 14 tok/s for `generate` and ~17 for `speculate` there (estimated: measuring
it needs a purged file cache).

Also fixed while getting under 8 GB, in both modes:
- The kernel compile in `dispatch.cpp` no longer copies large weights into zero buffers.
- The drafter keeps one copy of each 8-bit weight (the packed one), and drops the bf16 folded
  table after its 8-bit copy is made.
Normal mode's peak went 16.4 -> 16.2 GB.

## Qwen4-35B-A3B

The same approach, with the numbers set by `qwen4_slot_policy()` (`src/expert_cache.cpp`). Of
normal mode's ~20 GB, 18.1 GB is the routed experts: 40 layers x 256 experts x 1.77 MB (4-bit,
groups of 64). The n-gram table already stays on disk in both modes. The mode turns on when the
machine has under 32 GiB, or less than normal mode's measured 23.2 GB peak plus 2 GB is
available at load. Slots: half the machine, less ~2.6 GB for the rest of the weights, the MTP
head and runtime, from 32 to 160 a layer (`INKSPEED_LOWMEM=1`: 96).

| machine (`INKSPEED_ASSUME_MEM_GB`) | slots | decode, MTP (greedy) | 4K prompt | peak footprint |
|---|---|---|---|---|
| 32 GiB+ with memory free | off | 90 tok/s | 2.5 s | 23.2 GB |
| 24 GB | 132 | 38 tok/s (90% hits) | | 12.3 GB |
| 16 GB | 76 | 32 tok/s (80% hits) | 7.4 s | 8.3 GB decode, 9.2 GB with a 4K prompt |

Measured on an M3 Ultra with the experts in the OS file cache (~14 GB/s). On a machine without
spare memory they come from the SSD; at 6 GB/s, the 16 GB row's ~100 MB a token adds ~16 ms.

How it works:
- `ExpertCache` is shared with Inkling. Its generic form takes each layer's safetensors names
  (switch up/gate/down weights, scales, biases) and keeps [slots, ...] buffers in each
  tensor's dtype, so MLX's `gather_qmm` runs on them unchanged. The routed ids go through the
  expert -> slot table first.
- Each MoE pass routes, reads the routed ids on the CPU (a sync), loads missing experts with
  `pread` into free or least-recently-used slots, then runs the experts. The MTP head's experts
  (0.5 GB) stay resident.
- **Prompts run their experts in batches.** A 1,024-row piece routes to nearly every expert of a
  layer, more than the slots. So the layer runs them in batches of at most `slots`, the
  resident ones first: each batch is loaded, runs only the (row, choice) pairs routed to it,
  and is added into the output (`Model::moe_batched`). Each piece reads a layer's experts about
  once. That took a 4K prompt from 65 s (9-row pieces, 435 GB read) to 7.4 s (54 GB).
  - Pieces are 1,024 rows (`INKSPEED_PREFILL=N`). For a 4K prompt at 76 slots: 512 rows peak
    at 8.6 GB and read 85 GB; 1,024 at 9.2 / 54; 2,048 at 10.1 / 45.
- Decode, verify and MTP rows (2 rows, at most 16 experts) always fit in one batch.

Sizing came from routing traces (`INKSPEED_ROUTELOG`, `bench/routesim.py --mb 1.77`) of a code
answer, an essay and a summary, 600 tokens each:
- Consecutive tokens share 40-46% of a layer's experts.
- Per-layer LRU hits 83-87% at 64 slots, 90-93% at 96, 94-96% at 128, within a few points of
  optimal (Belady). Past ~160 slots the rate stops climbing: what is left are first-time misses.
- At 96 slots a token reads ~50 MB of experts, against Inkling's ~250 MB at 48 slots.

Exactness:
- With every expert in slots (`INKSPEED_EXPERT_SLOTS=256`), `golden` gives the same numbers as
  normal mode.
- On an MLX 0.32.4 build (`make MLX=brew`), low-memory mode is bit-exact with mlx-lm, at 96 slots
  and at 32 (prompt in expert batches).
- On the default build, batches change how many rows a product reads, which MLX 0.32.2 rounds
  differently. Greedy text is identical to normal mode's with the same prompt pieces when no
  batching happens. With batching, it agrees within rounding (`INKSPEED_CHECK=1`: 13 of 200
  tokens differ from a one-pass read on a 4K prompt, all near-ties, as in normal mode).

The cost is the sync on every MoE pass (40 a decode step or verify round; the MTP head's experts
are resident), more than the loads: at 76 slots a round spends ~13 ms loading and ~44 ms more in
syncs and graph building. Predicting the next layer's
experts early would let loads overlap compute; that is the next step if this mode needs speed.
