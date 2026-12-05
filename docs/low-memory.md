# Low-memory mode (automatic, or `INKSPEED_LOWMEM=1`)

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
