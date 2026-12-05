# Findings

What was measured on the way from MTPLX parity to the current speed, including what did not pay.

## General lessons

1. **Measure GPU time per stage in the real pipeline** (`INKSPEED_GPUTIME=1`). A marker primitive
   ends MLX's command buffer at each stage boundary, then reads the buffers' `GPUStartTime` /
   `GPUEndTime`. Run it with `MLX_MAX_OPS_PER_BUFFER=100000 MLX_MAX_MB_PER_BUFFER=10000000`
   so that only the markers cut buffers; Metal reports garbage times for empty buffers. This
   tool found the two largest wins below, which every other method missed:
   - **The controller's down product took 185 µs a call, 9 ms a verify.** It used 2-byte loads
     across 24 threadgroups; warm benchmarks showed ~20 µs. With 16-byte loads and 6
     simdgroups per output it takes 12 µs.
   - **Expert gate/up was already near the bandwidth ceiling.** The real gaps were in the glue
     around it.

   Each earlier method misled in its own way:
   - Warm copy benchmarks (`INKSPEED_KBENCH`) hit cache.
   - Ablation removes a dependency, so later stages overlap.
   - Running a stage twice lets the copies run concurrently: MLX only inserts a barrier on a
     real buffer hazard, and `mx::depends` creates none.
2. **MLX's per-buffer MB cap starved the GPU.** MLX cuts a command buffer at 50 MB of bound
   arrays, and every expert launch binds a whole expert table (hundreds of MB). So buffers
   held one or two launches. MLX allows ~10 buffers in flight, so `async_eval` returned only
   when the GPU was nearly idle, and the 1.6 ms graph build then left the GPU idle. Cutting
   buffers by op count only took `generate` from 55.7 to ~60 tok/s.
3. **Decode is launch-bound, not bandwidth-bound.** A dependent MLX launch costs 3–6 µs even
   when it does nothing (raw Metal: 1.7 µs). The arithmetic floor for a decode step is ~3 ms of
   weight reads. Cutting nodes 7× was the main win.
4. **Spread every weight-reading kernel across the GPU.** At ~800 GB/s over 80 cores, one
   threadgroup streams only ~10 GB/s. The controller matvecs first ran in one threadgroup per
   source; spreading them over many threadgroups took a step from 38.6 to 22.8 ms.
5. **Keep accumulators in registers.** Arrays indexed by a runtime row count (`acc[r]` with
   `r < W`) and large per-thread arrays spill to memory and run 3–10× slower. Use
   constant-bound unrolled loops with a guard. Better still, make the row count a compile-time
   constant (one kernel per width): the fused head went from 3 ms to 0.37 ms that way.
6. **Use arithmetic for FP4 decode, not a `constant` table.** That's how MLX does it; a
   per-lane table index serializes the constant cache.
7. **Warm, isolated benchmarks mislead.** Re-running a stage on the same weights hits cache.
   `mx::depends` orders evaluation but adds no GPU barrier, so "chained" copies can still
   overlap. Use `INKSPEED_GPUTIME` (finding 1).
8. **JIT compilation of Metal kernels happens on first use.** Warm up before timing (`profile`
   does).
9. **Expert products.** A dependent 21 MB stream peaks near 590 GB/s. Real verify panels touch
   ~19-21 distinct experts per 32 routed rows. My first shared-read kernels (big threadgroups,
   wide loads) lost to the unshared ones. MTPLX's layout wins: many small threadgroups, one
   expert and 8 output rows each, one code word per lane. It reaches ~540 GB/s on gate/up, and
   the rows that share an expert ride along almost free.

## Second round (after reaching MTPLX)

What moved the numbers:
- **Attention in 32-key splits** (was 128): at real context lengths a split's serial loop over
  keys was the cost. Attention + reduce went from ~71 to ~35 µs a visit; `generate` 60 -> 67.
- **Depth reads with 768 threads per row** (3 values a thread): the MLP read with its FP4
  epilogue went from 57 to 29 µs.
- **One-row experts:** gate/up in the panel layout with the top-8 inside (GU7, 58 -> 46 µs);
  down with a parallel FP4 prologue and 128 channels per threadgroup (49 -> 38 µs). Together
  with the reads, `generate` went from 67 to 77.
- **Router** with one threadgroup per expert and 16-byte loads (20 -> 12 µs at 4 rows).
- **Fewer graph nodes:** the conv-state rollback used `take(arange)`, which MLX expands into
  a gather kernel plus transposes per tensor (192 gather kernels a step); it is now a slice.
  The step graph went from ~2,600 to ~1,900 nodes.
- **Smaller ones:** post writes K/V rows straight into the cache, the three projections of a
  visit with three sources share one launch, and FP4 down inputs are stored as half.

Tried and dropped (measured, no gain):
- **Adaptive draft depth** (MTPLX's `DepthByYield` idea). Neither a single acceptance rate
  nor per-position rates beat a fixed depth 3 on these texts. Acceptance is steady within a
  text, and real rounds grow by ~2 ms per extra row, not the profiled ~3.
- **A frequency table for the drafter** (MTPLX's `draft_table`, also off by default there).
  Token ids are not frequency-ordered in this vocabulary (only 34-48% of generated tokens are
  below id 32,768), and there was no corpus to rank by.
- **Prebuilding the next round's graphs for every outcome** while the GPU runs a verify. The
  output was identical, but MLX's CPU costs (encode ~3 µs a node, build, and ~1 ms to free a
  3,000-node graph) doubled the CPU work per round, and the CPU became the bottleneck.
- **Our 4-bit product for single projections**: MLX's `quantized_matmul` is as fast or faster
  for these sizes. Ours only wins where it replaces three launches with one.
- **Register prefetch of the down weights** (36 registers): occupancy loss made it slower.

## Light dispatch (`src/dispatch.cpp`)

`mx::fast::metal_kernel` regenerates the kernel's whole source (our ~10 KB header included)
on every call and hashes it again at encode time to find the compiled library. `Kernel` wraps
that function. For each new input/output signature it compiles once through MLX (running the
kernel on zero inputs). It then keeps the pipeline, and every call makes a small primitive
that only binds buffers and dispatches. The verify graph build went from 1.89 to 1.01 ms a
round. Outputs are bit-identical. Speculation gained 3-4% (code d3 121 -> 125, prose 90 -> 93);
`generate` is GPU-bound and did not change.

## Panel layout re-sweep

The panel products' layout was last tuned before the half activations and the other kernel
changes. A new sweep picked 4 simdgroups x 4 rows, all 4 in one step, 2 routed rows a pass
(was 4,2,2,4) for both gate/up and down. At 4 rows, down went 72 -> 60 µs (446 -> 528 GB/s),
gate/up 115 -> 105 µs (553 -> 605 GB/s), and the verify step 20.9 -> 19.9 ms. It is faster
at 2, 3 and 5 rows too. In interleaved runs `speculate -d 3` on code went ~120 -> ~125.
The old "~590 GB/s ceiling" (finding 9) was really a limit of the layout.

- **Quantizing the drafter blocks** (bf16 on disk, ~495 MB read a round, ~1.0 ms of GPU).
  Drafts only steer acceptance, so 8-bit is safe (acceptance unchanged), but nothing got
  faster. MLX's `quantized_matmul` at 8 rows is slower than its bf16 matmul (gate/up 169 vs
  157 µs a block), and so is our `fast_qmv` extended to 8 bits (234 µs). At 8 rows each
  simdgroup re-reads all 8 input rows (up to 74 KB) to use 4 output rows of weights (4.6 KB),
  and float32 or 16-byte-load variants were slower still. It needs a simdgroup-matrix kernel.

## Pipelined rounds

`INKSPEED_GPUTIME=peek` wraps the Metal queue's buffer creation, so it sees every command
buffer MLX makes without splitting any. It showed 1.3 ms of GPU idle in a 24 ms round, in two
places:
- **~800 µs after each verify.** The CPU wakes (~130-170 µs after the GPU ends; MLX's event
  wait, and polling `is_available` only saves ~35 µs). It then builds commit + observe + draft
  (483 nodes, ~0.9 ms to encode) before the GPU has work again.
- **0-700 µs before each verify.** Its graph wasn't built yet when the drafter finished.

Neither depends on graph size alone. The next draft simply needs the accepted count. So the
round now computes that count on the GPU (`cumprod` of guess == target) and queues the next
draft right behind the verify. The drafter observes every verify row. Its attention masks the
rows past the accepted count, RoPE takes the offset as a GPU array, and the CPU trims the
extra rows (`settle`) once it has read the result. The CPU then builds the next verify while
the GPU runs that draft. Idle went 1.28 -> 0.41 ms a round. Text and rounds are unchanged, and
`speculate -d 3` went ~125 -> ~131 code, ~94 -> ~97 prose. Sampling (`-t > 0`) keeps the old
loop.

Also measured, no gain: polling instead of MLX's blocking wait (+0.4%, burns a core), starting
commit + observe early with their own `async_eval`, and 25-200 ops per command buffer (100
stays).

## Drafter Markov table, and whether tree checking would pay

- **8-bit folded Markov table** (default). The Markov pass reads the `[vocab, 256]` table once
  per guess (103 MB in bf16). At 8 bits it takes 734 -> 580 µs a round, with the same rounds and
  acceptance. 4-bit reaches 530 µs (466 µs through `fast_qmv`) but costs ~1% tokens a round.
  What remains is the chain of small per-guess ops, not the table.
- **Tree checking measured, not built** (`INKSPEED_TREESTATS`). At the first rejected position,
  the target's token was the drafter's 2nd choice in 18% (code) and 19% (prose) of depth-3
  rounds. But a tree has to choose its branch in advance. One extra row as an alternative at
  position 0 gains a token in only ~6% (code) / ~9% (prose) of rounds (+2-4% tokens a round).
  A verify row costs ~+2.5-3 ms a round (+10-12%; each row brings ~5 more experts), and the
  short convolutions would need per-branch state. It loses. Prose's misses are mostly beyond
  the top 8 (33-37% of rounds), where only a better drafter helps.

## Launch fusion (measured: does not pay here)

A 4-row verify launches ~860 kernels (1,278 of ours counting outputs, plus 68 MLX products).
Chaining 768 extra dependent copies into the step costs 1.6-2.8 ms, so a launch boundary is
~2-3.5 µs. `bench/rawmetal.cpp` shows MLX's style (concurrent encoder + buffer barriers) costs
about the same as a serial encoder (1.8-2.3 vs 1.7-1.8 µs GPU a dispatch). So the barriers aren't
the cost; draining and refilling the GPU is. Two fusions, both slower:
- **Router + plan, the last threadgroup building the plan** (atomic counter): +0.3 ms a verify,
  -3% end to end. The plan then runs serially after every router threadgroup, which costs more
  than the boundary it saves. It also needs care: plain stores from other threadgroups were
  not visible to the last one even after a device fence (2,999 of 3,000 stress runs wrong);
  atomic stores and loads were (0 wrong). And independent graphs can run the same launch
  concurrently, so a shared counter deadlocks the step (`checkspec` hung).
- **The plan rebuilt inside every gate/up threadgroup** (as GU7 does for one row): +3.3 ms a
  verify. With ~6,000 threadgroups keeping the GPU full, the per-threadgroup prologue is not
  hidden.

A small kernel's cost here is mostly its own serial latency, not the boundary around it. What
would still help is making individual small kernels faster, not merging launches.

## Small kernels: their serial chains

Profiling the small kernels one by one showed the cost was serial latency inside them:
- **Threadgroup reductions.** After the barrier, every thread summed all `nsg` partials from
  threadgroup memory: ~240 serial loads for a 768-thread read with 10 sums. Now each simdgroup
  loads one partial a lane and finishes with `simd_sum` / `simd_max`. The tail read went
  27.9 -> 18.0 µs, and the attention read 13.5 -> 10.9 µs.
- **FP4 epilogues are long serial chains per value**, so fewer values a thread wins:
  - The final norm + FP4 went from 256 to 768 threads a row (37.9 -> 16.9 µs).
  - The activation went from 384 to 576 threads a pair (19.9 -> 14.3 µs).
  - The message read went to 768 threads (16.8 -> 14.3; 256 had won under the old reductions).

The 4-row verify went 20.1 -> ~18.8 ms, and `generate` went 78 -> 86 tok/s. Numerics moved
within the fast path's tolerance (golden KL mean 9.5e-3 -> 6.7e-3, argmax 100%). That changed
the code benchmark's text (170 -> 179 rounds), so its tok/s held while rounds got ~5% shorter.
The projections at 4 rows (~300 GB/s) didn't respond to layout: the same input re-read limit
as the drafter (see below).

## Matrix-unit product for the drafter (`mma_matmul`)

The drafter's blocks run 8 rows through bf16 linears (~495 MB a round). 8-bit only pays with a
kernel that is fast at 8 rows, and two straightforward versions weren't:
- **Dequantize into a threadgroup tile, then `simdgroup_load` + MMA**: ~340-375 GB/s, no faster
  than bf16. Every weight goes through threadgroup memory twice (store, matrix load). And with
  one 8-column tile per simdgroup the x reloads cost more than the weights (fixed by split-K,
  not by sharing x across 4 tiles, which was slower).
- **Repacked weights** (`mma_pack`): per (8-row tile, 64-wide step) the 16 bytes a lane needs
  for its B-fragment elements are stored together. An 8x8 fragment's lane holds (row
  ((l/4)&4) + (l/2)%4, cols ((l/4)&2)*2 + (l%2)*2 and +1), as MLX's steel `BaseMMAFrag`. So a
  lane loads 16 bytes and dequantizes straight into `thread_elements()`: no threadgroup memory
  and no barriers in the loop. Split-K: ~9 steps a simdgroup, summed at the end. One column tile
  a simdgroup beat 2 and 4.

Per drafter block: gate+up 137 -> 87 µs (~490 GB/s of 8-bit), down 99 -> 68, attention + out
180 -> 161. Acceptance and rounds are identical to bf16, and speculation is +1-2%.

The same kernel with a 4-bit packing (8 bytes a lane a step), measured on the target's 4-bit
products at 4 rows, lost to what is there:
- projections 37 -> 45 µs
- output projection 19 -> 27 µs
- head 582 -> 603 µs (550 with 4 tiles a simdgroup and 4 steps)

Sharing each x fragment across 2-8 column tiles made it slower, not faster. So it isn't x
traffic: at 4 bits a step carries only 256 bytes of weights per simdgroup against 8 MMAs and
their loads. The matrix units pay off where they replace bf16 reads, not against 4-bit matvecs.

## One row vs. several: a rounding split, and why it shows

Prompts run through the fused path (`INKSPEED_CHUNK_PREFILL`, and low-memory mode) matched
MTPLX worse than the other paths:

| path | argmax match | mean KL |
|---|---|---|
| reference path | 100% | 0 |
| fused path, 1-row pieces | 91% | 0.14 |
| fused path, 2- to 8-row pieces | 74% | 0.44 |

The result was the same at every width from 2 to 8, and the wrong rows were the same ones each
time. `checkrows` shows that 2-, 3-, 4- and 8-row forwards agree with each other almost exactly
and differ from 1-row forwards. With `INKSPEED_QMV=1` that difference is 0. So the only
difference is the attention projections: one row runs through our 4-bit product, several rows
through MLX's `quantized_matmul`. The two add up in a different order.

That one-ulp differences grow to KL 1-5 at a few prompt rows is a property of the model. Its
expert inputs are rounded to FP4, which is a step function. A value nudged across a rounding
boundary jumps a whole FP4 step, and that difference carries through 48 visits.

It shows only where the next token is uncertain. In the template's system line, rows 3-8 and
16 are affected, while confident rows match to 1e-9. MLX 0.32.4's `quantized_matmul` rounding
change gives the same picture on the reference path. In speculation, a 4-row verify agrees with
single steps to KL ~3e-3. Neither path is wrong; they round differently.

## What to try next

- **Long contexts.** Every number in these docs is for short prompts. With a 6,500-token prompt, prefill
  runs at 480 tok/s and decode drops from 106 to 45 tok/s. The global-attention visits read the
  whole cache every step, which suggests that attention (or how it reads the cache) is what grows.
  It hasn't been profiled yet.

- **Launch replay** (MTPLX's route): record a step's launches once and replay them. With
  pipelined rounds the CPU work is mostly hidden behind the GPU, and ~0.4 ms of idle is left a
  round, so this matters less now than it did.
- **Shorter serial paths in the small kernels**: the reads (13-28 µs), plan (13), activation
  (19), attention reduce (6-10) and controller kernels (9-13) are latency-bound. Find their
  serial chains (barriers, loops over rows, top-8 rounds) rather than fusing launches.
- **Projections at 4 rows** (~300 GB/s): neither `fast_qmv` layouts nor the matrix units
  helped. A matvec that holds more output rows per lane in registers, with half inputs, is
  untried.
- **Drafter per-guess chain**: the Markov pass is ~15 small dependent ops per guess (gather,
  small product, gates, the vocabulary product, add, argmax); one kernel per guess would cut most
  of ~0.5 ms.
- **Drafter vocabulary passes** (~1.2 ms a round): fuse the Markov bias product with its
  argmax, and score the base head and the bias in one kernel per guess.
- **Expert down** (~440 GB/s against gate/up's ~570) and the glue around the experts:
  router + plan, activation + down, combine. Each is under ~1 ms a verify.
