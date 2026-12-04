# inkspeed

A C++ runner for **Inkling 2 Mini**, ported from MTPLX 2.13.3's Python reference path. It is
built on MLX's C++ API so that kernels can be swapped and measured one op at a time.

Its default output is **bit-exact** with MTPLX's own Python model: prefill logits, decode
logits, and the drafter's capture features all have a max |diff| of 0.

## Build

```sh
uv venv .venv && uv pip install --python .venv/bin/python mlx==0.32.2   # same MLX as MTPLX 2.13.3
brew install nlohmann-json cmake
cmake -S . -B build && cmake --build build -j
```

The build uses Xcode's macOS SDK. This machine's Command Line Tools ship a macOS 27 SDK that is
newer than their own linker, which then fails with `tapi error: unknown architecture arm64e.x1`.

The weights come from the MTPLX pack (`mtplx pull Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed`).
Set `INKSPEED_PACK=/path` to use a different pack directory.

## Commands

| command | what it does |
|---|---|
| `inkspeed generate "prompt" [-n N] [--temp T] [--raw]` | plain decode, one token per step, pipelined with `async_eval` |
| `inkspeed speculate "prompt" [-n N] [-d depth] [--temp T] [-q]` | DSpark draft + verify speculative decoding |
| `inkspeed golden [golden/golden.safetensors]` | compare against MTPLX's Python model (see `tools/golden.py`) |
| `inkspeed checkspec` | verify-then-rollback correctness checks |
| `inkspeed profile [steps] [width]` | graph-build and eval time per forward (after warm-up); width > 1 feeds distinct text rows like a real verify |
| `inkspeed ebench [width]` | the expert block alone over 48 visits with real weights (wide vs MLX) |
| `inkspeed tokenize "text"` | tokenizer check (default: the golden chat prompt) |

Environment knobs:

| variable | effect |
|---|---|
| `INKSPEED_FAST=0` | use the bit-exact reference path for decode/verify too (default: fused path) |
| `INKSPEED_EXPERTS=wide\|panel\|mlx\|shared` | force an expert implementation (default: wide for 1 row, panel for 2-8) |
| `INKSPEED_PANEL_GU=S,RPS,R,MC` / `_DN` | panel-product threadgroup layout (default 4,2,2,4) |
| `INKSPEED_HEAD_MIN=n` | fused output head from n rows up (default 1; 9 = always MLX's) |
| `INKSPEED_GPUTIME=1` | **GPU time per stage** from command-buffer timestamps (`profile`; see findings) |
| `INKSPEED_KBENCH=1` | time every fused stage in place, 32 copies each (warm caches: optimistic, see findings) |
| `INKSPEED_ABLATE=read,post,attn,proj,oproj,experts,...` | skip stage groups to measure their in-pipeline cost (wrong output) |
| `INKSPEED_ROUTESTATS=1` | print distinct experts per verify visit |
| `INKSPEED_WIRED_GB=40` | wired-memory limit for model buffers |
| `INKSPEED_FUSE=1` | allow MLX kernel fusion on the reference path: ~+24% speed, not bit-exact (see findings) |
| `INKSPEED_KERNELS=bias:ref,expert_inputs:metal` | per-op choice: custom Metal kernel vs MLX reference |
| `INKSPEED_COMPILE=pre,post,none` | which half of each layer visit runs through `mx::compile` |
| `INKSPEED_CHECK=1` | run every visit both compiled and uncompiled and print any differences |
| `INKSPEED_TIMING=1` | per-round draft / verify / commit timing in `speculate` |
| `INKSPEED_VISIT_TIMING=1` | per-visit-type GPU time (syncs after every visit, so slow) |
| `MLX_DISABLE_COMPILE=1` | MLX's own switch: turn off compile entirely |
| `MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER` | MLX command-buffer cuts; `main` defaults them to 100 ops / unlimited MB (see findings) |

## Layout, and where each piece came from

| file | contents | MTPLX source |
|---|---|---|
| `src/weights.*` | safetensors shards, config, affine-precision recipe, `linear()` | `model.load_target`, `precision.py` |
| `src/model.*` | 48-visit looped decoder, KV / conv state, tapes, `commit()` | `model.py`, `layout.py`, `cache.py`, `attention.stock_attention`, `projection.stock_messages` |
| `src/kernels.*` | Metal kernels plus pure-MLX references, and the op switchboard | `attention._bias_kernel`, `activations._quantizer` (sources copied verbatim) |
| `src/fast.*` | fused decode/verify path: ~20 Metal kernels written for this model | `fast/*.py` (design; the panel expert products follow `fast/experts.py`) |
| `src/gputime.*` | per-stage GPU timing from command-buffer timestamps | |
| `src/draft.*` | DSpark drafter: 3 blocks, Markov RNN head, folded vocab projection | `draft.py` |
| `src/tokenizer.*` | byte-level BPE with tiktoken ranks; the pre-split regex runs through macOS ICU (`libicucore`) | `tokenizer.json`, `chat_template.jinja` |
| `tools/golden.py` | dumps MTPLX reference logits and features (run with MTPLX's venv python) | |
| `tools/opbench.py` | per-op microbenchmarks at Inkling's shapes | |

### Model, in brief

- **24 layers run as 48 visits.** The order is layers 0–5, then the core layers 6–17 three
  times, then 18–23. Each visit has its own KV and convolution state.
- **Layer types.** 40 visits are sliding-window (1024) layers with static depthwise convolutions
  on K and V. 8 are global layers with input-dependent ("dynamic") convolutions and log-length
  query scaling.
- **Depth reads instead of plain residuals.** Every 6th layer closes a "block". Each layer reads
  the closed blocks plus its running input through learned queries (`read_blocks`).
- **Core passes 2 and 3.** Each core layer receives messages from the previous pass's block
  outputs, which four controllers (q, k, v, mlp) gate in.
- **Attention.** L2-clipped q and k, a value RMS norm, relative-position logit profiles, and a
  query-dependent sink. The sink is implemented as an extra zero key/value column in the bias.
- **MoE.** Top-8 of 128 sigmoid-routed experts, NVFP4 weights, with activations rounded to FP4
  by a custom kernel. Gate and up share one interleaved matrix, with soft caps on both.
- **Head.** 4-bit affine weights with a tanh soft cap of 30.

## Verification

- `golden`: MTPLX's Python model on the same prompt. Prefill logits for all 23 rows, the capture
  features at visits 5/23/41/48, and 32 teacher-forced decode steps all match with a max |d|
  of 0.
- `checkspec`: a 4-row taped verify, committed to k rows and then continued, matches a plain
  k-row forward then continued with a max |d| of 0. So rollback of the KV caches, sliding
  windows, and convolution state is exact.
- The tokenizer matches HF `tokenizers` on the chat prompt and on mixed Unicode, digit, and
  whitespace text.

## The fused decode/verify path (`src/fast.cpp`)

Forwards of 1–8 rows (decode steps and verify panels) take the fused path. Prompts (more than
8 rows) take the reference path. Both share one cache layout, so they mix freely.
`INKSPEED_FAST=0` turns the fused path off and restores bit-exactness.

Each layer visit drops from ~340 MLX nodes to ~13–20 launches:

| stage | launch(es) |
|---|---|
| depth read + input norms (+ message read and controller: read / down / mix / norm) | 1 (4) |
| q\|r\|gate\|k\|v projections, rows concatenated into one 4-bit matrix | 1 (3) |
| post: clips, short convs (static/dynamic), value norm, position scale, profiles, sink, conv tapes | 1 |
| KV append in place (`slice_update` into a preallocated buffer) | 2 |
| split-K attention reading the KV buffer, then reduce + sink + sigmoid gate | 2 |
| output projection (MLX) | 1 |
| tail: attention conv + residual + MLP depth read (+ controller) + norm + FP4 expert input | 1 (4) |
| experts, decode (W=1): router, gate/up + top-8 + activation, down + FP4 rounding, combine + MLP conv + residual | 4 |
| experts, verify panels (W>1): router, top-8 + plan of distinct experts, panel gate/up, activation + FP4, panel down, combine | 6 |
| output head (1-8 rows): 4-bit affine product, each weight decoded once for all rows, tanh cap fused | 1 |

**Panel experts.** A 4-row verify routes 32 (row, expert) pairs, but only ~19-21 of the experts
are distinct. The plan kernel lists the distinct experts and their member rows. Each product
threadgroup then takes one (distinct expert, 8-row tile) and applies every decoded weight word
to all members, so each expert's weights are read once per panel. The design is MTPLX's
(`fast/experts.py`): small 128-thread threadgroups, one code word per lane, and half2 FP4
decode. Gate/up runs at ~540 GB/s, close to the ~590 GB/s ceiling.

Accuracy against MTPLX's model over 32 decode steps: KL mean 9.8e-3; one of 32 argmax picks
differs (a near tie).
This is the same level of drift as MLX's own kernel fusion; only reduction order differs from
the reference. Rollback stays exact. The FP4 activation rounding reproduces MTPLX's kernel
bit for bit, including its 16-lane butterfly sum.

## Measured (M3 Ultra, 96 GB; 512 new tokens, greedy)

`bench/speed.sh` runs both prompts:

| engine | code tok/s | prose tok/s |
|---|---|---|
| Ollama | 42 | 31 |
| MTPLX, no speculation | 59 | 58 |
| MTPLX, default (depth 3) | 99–103 | 80–82 |
| inkspeed `generate`, reference path (exact) | 30 | 30 |
| **inkspeed `generate`, fused (default)** | **60** | **60** |
| inkspeed `speculate -d 3`, reference path | 52 | 40 |
| **inkspeed `speculate -d 3`, fused (default)** | **105** | **85** |

Acceptance and tokens per round match MTPLX's own stats on the same prompts (2.92 against
2.96 tokens a round on code). The speed comes from the target model's cost per row:

| `profile` eval time per step | before this round | now |
|---|---|---|
| 1-row decode | 20.0 ms | 16.1 ms |
| 4-row verify (distinct text rows) | 36.1 ms | 23.3 ms |

Where a 4-row verify's GPU time goes now (ms per step): expert gate/up 5.5, expert down 3.6,
attention post 1.7, MLP depth read (tail) 2.3 with its controller, expert activation 1.2,
projections 1.2, attention 1.2, router 1.0, output projection 0.9, plan 0.6, head 0.6.

## Findings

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

## What to try next

Each of these is under ~1.5 ms of a ~23.5 ms verify:
- **Expert down** (~420 GB/s against gate/up's ~540): rows are only 576 bytes, so a
  threadgroup moves half the bytes per launch overhead. Try longer row tiles or half-precision
  activations (MTPLX's `XH`).
- **Glue around the experts:** router + plan, and activation + down. Fuse them with a
  last-threadgroup-done pattern to drop two dependent launches a visit.
- **MLP depth read (tail), 57 µs, and post, 36 µs:** each is a chain of full-row reductions in
  one threadgroup per row. Split the rows across threadgroups with a second reduction pass.
- **A native replay engine (MTPLX's) and on-GPU acceptance.** MTPLX measured replay at only
  ~1 ms a verify over its MLX path, so this is lower value than it looked.

### Adding a kernel

1. Write the Metal source in `src/kernels.cpp` as an `mx::fast::metal_kernel` (see
   `relative_bias`), with the pure-MLX reference as the fallback branch.
2. Route the op through `use_metal("<name>")`.
3. Check bits with `INKSPEED_KERNELS=<name>:ref` against the default using `inkspeed golden`,
   and check speed with `inkspeed profile`.

Current reference status:
- **`bias:ref`** is bit-identical to the kernel.
- **`expert_inputs:ref`** is MTPLX's own non-Metal fallback. It is not bit-identical: it picks
  each 16-value block's FP4 scale by comparing summed rounding errors, and it sums in a
  different order than the kernel's lane butterfly, so near-ties pick the other scale. It drifts
  about as much as fusion does (prefill KL ≈ 0.2). The golden reference uses the Metal kernel.
