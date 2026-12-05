# inkspeed

A C++ runner for **Inkling 2 Mini**, ported from MTPLX 2.13.3's Python reference path. It is
built on MLX's C++ API so that kernels can be swapped and measured one op at a time.

Its default output is **bit-exact** with MTPLX's own Python model: prefill logits, decode
logits, and the drafter's capture features all have a max |diff| of 0.

## Quick start

```sh
make                      # build ./inkspeed (needs the MLX venv: see Build)
./download_model.sh       # the weights, 15.7 GB, from Hugging Face; links ./inkling2-mini
./inkspeed                # chat
```

The layout follows [ds4](https://github.com/antirez/ds4): one program for one model, with the
weights downloaded separately by a script.

| | |
|---|---|
| `./inkspeed` | multi-turn chat. `/help` lists commands (`/read FILE`, `/reset`, `/effort`, `/temp`, `/thinking`). Ctrl+C stops an answer. The context (KV cache) is kept between turns, so a turn prefills only what it adds. |
| `./inkspeed -p "prompt"` | answer one prompt and exit. The answer goes to stdout and the thinking to stderr. |
| `./inkspeed server` (or `./inkspeed-server`) | OpenAI-compatible API on `127.0.0.1:8000/v1`: chat completions with streaming and tool calls; thinking is returned as `reasoning_content`. |

Options: `-m PATH`, `--temp T` (default 1, the model's; 0 is greedy and fastest), `--effort E`
(thinking effort: `none`..`max` or 0–0.99, default 0.9), `--nothink`, `--hide-thinking`, `-n N`,
`-d N` (speculation depth), `--host`/`--port`. Everything runs with speculative decoding.

The model is looked for, in this order, at:
1. `-m PATH`
2. `$INKSPEED_MODEL`
3. inside the program (see `make dist-full`)
4. `./inkling2-mini`
5. `inkling2-mini` next to the program
6. MTPLX's copy (`~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed`)

`PATH` is a model directory or a pack file.

### Server notes

- One request runs at a time; other requests wait their turn.
- The last request's context is kept. A follow-up that extends it is prefilled only from where it
  differs, provided the assistant's `reasoning_content` is sent back. Otherwise the whole prompt
  is prefilled again, at about 480 tok/s: 13.5 s for a 6,500-token prompt.
- Unsupported: `stop` sequences, `n` > 1, images, and authentication. With `--host 0.0.0.0`,
  anyone who can reach the port can use the server.

## Distributing

`make dist` writes `dist/inkspeed`, a single 0.21 GB file that runs on any Apple Silicon Mac with
nothing installed. It holds:
- a small launcher (`src/stub.cpp`);
- inkspeed;
- MLX's two libraries and its Metal kernels.

On first run the launcher unpacks these into `~/Library/Caches/inkspeed/<hash>` and runs inkspeed
from there. Ship it next to `download_model.sh`. Make a link named `inkspeed-server` to it for
server mode.

`make dist-full` writes `dist/inkspeed-inkling2-mini` (15.6 GB): the same file with the weights
appended (minus the unused vision tower). It runs with no download, and the weights are read from
the file in place. The format is in `src/files.h`.

Two caveats:
- **First run is slow.** The first run of a fresh install decodes at about a third of full speed
  (31 vs 106 tok/s), because macOS compiles and caches every Metal kernel for the new binary.
  Later runs are at full speed.
- **Code signing.** The file is ad-hoc signed, and the payload after the code makes
  `codesign --verify` fail ("main executable failed strict validation"). It runs as downloaded with
  curl. A browser download gets quarantined, and Gatekeeper then wants a notarized app; clear it
  with `xattr -d com.apple.quarantine`.

The weights are Thinking Machines Lab's Inkling 2 Mini under Apache-2.0, as quantized by MTPLX. The
model card (`README.md`) goes along in `dist-full` and in what `download_model.sh` fetches.

## Build

```sh
uv venv .venv && uv pip install --python .venv/bin/python mlx==0.32.2   # same MLX as MTPLX 2.13.3
brew install nlohmann-json cmake
cmake -S . -B build && cmake --build build -j
```

The build uses Xcode's macOS SDK. This machine's Command Line Tools ship a macOS 27 SDK that is
newer than their own linker, which then fails with `tapi error: unknown architecture arm64e.x1`.

`make` wraps these (and links `./inkspeed` and `./inkspeed-server`); `make check` runs the
correctness checks.

## Commands

| command | what it does |
|---|---|
| `inkspeed generate "prompt" [-n N] [--temp T] [--raw]` | plain decode, one token per step, pipelined with `async_eval` |
| `inkspeed speculate "prompt" [-n N] [-d depth] [--temp T] [-q]` | DSpark draft + verify speculative decoding |
| `inkspeed golden [golden/golden.safetensors]` | compare against MTPLX's Python model (see `tools/golden.py`) |
| `inkspeed checkspec` | verify-then-rollback correctness checks |
| `inkspeed checkprefix` | a prompt prefilled whole vs. in pieces on one cache (what multi-turn chat relies on) |
| `inkspeed profile [steps] [width]` | graph-build and eval time per forward (after warm-up); width > 1 feeds distinct text rows like a real verify |
| `inkspeed ebench [width]` | the expert block alone over 48 visits with real weights (wide vs MLX) |
| `inkspeed tokenize "text"` | tokenizer check (default: the golden chat prompt) |

Environment knobs:

| variable | effect |
|---|---|
| `INKSPEED_FAST=0` | use the bit-exact reference path for decode/verify too (default: fused path) |
| `INKSPEED_EXPERTS=wide\|panel\|mlx\|shared` | force an expert implementation (default: wide for 1 row, panel for 2-8) |
| `INKSPEED_PANEL_GU=S,RPS,R,MC` / `_DN` | panel-product threadgroup layout (default 4,4,4,2) |
| `INKSPEED_HEAD_MIN=n` | fused output head from n rows up (default 1; 9 = always MLX's) |
| `INKSPEED_GPUTIME=1` | **GPU time per stage** from command-buffer timestamps (`profile`, `speculate`; see findings) |
| `INKSPEED_DISPATCH=mlx` | launch our kernels through `mx::fast::metal_kernel` instead of `src/dispatch.cpp` |
| `INKSPEED_PIPELINE=0` | `speculate`: one round at a time instead of queueing the next draft behind each verify |
| `INKSPEED_GPUTIME=peek` | GPU busy time and idle gaps per step, from every command buffer (no extra splits) |
| `INKSPEED_FOLD_BITS=8\|4\|16` | drafter's folded Markov table: 8-bit (default), 4-bit or bf16 |
| `INKSPEED_TREESTATS=1` | `speculate`: rank of the target's token in the drafter's scores at the first rejection |
| `INKSPEED_NORM_NT`, `INKSPEED_ACT_NT`, `INKSPEED_READ_P_NT` | threads per row for the norm (768), activation (576) and message read (768) |
| `INKSPEED_DRAFT_BITS=8\|4\|16`, `INKSPEED_DRAFT_MMA=0` | drafter block weights (8-bit through the matrix-unit product by default) |
| `INKSPEED_MMA_CT`, `INKSPEED_MMA_STEPS` | matrix-unit product: column tiles a simdgroup (1), 64-wide K steps a simdgroup (~9) |
| `INKSPEED_LOWMEM=1\|0`, `INKSPEED_EXPERT_SLOTS=N` | **low-memory mode**: on by itself on small machines (below); force it on (48 experts a layer) or off, or pick N |
| `INKSPEED_ASSUME_MEM_GB=N` | pretend the machine has N GB (to test the automatic low-memory choice) |
| `INKSPEED_ROUTELOG=path` | write every visit's routed experts (for `bench/routesim.py`) |
| `INKSPEED_CHUNK_PREFILL=1` | prefill in 8-row pieces of the fused path, as low-memory mode does (diagnostic) |
| `INKSPEED_PHASES=1` | CPU phases of a speculation round (graph build, encode, wait) |
| `INKSPEED_NODES=1` | `profile`: count the step graph's nodes by primitive |
| `INKSPEED_ATTN_CHUNK`, `INKSPEED_ATTN_MAXS` | attention keys per split (32) and max splits (64) |
| `INKSPEED_PROJ3=0`, `INKSPEED_QMV=1` | separate MLX projections / our 4-bit product everywhere |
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
| `src/session.*` | a conversation: target + drafter loaded once, the context kept between generations | |
| `src/chat.*` | the chat template in C++ (text, tool calls) and the output parser (thinking / text / tool calls) | `chat_template.jinja` |
| `src/cli.cpp`, `src/server.cpp` | interactive chat and `-p`; the OpenAI-compatible HTTP server | |
| `src/files.*`, `src/pack.h` | model files from a directory or a pack (one file, index at the end) | |
| `src/expert_cache.*` | low-memory mode's per-layer expert slots | |
| `src/dispatch.*` | light dispatch of our Metal kernels | |
| `src/stub.cpp`, `tools/mkdist.py` | the distributable launcher and the script that packs it | |
| `download_model.sh` | fetches the weights (pinned revision, SHA-256 checked) | |
| `tools/golden.py` | dumps MTPLX reference logits and features (run with MTPLX's venv python) | |
| `tools/opbench.py` | per-op microbenchmarks at Inkling's shapes | |
| `tools/gputrace.py`, `tools/tensors.py` | summarize a Metal System Trace export; list a pack's tensors | |
| `bench/` | `speed.sh` (the two benchmark prompts), `servers.py` (Ollama / MTPLX / inkspeed over HTTP), `routesim.py` (expert-cache simulator), `rawmetal.cpp` and `dispatch.cpp` (launch-cost microbenchmarks) | |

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
| **inkspeed `generate`, fused (default)** | **86** | **86** |
| inkspeed `speculate -d 3`, reference path | 52 | 40 |
| **inkspeed `speculate -d 3`, fused (default)** | **131** | **97** |
| inkspeed `speculate -d 4`, fused | 133 | 91 |

Speculation results depend a little on the exact numerics: a kernel change that moves a near
tie changes the text, and with it tokens per round. Compare runs on the same build.

| `profile` eval time per step | MTPLX parity (commit 543b8e6) | now |
|---|---|---|
| 1-row decode | 16.1 ms | 13.3 ms |
| 4-row verify (distinct text rows) | 23.3 ms | 21.5 ms |

A 4-row speculation round is ~24 ms: ~21.5 of verify GPU time, ~1.3 of drafter GPU time
(its two vocabulary-sized passes), and ~1 ms where the GPU waits for the CPU to build the next
round's graphs.

Where a 4-row verify's GPU time goes (ms per step, `INKSPEED_GPUTIME`): expert gate/up 5.2,
expert down 3.2, projections ~1.9, expert activation 1.1, attention 1.0, MLP depth read (tail)
with its controller 1.6, output projection 0.9, post 0.7, router 0.6, plan 0.6, head 0.6.
Each stage also carries ~3 µs of the marker's own command-buffer boundary (measured with a
one-thread kernel).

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

### Second round (after reaching MTPLX)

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

### Light dispatch (`src/dispatch.cpp`)

`mx::fast::metal_kernel` regenerates the kernel's whole source (our ~10 KB header included)
on every call and hashes it again at encode time to find the compiled library. `Kernel` wraps
that function. For each new input/output signature it compiles once through MLX (running the
kernel on zero inputs). It then keeps the pipeline, and every call makes a small primitive
that only binds buffers and dispatches. The verify graph build went from 1.89 to 1.01 ms a
round. Outputs are bit-identical. Speculation gained 3-4% (code d3 121 -> 125, prose 90 -> 93);
`generate` is GPU-bound and did not change.

### Panel layout re-sweep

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

### Pipelined rounds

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

### Drafter Markov table, and whether tree checking would pay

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

### Launch fusion (measured: does not pay here)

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

### Small kernels: their serial chains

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

### Matrix-unit product for the drafter (`mma_matmul`)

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

## Low-memory mode (automatic, or `INKSPEED_LOWMEM=1`)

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
only because they go through the fused path instead of the reference one.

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

## What to try next

- **Long contexts.** Every number above is for short prompts. With a 6,500-token prompt, prefill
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
