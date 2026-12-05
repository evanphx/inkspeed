# Development

Commands and knobs for measuring and changing inkspeed.

## Building

`make` configures and builds with CMake (`cmake -S . -B build && cmake --build build -j`), and
links `./inkspeed` and `./inkspeed-server` to the build.

MLX is built from the `third_party/mlx` submodule as part of the same CMake build and linked
statically. The submodule is pinned to v0.32.2, MTPLX's version, which keeps the reference path
bit-exact with MTPLX and keeps the MLX internals that `src/dispatch.cpp` uses (device, command
encoder, `CustomKernel` state) at a known version.
- **First build:** about 2 minutes here (450 s of CPU). It needs Xcode's Metal compiler, and the
  network the first time it configures: MLX's CMake fetches metal-cpp, json and fmt.
- **Deployment target:** `CMAKE_OSX_DEPLOYMENT_TARGET` (default 14.0) applies to MLX and
  inkspeed alike.
- **Upgrading MLX:**
  1. `git -C third_party/mlx fetch --depth 1 origin tag vX.Y.Z && git -C third_party/mlx checkout vX.Y.Z`
  2. Rebuild and run `make check`.
  3. Commit the submodule.
- **MLX's installed static CMake package** names a `jaccl::jaccl` target it never exports, which
  is one reason MLX is built in-tree rather than installed and found.

Other sources, chosen when `build/` is first configured:
- **`make MLX=brew`** (`-DINKSPEED_MLX=brew`) uses Homebrew's MLX (`brew install mlx`).
- **`make MLX=venv`** uses the MLX 0.32.2 wheel in `.venv`:

  ```sh
  uv venv .venv && uv pip install --python .venv/bin/python mlx==0.32.2
  ```

The code builds against 0.32.2 and 0.32.4. 0.32.4 added an argument to `gather_qmm`, and
`gather_qmm_nvfp4` (`src/weights.h`) picks whichever signature it finds. `make dist` packs
whatever the build linked:
- **The static build:** the binary and `mlx.metallib`. MLX finds the metallib next to the binary.
- **The library builds:** MLX's libraries are packed too, with Homebrew's absolute library paths
  rewritten to `@rpath`.

The build uses Xcode's macOS SDK. Some Command Line Tools releases ship a macOS SDK newer than
their own linker, which then fails with `tapi error: unknown architecture arm64e.x1`. Pass
`-DCMAKE_OSX_SYSROOT=...` to pick another SDK.

## Commands

| command | what it does |
|---|---|
| `inkspeed generate "prompt" [-n N] [--temp T] [--raw]` | plain decode, one token per step, pipelined with `async_eval` |
| `inkspeed speculate "prompt" [-n N] [-d depth] [--temp T] [-q]` | DSpark draft + verify speculative decoding |
| `inkspeed golden [golden/golden.safetensors]` | compare against MTPLX's Python model (see `tools/golden.py`) |
| `inkspeed checkspec` | verify-then-rollback correctness checks |
| `inkspeed checkprefix` | a prompt prefilled whole vs. in pieces on one cache (what multi-turn chat relies on) |
| `inkspeed checkrows` | the fused path at 2, 3, 4 and 8 rows a forward vs. 1 row, per prompt row |
| `inkspeed profile [steps] [width]` | graph-build and eval time per forward (after warm-up); width > 1 feeds distinct text rows like a real verify |
| `inkspeed ebench [width]` | the expert block alone over 48 visits with real weights (wide vs MLX) |
| `inkspeed tokenize "text"` | tokenizer check (default: the golden chat prompt) |
| `inkspeed qcommit -m ./qwen4-35b-a3b` | Qwen4 rollback exactness: verify 2 or 8 rows, keep k; the dropped rows mustn't change the next token's logits |
| `inkspeed qrows -m ./qwen4-35b-a3b` | Qwen4: the time of one taped verify pass of 1–16 rows of new text |

Environment knobs:

| variable | effect |
|---|---|
| `INKSPEED_FAST=0` | use the bit-exact reference path for decode/verify too (default: fused path); Qwen4: no `mx::compile` |
| `INKSPEED_EXPERTS=wide\|panel\|mlx\|shared` | force an expert implementation (default: wide for 1 row, panel for 2-8) |
| `INKSPEED_PANEL_GU=S,RPS,R,MC` / `_DN` | panel-product threadgroup layout (default 4,4,4,2) |
| `INKSPEED_HEAD_MIN=n` | fused output head from n rows up (default 1; 9 = always MLX's) |
| `INKSPEED_GPUTIME=1` | **GPU time per stage** from command-buffer timestamps (`profile`, `speculate`; see [findings](findings.md)) |
| `INKSPEED_DISPATCH=mlx` | launch our kernels through `mx::fast::metal_kernel` instead of `src/dispatch.cpp` |
| `INKSPEED_PIPELINE=0` | `speculate`: one round at a time instead of queueing the next draft behind each verify |
| `INKSPEED_GPUTIME=peek` | GPU busy time and idle gaps per step, from every command buffer (no extra splits) |
| `INKSPEED_FOLD_BITS=8\|4\|16` | drafter's folded Markov table: 8-bit (default), 4-bit or bf16 |
| `INKSPEED_TREESTATS=1` | `speculate`: rank of the target's token in the drafter's scores at the first rejection |
| `INKSPEED_NORM_NT`, `INKSPEED_ACT_NT`, `INKSPEED_READ_P_NT` | threads per row for the norm (768), activation (576) and message read (768) |
| `INKSPEED_DRAFT_BITS=8\|4\|16`, `INKSPEED_DRAFT_MMA=0` | drafter block weights (8-bit through the matrix-unit product by default) |
| `INKSPEED_MMA_CT`, `INKSPEED_MMA_STEPS` | matrix-unit product: column tiles a simdgroup (1), 64-wide K steps a simdgroup (~9) |
| `INKSPEED_LOWMEM=1\|0`, `INKSPEED_EXPERT_SLOTS=N` | **low-memory mode**: on by itself on small machines ([low-memory mode](low-memory.md)); force it on (Inkling 48 experts a layer, Qwen4 96) or off, or pick N |
| `INKSPEED_ASSUME_MEM_GB=N` | pretend the machine has N GB (to test the automatic low-memory choice) |
| `INKSPEED_ROUTELOG=path` | write every visit's routed experts (for `bench/routesim.py`; Qwen4: decode and verify passes, `--mb 1.77`) |
| `INKSPEED_CHUNK_PREFILL=N` | prefill in N-row pieces (1-8) of the fused path, as low-memory mode does (diagnostic) |
| `INKSPEED_GOLDEN_ROWS=1` | `golden`: KL and argmax match for every prompt row (Qwen4: by 512-row stretch) |
| `INKSPEED_PREFILL=N` | Qwen4: prompt piece size (default 2048, as mlx-lm; low-memory mode 1024) |
| `INKSPEED_NODES=1` | Qwen4: a decode step's ops by primitive (`profile` has it for Inkling) |
| `INKSPEED_MTP=0` | Qwen4: no MTP speculation (with `INKSPEED_DFLASH=0` too: the plain, bit-exact decode path) |
| `INKSPEED_DFLASH=0` | Qwen4: don't use the DFlash 2 draft (`=1` uses it in low-memory mode too) |
| `INKSPEED_DRAFT=dir` | Qwen4: the DFlash 2 draft's directory (default: `dflash2/` in the model) |
| `INKSPEED_DFLASH_ROWS=N` | Qwen4: always verify N rows of the draft's (no MTP rounds, no adaptive length) |
| `INKSPEED_DFLASH_DEBUG=1` | Qwen4: print each speculation round's proposals and the target's tokens |
| `INKSPEED_CHECK=1` | Qwen4, greedy: read the finished text again in one pass and count emitted tokens that weren't its top choice (`=2`: also a token-at-a-time replay) |
| `INKSPEED_TIMING=1` | Qwen4: per-token (or, speculating, per-round) time, how many proposals were kept, and the peak memory |
| `INKSPEED_PHASES=1` | CPU phases of a speculation round (graph build, encode, wait) |
| `INKSPEED_NODES=1` | `profile`: count the step graph's nodes by primitive |
| `INKSPEED_ATTN_CHUNK`, `INKSPEED_ATTN_MAXS` | attention keys per split (32) and max splits (64) |
| `INKSPEED_PROJ3=0`, `INKSPEED_QMV=1` | separate MLX projections / our 4-bit product everywhere |
| `INKSPEED_KBENCH=1` | time every fused stage in place, 32 copies each (warm caches: optimistic, see [findings](findings.md)) |
| `INKSPEED_ABLATE=read,post,attn,proj,oproj,experts,...` | skip stage groups to measure their in-pipeline cost (wrong output) |
| `INKSPEED_ROUTESTATS=1` | print distinct experts per verify visit |
| `INKSPEED_WIRED_GB=40` | wired-memory limit for model buffers |
| `INKSPEED_FUSE=1` | allow MLX kernel fusion on the reference path: ~+24% speed, not bit-exact (see [findings](findings.md)) |
| `INKSPEED_KERNELS=bias:ref,expert_inputs:metal` | per-op choice: custom Metal kernel vs MLX reference |
| `INKSPEED_COMPILE=pre,post,none` | which half of each layer visit runs through `mx::compile` |
| `INKSPEED_CHECK=1` | run every visit both compiled and uncompiled and print any differences |
| `INKSPEED_TIMING=1` | per-round draft / verify / commit timing in `speculate` |
| `INKSPEED_VISIT_TIMING=1` | per-visit-type GPU time (syncs after every visit, so slow) |
| `MLX_DISABLE_COMPILE=1` | MLX's own switch: turn off compile entirely |
| `MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER` | MLX command-buffer cuts; `main` defaults them to 100 ops / unlimited MB (see [findings](findings.md)) |

## Adding a kernel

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
