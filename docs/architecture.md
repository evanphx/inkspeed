# Architecture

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
