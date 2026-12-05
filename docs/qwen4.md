# Qwen4-35B-A3B: port plan

Qwen4-35B-A3B (Apache-2.0, released 2026-12-04) runs in inkspeed next to Inkling 2 Mini. `-m`
picks the model from its `config.json`.

## Status

Phases 1–4 are done: the model interface, the tokenizer and chat encoding, the reference port,
and integration. Speed (phase 5) has not started.

- **Tokenizer:** 11 of 11 test strings tokenize exactly as Hugging Face's tokenizer does.
- **Chat encoding:** 6 of 6 conversations render token for token as the reference encoder
  (`encoding_qwen4.py`).
  - The conversations cover tools, tool calls with string and object arguments, reordered tool
    results, reasoning history, multi-part content, `off` effort, and control tokens typed into
    user text.
- **Model, bit-exact with mlx-lm** (max |diff| 0) when built against MLX 0.32.4
  (`make MLX=brew`), with the reference on 0.32.5:
  - every row of a 30-token prompt and 32 decode steps;
  - every row of a 4,247-token prompt and 32 decode steps at that context. Past the 2,048-token
    budget, the QSA indexer picks the attended blocks. That test uses mlx-lm's masked dense
    path (`tools/qwen4_golden.py --dense`); its fused sparse kernel rounds differently.
- **Default build (MLX 0.32.2):** close but not exact against the reference: prompt argmax
  86.7%, mean KL 0.028; decode 93.8%, 0.024.
  - The cause is the `quantized_matmul` rounding change after 0.32.2 (see findings).
  - Inkling needs 0.32.2 to be exact with MTPLX, and Qwen4 needs 0.32.4 or later to be exact
    with mlx-lm.
- **Chat, `-p` and the server all work**, including streaming, tool calls and multi-turn cache
  reuse.

| | inkspeed | mlx-lm (PR #2140) |
|---|---|---|
| decode, short context | 45–52 tok/s | 62 tok/s |
| peak memory | about 20 GB + KV (the n-gram table stays on disk) | 31.5 GB |

Decode isn't pipelined yet. The n-gram rows are read from disk on the CPU, so each token's id
has to reach the CPU before the next step can be built.

## Sources

| what | where |
|---|---|
| weights we run | `mlx-community/Qwen4-35B-A3B-4bit-text`: 31.3 GB, 4-bit affine, group size 64 (the router and norms stay bf16); no MTP head, no vision |
| MTP head (speculation) | only in `Qwen/Qwen4-35B-A3B` (bf16) and `-FP8`; we'd fetch just the `mtp.*` tensors and quantize them |
| reference model (MLX) | mlx-lm `mlx_lm/models/qwen4_exp/` with PR #2140 (`checkpoint.py` maps the checkpoint), commit 7b35ab5 |
| reference model (authoritative) | transformers `models/qwen4_moe/modeling_qwen4_moe.py` |
| chat encoding | `encoding_qwen4.py` in the Qwen repo; ChatML |

## The model, as the reference runs it

- **Layers.** 40 layers, hidden size 2048. Every 4th layer (3, 7, … 39) is QSA attention; the
  other 30 are Gated DeltaNet. Each layer is followed by an MoE.
- **Hyper-connections.** The residual is 4 streams of 2048, so `h` is [B, T, 8192].
  - Before each attention block and each MoE, a `GatedResidual` does the following:
    1. RMS-norms each stream.
    2. Runs a low-rank (256) down/up projection that produces per-channel sigmoid weights.
    3. Takes the weighted mean over the streams as the block input.
    4. Produces 4 "inject" gates (`2·sigmoid`) that scale the block output added back to each
       stream.
  - A final mixer, with no inject gates, merges the streams for `lm_head`.
- **Gated DeltaNet.**
  - Projections: `in_proj_qkv` (2048 → 8192), z (→ 4096), and a and b (→ 32).
  - A depthwise causal convolution of size 4 over qkv, then SiLU.
  - q and k: 16 heads × 128, repeated to 32. v: 32 heads × 128.
  - q and k are L2-normalized with the 1/√d scale folded into q.
  - Gates: `g = exp(-exp(A_log)·softplus(a + dt_bias))` and `β = sigmoid(b)`.
  - The recurrence runs on state S [32, 128, 128] in f32: `S = g·S`, `δ = (v − S·k)·β`,
    `S += δ⊗k`, `y = S·q`.
  - Output: a gated RMSNorm with z (sigmoid), then `out_proj`.
- **QSA attention.**
  - `q_proj` gives q (16 heads × 256) and a sigmoid output gate. KV heads: 2.
  - q and k are RMS-normed. RoPE covers the first 64 of the 256 dimensions, θ = 1e7.
  - An **indexer** scores past 4-token blocks: an MQA with 4 heads × 128, keys mean-pooled per
    block, and score `Σ_heads relu(q·k)`. Each query reads the top 512 blocks (2,048 tokens)
    plus its own partial block.
  - While the context fits in 2,048 tokens this is plain causal attention.
- **MoE.**
  - 256 experts with FFN width 512, top 8, plus 1 shared expert gated by `sigmoid(gate(x))`.
  - The router takes the softmax over the top-8 logits only; its input is f32.
- **PLE (n-gram embedding), layer 1 only** (the second layer).
  - Hash: for each token, splitmix64-derived odd multipliers hash the bigram and trigram
    (EOS-aware history). That gives 16 table rows: 8 heads × 2 n-gram sizes, from tables of
    about 10M rows × 128.
  - Mixing: `key_proj` and `value_proj` produce a per-stream sigmoid gate (signed √ of q·k).
  - A dilated (3) depthwise convolution of size 4 follows.
  - The table is 20.5B parameters, about 11.5 GB at 4 bits, but a token reads only 16 rows.
- **Head.** `lm_head` (248,320 × 2048, 4-bit). There's no final norm, because the mixer
  normalizes.

## What carries over, what's new

| | |
|---|---|
| reused as is | session (multi-turn reuse), CLI, server, files and packs, `download_model.sh` pattern, launcher / `make dist`, light dispatch, vendored MLX |
| reused with changes | `Session` drives an interface (forward, commit/rollback, head, drafter) instead of Inkling's `Model`; the expert cache (`pread`) generalizes to the n-gram table and, in low-memory mode, to experts |
| new | Qwen tokenizer (Qwen3.5 BPE), ChatML encoding with `<think>` and `<tool_call>`, the model above, DeltaNet state rollback, MTP drafter |

## Phases

1. **Model interface.** Pull a model interface out of `session.cpp` and `main.cpp`, so Inkling
   is one implementation and the chat, server and `-m` pick by `config.json` `model_type`.
   Inkling stays bit-exact.
2. **Tokenizer and chat encoding.** Load Qwen's BPE from `tokenizer.json`, port
   `encoding_qwen4.py` (effort `off`/`low`/`high`/`xhigh`, tool calls), and check the token ids
   against the reference.
3. **Reference-path model.** A C++ port on MLX ops, following mlx-lm's `qwen4_exp`.
   - DeltaNet: the ops recurrence first, a kernel later.
   - QSA: dense causal attention plus the indexer, which only selects past 2,048 tokens.
   - The n-gram table read with `pread` rather than loaded (11.5 GB not resident).
   - Check: logits and greedy tokens against mlx-lm on the same prompts, the analogue of
     `golden`.
4. **Integration.** `inkspeed -m models/Qwen4… -p …`, chat and server, plus a download script
   target.
5. **Speed.**
   - Profile, then fused kernels where they pay (the hyper-connection mixers, DeltaNet step,
     router, small norms).
   - MTP speculation: fetch and quantize the MTP head, and tape DeltaNet state for rollback
     (2 MB a layer × 30 layers a verify row, or recompute from saved inputs).

## Next: speed

1. **Pipelined decode.** Options: keep the n-gram table resident where memory allows (11.5 GB)
   and hash on the GPU, or prefetch the rows for the guessed tokens. Either lets the next step be
   queued before the current one finishes.
2. **Graph and kernels.** Profile (`INKSPEED_GPUTIME`), then fuse the per-layer glue: the
   hyper-connection mixers, router and norms. The DeltaNet step already uses mlx-lm's kernel.
3. **MTP speculation.** Fetch the MTP head (below) and tape the DeltaNet state for rollback.
4. **Long contexts.** Decode at 4K context runs at about 10–25 tok/s, because the attention mask
   is rebuilt as a dense array every step. Gather the selected keys instead, as mlx-lm does.

## Expectations

- **Memory.**
  - About 20 GB resident: experts 18.1 GB, the rest about 1.7 GB.
  - The n-gram table stays on disk.
  - The DeltaNet state is 60 MB.
  - The KV cache is small: 10 layers × 2 KV heads × 256 dims, plus the indexer's 128.
- **Bytes a decode token reads**, about 2 GB:
  - routed experts 570 MB;
  - DeltaNet projections 570 MB;
  - lm_head 290 MB;
  - hyper-connection projections 190 MB;
  - attention layers 160 MB;
  - the DeltaNet state read and written, 120 MB.

  The bandwidth ceiling is roughly 300+ tok/s on an M3 Ultra. A plain MLX-ops port will be
  launch-bound, far below that, as Inkling's reference path was (30 tok/s vs 86 fused).
- **Accuracy target.** The same greedy tokens as mlx-lm on the reference prompts, with small
  logit differences.

## Open items

- **The reference environment.** Running mlx-lm from PR #2140 needs installing that unmerged
  branch, with MLX 0.32.5, into a separate venv. That needs the owner's go-ahead.
- **MTP weights.** `Qwen/Qwen4-35B-A3B` keeps the MTP head in shards 31–33, as 31 `mtp.*`
  tensors.
  - It is one full layer: `fc_embedding` and `fc_hidden` input projections with their norms,
    QSA attention with an indexer, its own 256-expert MoE plus a shared expert, and
    hyper-connections. That is about 2B parameters: 4 GB in bf16, about 1.1 GB at 4 bits.
  - safetensors headers give byte offsets, so HTTP range requests can fetch just these tensors
    without the three 4 GB shards.
- **Router scoring** is resolved: softmax over the top-k logits, from mlx-lm.
