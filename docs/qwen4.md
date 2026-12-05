# Qwen4-35B-A3B: port plan

Qwen4-35B-A3B (Apache-2.0, released 2026-12-04) runs in inkspeed next to Inkling 2 Mini. `-m`
picks the model from its `config.json`.

## Status

Phases 1–4 are done: the model interface, the tokenizer and chat encoding, the reference port,
and integration. Speed (phase 5) is in progress: decode is pipelined and fused, and MTP
speculation hasn't started.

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
- **The fused decode path is bit-exact as well** on MLX 0.32.4.
- **Default build (MLX 0.32.2):** close but not exact against the reference: prompt argmax
  86.7%, mean KL 0.028; decode 93.8%, 0.024.
  - The cause is the `quantized_matmul` rounding change after 0.32.2 (see findings).
  - Inkling needs 0.32.2 to be exact with MTPLX, and Qwen4 needs 0.32.4 or later to be exact
    with mlx-lm.
- **Chat, `-p` and the server all work**, including streaming, tool calls and multi-turn cache
  reuse.

| decode (M3 Ultra) | inkspeed | mlx-lm (PR #2140) |
|---|---|---|
| short context | 78–79 tok/s | 62 tok/s |
| 4.3K-token context | 63 tok/s (prompt read at 1,650 tok/s) | |
| peak memory | about 20 GB + KV (the n-gram table stays on disk) | 31.5 GB |

How decode got from 45–52 to 79 tok/s:
- **Fused decode functions.** `mx::compile` runs the stream mixes (fused with the add-back of
  the previous block's output), the DeltaNet and the MoE, each compiled once with the weights as
  inputs and reused by every layer. That took 57 → 65 tok/s.
  - Only decode-sized inputs (8 rows or fewer) are fused. Over thousands of rows, a fused
    function became slow enough to trip macOS's GPU watchdog.
  - On MLX 0.32.4 the fused path is still bit-exact with mlx-lm.
- **Pipelined decode.** The n-gram lookup became an MLX op on the CPU stream (`NGramLookup`). The
  next step is queued with the token still on the GPU; MLX runs the lookup (hash plus `pread` of
  16 rows) once the token exists, while the GPU starts on layer 0. That took 65 → 73 tok/s, and
  the GPU no longer waits for the CPU.
- **Warm-up at load.** One decode step on a throwaway context, so the first answer doesn't pay
  for compilation. Steady state is 78–79 tok/s.
- **Prompts get one command buffer per layer**, for the same watchdog reason.

Tried and dropped:
- **Merging projections that share an input** (DeltaNet's four, attention's q/k/v/indexer, the
  shared expert's three) into one quantized matrix. Slower (69 vs 73 tok/s), and not
  bit-exact: MLX picks a different kernel at the merged widths, and the slices of the merged
  output become copies.

Where a step goes now (`INKSPEED_TIMING`, `INKSPEED_GPUTIME=peek`, `INKSPEED_NODES`):
- A decode step is about 4,350 MLX ops, of which 515 are quantized products.
- Encoding them costs the CPU about 12 ms, and the GPU is busy about 12 ms. Both are per-op
  overhead: reading the weights takes about 3 ms.
- Fewer ops is the lever: custom kernels for the per-layer glue, as Inkling's fused path has.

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

1. **MTP speculation.** Fetch the MTP head (below), and tape the DeltaNet state for rollback.
2. **Fewer ops per step:** custom kernels for the stream mixes, router, norms and attention
   glue, along the lines of Inkling's `src/fast.cpp`.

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
