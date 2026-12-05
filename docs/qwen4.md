# Qwen4-35B-A3B: port plan

Qwen4-35B-A3B (Apache-2.0, released 2026-12-04) runs in inkspeed next to Inkling 2 Mini. `-m`
picks the model from its `config.json`.

## Status

Phases 1–4 are done: the model interface, the tokenizer and chat encoding, the reference port,
and integration. Speed (phase 5) is in progress: decode is pipelined and fused, and speculates
with the model's own MTP head and RadixArk's DFlash 2 draft model, whichever is doing better.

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
  86.7%, mean KL 0.028; decode 93.8%, 0.024 on the unfused path (`INKSPEED_FAST=0`), 90.6%, 0.063
  on the fused one.
  - The cause is the `quantized_matmul` rounding change after 0.32.2 (see findings).
  - Inkling needs 0.32.2 to be exact with MTPLX, and Qwen4 needs 0.32.4 or later to be exact
    with mlx-lm.
- **Chat, `-p` and the server all work**, including streaming, tool calls and multi-turn cache
  reuse.

| decode (M3 Ultra) | inkspeed, MTP | inkspeed, no MTP | mlx-lm (PR #2140) |
|---|---|---|---|
| short context, greedy | 102 tok/s | 75 tok/s | 62 tok/s |
| short context, temp 1 | 84 tok/s | 67 tok/s | |
| 4.3K-token context, greedy | 75 tok/s | 61 tok/s | |
| peak memory | about 20.2 GB + KV (the n-gram table stays on disk) | 19.7 GB | 31.5 GB |

The MTP and no-MTP columns were measured side by side, alternating runs, on a machine that was
busy with other work. An idle machine ran the no-MTP path at 78–79 tok/s, so read the gain, not
the absolute numbers. A 4,075-token prompt read at 1,650 tok/s when idle.

### Low-memory mode

Under 32 GiB, or with too little memory free, the routed experts stay on disk and each layer
keeps 32-160 of its 256 in memory: 8.3 GB at 76 slots (a 16 GB machine), 32 tok/s with MTP. See
[low-memory mode](low-memory.md). The DFlash draft isn't used there: an 8-row verify routes to
about 4 times the experts of the MTP's 2 rows, each a disk read when it isn't resident.

### MTP speculation

The full checkpoint (`Qwen/Qwen4-35B-A3B`) has a one-layer MTP head that the 4-bit release
drops. `tools/fetch_qwen4_mtp.py` takes its 31 tensors (1.7 GB, bf16) out of three shards with
HTTP range requests, and `download_model.sh qwen4` runs it. inkspeed quantizes them at load as
mlx-lm prepares the main model: `1 + w` norms, the block inject merged into the mix's down
projection, the experts split into gate and up, and 4-bit, groups of 64, for every linear but
the router. `INKSPEED_MTP=0` turns it off.

- **The head, from vLLM's `qwen4_exp/nvidia/mtp.py`.** It reads the main model's four streams at
  position t, before the final mix, normed as one 8,192-wide row and each projected by
  `fc_hidden`. It also reads the embedding of the token at t+1, normed and projected by
  `fc_embedding`, which is added to every stream with weight 1. Then one QSA layer with its own
  indexer and MoE, and a final mixer into the shared `lm_head`. It keeps its own KV cache over
  every position, prompt included.
- **One guess a round.** Each round verifies [last token, guess]. Greedy guesses are right 91% of
  the time on short prompts (1.91 tokens a round), 88% at temp 1, and 76% at 4K context.
  - Sampled, a guess g is kept with probability p(g), and a rejected row resamples from p
    without g, so the output follows the model's distribution exactly.
- **Rollback.** A verify step records, for each DeltaNet layer, the state after every row: the
  gated-delta kernel's `Tape` mode, 2 MB a row a layer. It also records the conv inputs, and the
  PLE layer's conv rows and ids. A rejected guess then costs slices: `Model::commit` keeps the
  first row's state, and the attention caches and indexer block keys are cut back.
- **Pipelined.** The next guess is queued on the GPU before the CPU reads the verify. The MTP
  reads both verify rows, (streams at the last token, target token 0) and (streams at the guess,
  target token 1). The right row's prediction is picked on the GPU, and a wrong guess's MTP row
  is dropped afterwards.
- **Checked.** `INKSPEED_CHECK=1` reads the finished text again in one pass and counts the emitted
  tokens that weren't that pass's top choice. MTP and plain decoding come out alike: 9 of 312 vs
  5 of 311, and 8 of 700 vs 11 of 700 on short prompts; 12 of 300 each at 4K context. All are
  near-ties, with logit gaps of 1.5 or less.
  - The verify reads two rows through MLX's matrix kernels, which round differently from the
    one-row kernels. So greedy text with MTP can part from greedy text without it at a near-tie.
    `golden` and `INKSPEED_MTP=0` keep the bit-exact path.

### DFlash 2 speculation

[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is a
5-layer draft model (0.4B parameters, 0.8 GB bf16) that proposes 7 tokens in one forward pass.
`download_model.sh qwen4` puts it in `dflash2/` in the model directory, and inkspeed uses it
when it's there (`INKSPEED_DFLASH=0` turns it off; `INKSPEED_DRAFT=dir` points elsewhere). Its
model card states no license. The port (`src/qwen4/dflash.cpp`) follows z-lab's MLX
`DFlash2DraftModel` (MIT).

- **The draft.** It reads the target's hidden state after layers 19, 23, 27, 31 and 35: the 4
  streams as the next layer mixes them for its attention block (as nanoattention reads them; one
  layer earlier or later keeps fewer proposals). The five are concatenated, projected to 2,048
  and normed: that is the context its sliding-window attention (2,047 positions) reads. Its input
  is [last token, mask x 7]; each layer adds grouped dynamic causal convolutions around the
  attention and the MLP. The 7 mask positions go through the target's `lm_head`, and a selector
  walks each position's top 16 candidates, scoring each by its predecessor with two 256-rank
  codebooks.
- **Verify and rollback** are the MTP's, at up to 8 rows: `Model::commit` keeps any prefix.
  `inkspeed qcommit` checks it: keeping k of S rows gives the same next-token logits as keeping
  the same k rows with different rows after them (max |d| 0, every k).
- **Few ops.** The draft's context is a fixed-size ring (its keys carry their positions, so order
  doesn't matter), so a proposal is one compiled function: about 5 ms, mostly launch latency of
  ~300 small kernels. 8-bit or 4-bit weights made no difference.
- **How many proposals to verify.** A verify costs ~1.9 ms more per row (15 ms for 1 row,
  28.5 ms for 8, new text). The runner keeps a running average of how often each position is
  kept when the ones before were, and verifies the n that gives the most expected tokens per
  millisecond: all 7 on code, 1–2 on prose.
- **Draft or MTP, per round.** On prose the draft is right about as often as the MTP at the first
  position (55%) but costs 5 ms more a round, so it loses. The runner keeps both current every
  round (the draft's context, the MTP's reads, about 1 ms each) and proposes with whichever is
  making more tokens per millisecond, by measured round times. The MTP's guess comes out of
  every round, so its hit rate is always known; while it proposes, every 8th round is the
  draft's. MTP rounds are pipelined as in plain MTP speculation.
- **Checked.** `INKSPEED_CHECK=1` counts as many disagreements with a one-pass read as plain
  decoding does, on code and on prose (where plain decoding itself disagrees on ~10% of tokens:
  this model's bf16 rounding moves logits by ~2 on average between a one-pass read and any
  chunked read, so near-ties flip). `INKSPEED_CHECK=2` adds a token-at-a-time replay.
- **The n-gram reads**, which every new token needs (48 `pread`s of rows scattered over the 11.5
  GB table, mostly missing the page cache on new text), now run in parallel. They had made an
  8-row verify cost 66 ms instead of 31; plain decoding hid them by pipelining.

| decode, M3 Ultra, 600 tokens | draft + MTP | MTP only | plain |
|---|---|---|---|
| "Write an LRU cache in Python", thinking on | 119–123 tok/s | 96–102 | |
| same, thinking off | 105–119 | 97–100 | 73 |
| same, thinking off, temp 1 | 106–121 | 98 | 73 |
| a Rust question, thinking on | 85–95 | 90–97 | |
| a short story, thinking off | 77 | 79–81 | 73 |
| a short story, thinking off, temp 1 | 70–76 | 74–78 | 75 |
| 6K-token prompt, summarize | 76–78 | 80–85 | 63 |

On code the draft keeps 4.4 of 7 proposals a round. On prose and long contexts the hybrid
gives back 3–8% to MTP alone. The range is run-to-run noise on a machine doing other work.
nanoattention reports 287 tok/s on a coding turn with the same draft: its verify of 8 rows takes
about 14 ms against 30 here, and its draft much less. Getting there means custom kernels for the
target's per-layer glue (see "Where a step goes now" below) and for the draft.

Known issue: on a busy GPU, a 2,048-row prompt piece can outlast macOS's GPU watchdog ("GPU
Timeout Error"). This happens with or without MTP. `INKSPEED_PREFILL=512` avoids it, at about
12% slower prompt reading.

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

1. **Fewer ops per step:** custom kernels for the stream mixes, router, norms and attention
   glue, along the lines of Inkling's `src/fast.cpp`. A round is about 1.3 ms of graph building
   and 17–18 ms of waiting, much of it encoding about 9,000 ops for the verify and the MTP. The
   DFlash draft gains the most: an 8-row verify is 30 ms here and about 14 ms in nanoattention.
2. **A cheaper DFlash draft:** 5 ms a round, mostly kernel launches; a fused kernel per layer
   would let it win on prose too.
3. **Two guesses a round:** run the MTP head again on its own streams, as vLLM does. Worth it if
   the second guess is right often enough to pay for a third verify row and another MTP step.
4. **Smaller prompt pieces under load**, or a split per stage, for the watchdog issue above.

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
- **MTP weights** are resolved: `Qwen/Qwen4-35B-A3B` keeps the MTP head in shards 31–33, as 31
  `mtp.*` tensors. It is one layer with its own 256-expert MoE, about 0.85B parameters: 1.7 GB
  in bf16, about 0.5 GB at 4 bits. See "MTP speculation" above.
- **Router scoring** is resolved: softmax over the top-k logits, from mlx-lm.
