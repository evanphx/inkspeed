# inkspeed

A fast local runner on Apple Silicon for two mixture-of-experts models, **Inkling 2 Mini** and
**Qwen4-35B-A3B**. It's built on MLX's C++ API, and both models decode with speculation.

- **Inkling 2 Mini** is a C++ port of [MTPLX](https://mtplx.com)'s model, with its own Metal
  kernels for decode and speculative decoding. On an M3 Ultra:

  | engine | code tok/s | prose tok/s |
  |---|---|---|
  | Ollama | 42 | 31 |
  | MTPLX (speculation depth 3) | 99–103 | 80–82 |
  | **inkspeed (speculation depth 3)** | **131** | **97** |

- **Qwen4-35B-A3B** is a port of mlx-lm's Qwen4 model (bit-exact with it when built against
  MLX 0.32.4). It speculates with the model's own MTP head and with RadixArk's DFlash 2 draft
  model, round by round, whichever is producing more. Greedy decode on an M3 Ultra:

  | engine | code tok/s | prose tok/s |
  |---|---|---|
  | mlx-lm (Qwen4 branch) | 62 | |
  | inkspeed, no speculation | 73–79 | 73 |
  | inkspeed, MTP speculation | 97–102 | 79–81 |
  | **inkspeed, MTP + DFlash 2** | **105–123** | **77** |

  See [docs/qwen4.md](docs/qwen4.md).

Like [ds4](https://github.com/antirez/ds4), inkspeed is one program for its models. It has an
interactive chat, a one-shot mode and an OpenAI-compatible server, and a script downloads the
weights separately. It also runs both models on Macs with less memory than the weights need,
by keeping only the experts in use in memory (see [Small machines](#small-machines)).

## Use it

You need an Apple Silicon Mac with macOS 14 or later, Xcode, and disk for the weights: about
16 GB for Inkling 2 Mini, 34 GB for Qwen4.

```sh
git clone --recursive https://github.com/evanphx/inkspeed.git && cd inkspeed
brew install cmake nlohmann-json
make                  # builds MLX (third_party/mlx, a few minutes the first time) and inkspeed
./download_model.sh   # 15.7 GB from Hugging Face (checksummed, resumable); links ./inkling2-mini
```

For Qwen4-35B-A3B, run `./download_model.sh qwen4` (31.3 GB, plus 1.7 GB for the MTP head and
0.8 GB for the DFlash 2 draft that speculation uses; linked as `./qwen4-35b-a3b`) and pass
`-m ./qwen4-35b-a3b`. Its thinking effort is `off`, `low`, `high` or `xhigh`.

MLX is built from source at the version MTPLX uses and linked into the binary. To use
Homebrew's MLX instead, run `brew install mlx` and then `make MLX=brew`. That route needs no
Metal compiler and builds in seconds, but Homebrew's newer MLX rounds a little differently (see
"Correctness" below).

| | |
|---|---|
| `./inkspeed` | Multi-turn chat. `/help` lists the commands (`/read FILE`, `/reset`, `/effort`, `/temp`, `/thinking`). Ctrl+C stops an answer. Each turn prefills only the text it adds. |
| `./inkspeed -p "prompt"` | Answers one prompt and exits. The answer goes to stdout and the thinking to stderr. |
| `./inkspeed server` | OpenAI-compatible API on `127.0.0.1:8000/v1`: chat completions with streaming and tool calls. Thinking comes back as `reasoning_content`. `./inkspeed-server` does the same. |

Options:
- `-m PATH`: the model, a directory or a pack file.
- `--temp T`: sampling temperature. The default is 1 (the model's); 0 is greedy and the fastest.
- `--effort E`: thinking effort. Inkling: `none` to `max` or 0–0.99 (default 0.9). Qwen4: `off`,
  `low`, `high` (default) or `xhigh`. `--nothink` turns thinking off for either.
- `--hide-thinking`: don't print the thinking.
- `-n N`: the most tokens an answer can have.
- `-d N`: Inkling's speculation depth (default 3). Qwen4 guesses one token a round.
- `--host`, `--port`: the server's address.

Without `-m`, inkspeed looks for the model in this order:
1. `$INKSPEED_MODEL`
2. inside the program
3. `./inkling2-mini`, then `./qwen4-35b-a3b`
4. the same next to the program
5. MTPLX's own copy in `~/.mtplx/models`

The server runs one request at a time and has no authentication. A follow-up request that
extends the previous conversation reuses its cache, provided the client sends `reasoning_content`
back. `stop` sequences and images aren't supported.

`make dist` builds a single 0.16 GB `inkspeed` that runs on other Macs with nothing installed;
see [docs/distributing.md](docs/distributing.md).

## Small machines

Both models are mixtures of experts: each token uses 8 of each layer's experts (128 for Inkling,
256 for Qwen4), and the experts are most of the weights. On a Mac without room for all of them,
inkspeed keeps the weights the same and does not leave paging to the OS. It holds a fixed
number of experts per layer in memory, reads the ones routing picks from the weight files on
disk as they're needed, and evicts the least recently used. The output is the same model's:
with every expert resident it matches normal mode exactly, and Qwen4 stays bit-exact with
mlx-lm on MLX 0.32.4.

It turns on by itself and sizes itself to half the machine:

| model | normal mode needs | 16 GB Mac | 24 GB Mac |
|---|---|---|---|
| Inkling 2 Mini | ~17 GB, 131 tok/s | 7.5–8.4 GB, ~41 tok/s | normal mode fits |
| Qwen4-35B-A3B | ~24 GB, 77–123 tok/s | 8.3–9.2 GB, 32 tok/s | 12.3 GB, 38 tok/s |

Speculative decoding keeps working, and long prompts run their experts in batches, so each
prompt piece reads a layer's experts about once (a 4K-token Qwen4 prompt in 7.4 s at 16 GB). The
numbers above were measured on an M3 Ultra told it had less memory
(`INKSPEED_ASSUME_MEM_GB=16`), with the expert files in the OS file cache. A real 16 GB Mac
reads them from its SSD, which costs more per token: expect something like 25 tok/s for Qwen4.
`INKSPEED_LOWMEM=0` or `1` forces the mode off or on; see
[docs/low-memory.md](docs/low-memory.md) for how it works and how it was sized.

## Evaluate it

**Speed.** `bench/speed.sh` runs `generate` and `speculate` on the two benchmark prompts (512
greedy tokens). `bench/servers.py` streams the same prompts from Ollama, MTPLX and
`inkspeed server --port 8001` and compares them. Speculation results move a little with exact
numerics, so compare runs of the same build. For a breakdown of where the time goes, see
[docs/performance.md](docs/performance.md).

**Correctness.** `make check` runs three checks:
- **`golden`** compares against MTPLX's own Python model on the same prompt.
  - With `INKSPEED_FAST=0` (the reference path), prefill logits, decode logits and the drafter's
    features match bit for bit (max |diff| 0).
  - The default fused path matches argmax 100% with a mean KL of 6.7e-3.
  - These hold for the default build, which uses MLX 0.32.2 as MTPLX does. Homebrew's MLX 0.32.4
    (`make MLX=brew`) rounds `quantized_matmul` differently by one bf16 step. Prompts then match
    argmax 82.6% (mean KL 0.16), the expected effect of a rounding change in this model (see
    [findings](docs/findings.md)).
  - The reference data is not in the repo. Make it once with
    `~/.local/share/uv/tools/mtplx/bin/python -I tools/golden.py`, which needs MTPLX installed.
- **`checkspec`** checks speculation's rollback: verify 4 rows, keep k, then continue. This must
  equal running only k rows, and its "rollback exactness" lines must read max |d| = 0. Its
  "kept 4/4 … argmax DIFFERENT" line is a known bf16 near-tie, not a failure.
- **`checkprefix`** checks multi-turn chat: a prompt prefilled in pieces on one cache must match
  the same prompt prefilled whole (KL about 1e-9).

For Qwen4, `inkspeed golden -m ./qwen4-35b-a3b` compares against mlx-lm. Make the reference
data with `tools/qwen4_golden.py`, which needs mlx-lm's Qwen4 branch. It is bit-exact on an
MLX 0.32.4 build (see [docs/qwen4.md](docs/qwen4.md)).

The tokenizer matches Hugging Face `tokenizers` on the chat prompt and on mixed Unicode, digit
and whitespace text (`inkspeed tokenize`).

## More

- [docs/architecture.md](docs/architecture.md): the source layout and how each part maps to
  MTPLX, the model in brief, and the fused decode/verify path.
- [docs/performance.md](docs/performance.md): measured speeds and where a step's GPU time goes.
- [docs/findings.md](docs/findings.md): what was tried along the way, what paid and what didn't,
  and what to try next. Long contexts are the open problem.
- [docs/low-memory.md](docs/low-memory.md): how low-memory mode works and what it costs.
- [docs/distributing.md](docs/distributing.md): `make dist` / `make dist-full` and their caveats.
- [docs/development.md](docs/development.md): the development commands, every environment knob,
  and how to add a kernel.

The weights are Thinking Machines Lab's Inkling 2 Mini (Apache-2.0), as quantized for Apple
Silicon by MTPLX (the Bare-Speed pack), and the Qwen team's Qwen4-35B-A3B (Apache-2.0), as
converted to MLX 4-bit by mlx-community, with the MTP head from Qwen's own checkpoint and
RadixArk's DFlash 2 draft (its model card states no license). The DFlash 2 draft code is ported
from [z-lab/dflash](https://github.com/z-lab/dflash) (MIT).
