# Performance

M3 Ultra, 96 GB, measured with MLX 0.32.2. Homebrew's 0.32.4 gives the same per-token speed.
Speculation can still move a few percent, because different rounding produces different text.
How these numbers were reached is in [findings](findings.md).

## Speed (512 new tokens, greedy)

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
