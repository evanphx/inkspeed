# Distributing inkspeed

`make dist` writes `dist/inkspeed`, a single 0.16 GB file that runs on any Apple Silicon Mac with
nothing installed. It holds:
- a small launcher (`src/stub.cpp`);
- inkspeed, with MLX linked in;
- MLX's Metal kernels (`mlx.metallib`).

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
