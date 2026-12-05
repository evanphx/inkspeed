#!/bin/sh
# Download the Inkling 2 Mini weights inkspeed runs (the MTPLX Bare-Speed pack) from Hugging Face.
#
#   ./download_model.sh             # into ./models, linked as ./inkling2-mini
#   INKSPEED_MODEL_DIR=/Volumes/ssd/models ./download_model.sh
#
# Run it again to resume an interrupted download. Every file is checked against the SHA-256 below
# (the pack's own SHA256SUMS at the pinned revision). About 15.7 GB.
#
# The model is Thinking Machines Lab's Inkling 2 Mini, Apache-2.0 (see the README.md it downloads),
# quantized for Apple Silicon by the MTPLX project (huggingface.co/Youssofal).
set -eu

REPO="Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed"
REV="388ab6d1b75ad2cecae0845a70a3e84227cf3d56"
NAME="Inkling-2-Mini-MTPLX-Bare-Speed"
LINK="inkling2-mini"

ROOT=$(cd "$(dirname "$0")" && pwd)
OUT_DIR=${INKSPEED_MODEL_DIR:-"$ROOT/models"}
DEST="$OUT_DIR/$NAME"

# sha256  file   (what inkspeed reads, plus the model card and chat template)
FILES="
4ac736392d8f7b06846d4aeebcc0ebefbe9e74f79910ef9ab44c78ef48be287e config.json
2a5a162df1cb36ce2f1a5ad1a05741a8583f4428622d9e9dc8e87f5a452cca3d hf_quant_config.json
27d0e199439d1e9453c6583c7b5fecd4ff364ac191a55f18f9290143f1ffc605 model.safetensors.index.json
7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6 tokenizer.json
f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8 tiktoken/tokenizer.model
53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc chat_template.jinja
7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2 mtp.safetensors
ee51184f5ee901a4c6dd68782e3d52d98fa4915697b94c12b323dd5b6179669e model-00001-of-00004.safetensors
d22972a3a5c0f3be790c7814e9443b3b6f656d1c1814b6baf6cb1ffc66c6ea83 model-00002-of-00004.safetensors
ec24ef0d5f4ae775bedea74c1a2038c873222e1b7c4b14c0c799cb1046d0a62c model-00003-of-00004.safetensors
84bf87245260f1dfed92c0aee8d33fbd573a64b60e9d86d0c112de17cb94448a model-00004-of-00004.safetensors
"

TOKEN=${HF_TOKEN:-}
if [ -z "$TOKEN" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
  TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi

fetch() {  # url dest
  if [ -n "$TOKEN" ]; then
    curl -fL --progress-meter -C - -H "Authorization: Bearer $TOKEN" -o "$2" "$1"
  else
    curl -fL --progress-meter -C - -o "$2" "$1"
  fi
}

mkdir -p "$DEST/tiktoken"
echo "$FILES" | while read -r sum file; do
  [ -n "$file" ] || continue
  out="$DEST/$file"
  if [ -f "$out" ]; then
    echo "have $file"
    continue
  fi
  echo "downloading $file"
  fetch "https://huggingface.co/$REPO/resolve/$REV/$file" "$out.part"
  got=$(shasum -a 256 "$out.part" | cut -d' ' -f1)
  if [ "$got" != "$sum" ]; then
    echo "Checksum mismatch for $file (got $got): removing it, run again to retry" >&2
    rm -f "$out.part"
    exit 1
  fi
  mv "$out.part" "$out"
done
# The model card (license and attribution); not checksummed, not needed to run.
[ -f "$DEST/README.md" ] || fetch "https://huggingface.co/$REPO/resolve/$REV/README.md" "$DEST/README.md" || true

ln -sfn "$DEST" "$ROOT/$LINK"
echo "ready: $ROOT/$LINK -> $DEST"
