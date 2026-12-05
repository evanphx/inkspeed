#!/bin/sh
# Download model weights inkspeed runs from Hugging Face.
#
#   ./download_model.sh [inkling]   # Inkling 2 Mini (MTPLX Bare-Speed pack), 15.7 GB -> ./inkling2-mini
#   ./download_model.sh qwen4       # Qwen4-35B-A3B (mlx-community 4-bit, text), 31.3 GB, plus its
#                                   # MTP head from Qwen's repo, 1.7 GB, and RadixArk's DFlash 2
#                                   # draft, 0.8 GB -> ./qwen4-35b-a3b
#   INKSPEED_MODEL_DIR=/Volumes/ssd/models ./download_model.sh ...
#
# Run it again to resume an interrupted download. Every file is checked against the SHA-256 below,
# at a pinned revision.
#
# Inkling 2 Mini is Thinking Machines Lab's, Apache-2.0, quantized for Apple Silicon by the MTPLX
# project (huggingface.co/Youssofal). Qwen4-35B-A3B is Alibaba's Qwen team's, Apache-2.0, converted
# to MLX 4-bit by mlx-community; its DFlash 2 draft is RadixArk's (no license stated on its model
# card). Each model's README.md comes along.
set -eu

ROOT=$(cd "$(dirname "$0")" && pwd)
OUT_DIR=${INKSPEED_MODEL_DIR:-"$ROOT/models"}

case "${1:-inkling}" in
inkling)
REPO="Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed"
REV="388ab6d1b75ad2cecae0845a70a3e84227cf3d56"
NAME="Inkling-2-Mini-MTPLX-Bare-Speed"
LINK="inkling2-mini"
# sha256  file   (what inkspeed reads, plus the chat template)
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
;;
qwen4)
REPO="mlx-community/Qwen4-35B-A3B-4bit-text"
REV="a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
NAME="Qwen4-35B-A3B-4bit-text"
LINK="qwen4-35b-a3b"
FILES="
6c98d643d765f5629cde25220040d47a4deced089c567901e10e6a0b3f575f45 config.json
189aef351de2337359ca5f46db86de309162ced960caa1d306a557ce14d20ac2 model.safetensors.index.json
acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e tokenizer.json
316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9 tokenizer_config.json
33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0 chat_template.jinja
5e92b2bce2d6d16b1109e88368a5a9719742e28a30ff00ebe3d8fa8715ffaa46 model-00001-of-00007.safetensors
6394247eb54b945dd0d29cd29fc77a26573575d419c73c8b8075d63b89e89cbd model-00002-of-00007.safetensors
677267e5808516df50aacf7ea9b388156901aac6b70c77a781708c6fe4c421bd model-00003-of-00007.safetensors
cab1e494c925968c31be7502034576f4046c26e71fc23ee6f59a40063317c229 model-00004-of-00007.safetensors
cce33105d02b5ce64e8d4d45ddda0e90c760be25c1c683255510d903691ba8c2 model-00005-of-00007.safetensors
b5d7e2e6108abaa40c663dda2b61ea10a34e82e9e82387db1c611dddbe5213cd model-00006-of-00007.safetensors
e67148039afee90972be78f4b73f0adcdbfc5d78d30561e8c5d018380d0ce8f9 model-00007-of-00007.safetensors
"
;;
*)
echo "usage: $0 [inkling|qwen4]" >&2
exit 2
;;
esac
DEST="$OUT_DIR/$NAME"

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

get_files() {  # repo rev dest "sha256 file" lines: each file, checked
  mkdir -p "$3"
  echo "$4" | while read -r sum file; do
    [ -n "$file" ] || continue
    out="$3/$file"
    if [ -f "$out" ]; then
      echo "have $file"
      continue
    fi
    echo "downloading $file"
    fetch "https://huggingface.co/$1/resolve/$2/$file" "$out.part"
    got=$(shasum -a 256 "$out.part" | cut -d' ' -f1)
    if [ "$got" != "$sum" ]; then
      echo "Checksum mismatch for $file (got $got): removing it, run again to retry" >&2
      rm -f "$out.part"
      exit 1
    fi
    mv "$out.part" "$out"
  done
  # The model card (license and attribution); not checksummed, not needed to run.
  [ -f "$3/README.md" ] || fetch "https://huggingface.co/$1/resolve/$2/README.md" "$3/README.md" || true
}

mkdir -p "$DEST/tiktoken"  # (Inkling's tokenizer lives there)
get_files "$REPO" "$REV" "$DEST" "$FILES"
if [ "$LINK" = "qwen4-35b-a3b" ]; then
  # The MTP head (speculative decoding), which the 4-bit release leaves out.
  python3 -I "$ROOT/tools/fetch_qwen4_mtp.py" "$DEST"
  # The DFlash 2 draft model (block speculative decoding), 0.8 GB.
  get_files "RadixArk/Qwen4-35B-A3B-Dflash2" "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7" "$DEST/dflash2" "
62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f config.json
50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d model.safetensors
"
fi

ln -sfn "$DEST" "$ROOT/$LINK"
echo "ready: $ROOT/$LINK -> $DEST"
