"""Fetch Qwen4-35B-A3B's MTP head (the draft layer for speculative decoding) into a model dir.

The 4-bit mlx-community release drops the MTP head, so this takes just its 31 `mtp.*` tensors
(1.7 GB, bf16) out of Qwen's own checkpoint with HTTP range requests, instead of the three
~4 GB shards that hold them, and writes them as `mtp.safetensors`. inkspeed quantizes them to
4 bits when it loads them.

    python3 -I tools/fetch_qwen4_mtp.py MODEL_DIR

Standard library only. Run it again to resume. The result is checked against a SHA-256, at a
pinned revision. Uses $HF_TOKEN or ~/.cache/huggingface/token when present.
"""
import hashlib
import json
import os
import struct
import sys
import urllib.request

REPO = "Qwen/Qwen4-35B-A3B"
REV = "849378c8db0d4537b7c6731738147378729d8920"
SHARDS = [f"model-000{i}-of-00033.safetensors" for i in (31, 32, 33)]
SHA256 = "3e10ad132bd0d9eca2e3b319cb683f42c0ed684f84f6fe483f974df2d882ce02"


def token():
    t = os.environ.get("HF_TOKEN")
    path = os.path.expanduser("~/.cache/huggingface/token")
    if not t and os.path.exists(path):
        t = open(path).read().strip()
    return t


def get(url, start, end):  # bytes [start, end)
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    if token():
        req.add_header("Authorization", f"Bearer {token()}")
    with urllib.request.urlopen(req) as r:
        data = r.read()
    if len(data) != end - start:
        raise RuntimeError(f"short read from {url}: {len(data)} of {end - start} bytes")
    return data


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = os.path.join(sys.argv[1], "mtp.safetensors")
    if os.path.exists(out):
        print("have mtp.safetensors")
        return
    # Where each tensor lives: its shard, dtype, shape and byte range.
    tensors = {}
    for shard in SHARDS:
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{shard}"
        n = struct.unpack("<Q", get(url, 0, 8))[0]
        header = json.loads(get(url, 8, 8 + n))
        for name, t in header.items():
            if name.startswith("mtp."):
                a, b = t["data_offsets"]
                tensors[name] = (url, t["dtype"], t["shape"], 8 + n + a, 8 + n + b)
    names = sorted(tensors)
    meta, at = {}, 0
    for name in names:
        _, dtype, shape, a, b = tensors[name]
        meta[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + b - a]}
        at += b - a
    head = json.dumps(meta, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    part = out + ".part"
    # Resume: the header and every whole tensor already written are kept.
    first = struct.pack("<Q", len(head)) + head
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have < len(first):
        have = 0
    sha = hashlib.sha256()
    with open(part, "r+b" if have else "wb") as f:
        if not have:
            f.write(first)
            have = len(first)
        pos = len(first)
        for i, name in enumerate(names):
            url, _, _, a, b = tensors[name]
            if pos + (b - a) <= have:
                pos += b - a
                continue
            f.truncate(pos)
            f.seek(pos)
            print(f"[{i + 1}/{len(names)}] {name} ({(b - a) / 2**20:.0f} MiB)", flush=True)
            step = 64 << 20
            for s in range(a, b, step):
                f.write(get(url, s, min(b, s + step)))
            pos += b - a
            have = pos
    with open(part, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            sha.update(block)
    got = sha.hexdigest()
    if got != SHA256:
        os.remove(part)
        sys.exit(f"Checksum mismatch for mtp.safetensors (got {got}): removed it, run again to retry")
    os.rename(part, out)
    print(f"ready: {out} (sha256 {got})")


if __name__ == "__main__":
    main()
