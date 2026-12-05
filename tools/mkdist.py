#!/usr/bin/env python3
"""Build a distributable inkspeed: one file that runs on an Apple Silicon Mac with nothing
installed: the launcher, inkspeed and MLX's Metal kernels (~200 MB). With the default vendored
build MLX is inside inkspeed; with -DINKSPEED_MLX=brew or venv its libraries are packed too.

    make dist                     # dist/inkspeed; weights come from ./download_model.sh
    make dist-full                # dist/inkspeed-inkling2-mini: the weights inside too (~15.6 GB)

    python3 -I tools/mkdist.py [-o OUT] [--weights [MODEL_DIR]]

Layout (see src/files.h): build/inkspeed-stub, then each file 16 KiB aligned, then the index JSON
and a 24-byte trailer. The runtime files (runtime/*) are unpacked on first run into
~/Library/Caches/inkspeed/<runtime_id>; packed model files are read in place. With --weights the
vision tower (0.64 GB) is left out: inkspeed is text only.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

ALIGN = 16384
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.expanduser("~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed")
MODEL_FILES = ["config.json", "hf_quant_config.json", "tokenizer.json", "tiktoken/tokenizer.model",
               "mtp.safetensors", "README.md"]
KEEP = "model.llm."


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def linked_libmlx(exe):
    """The libmlx.dylib the built inkspeed loads: (as named in the binary, resolved path), or
    None when MLX is linked statically (the vendored build)."""
    name = next((l.split()[0] for l in run("otool", "-L", exe).splitlines()[1:] if "libmlx" in l), None)
    if name is None:
        return None
    if not name.startswith("@rpath/"):
        return name, name  # Homebrew's: an absolute install name
    lines = run("otool", "-l", exe).splitlines()
    for i, l in enumerate(lines):
        if "cmd LC_RPATH" in l:
            p = os.path.join(lines[i + 2].split()[1], os.path.basename(name))
            if os.path.exists(p):
                return name, p
    sys.exit(f"cannot find {name} for {exe}")


def prepare_runtime(build, tmp):
    """The inkspeed binary and MLX's libraries and kernels, rewired to load each other from the
    directory they are unpacked into (@rpath = @executable_path), and re-signed."""
    exe = os.path.join(tmp, "inkspeed")
    shutil.copy2(os.path.join(build, "inkspeed"), exe)
    linked = linked_libmlx(exe)
    if linked is None:  # static MLX: the binary and MLX's Metal kernels, which it finds beside itself
        metallib = next((os.path.join(d, "mlx.metallib") for d, _, fs in os.walk(build)
                         if "mlx.metallib" in fs), None)
        if not metallib:
            sys.exit(f"no mlx.metallib under {build}")
        run("codesign", "-f", "-s", "-", exe)
        files = {"runtime/inkspeed": exe, "runtime/mlx.metallib": metallib}
        return files, runtime_hash(files)
    mlx_name, mlx_path = linked
    lib = os.path.dirname(mlx_path)
    rpaths, lines = [], run("otool", "-l", exe).splitlines()
    for i, l in enumerate(lines):
        if "cmd LC_RPATH" in l:
            rpaths.append(lines[i + 2].split()[1])
    for r in rpaths:
        run("install_name_tool", "-delete_rpath", r, exe)
    run("install_name_tool", "-add_rpath", "@executable_path", exe)
    if mlx_name != "@rpath/libmlx.dylib":
        run("install_name_tool", "-change", mlx_name, "@rpath/libmlx.dylib", exe)
    files = {"runtime/inkspeed": exe}
    for name in ("libmlx.dylib", "libjaccl.dylib"):
        dst = os.path.join(tmp, name)
        shutil.copyfile(os.path.join(lib, name), dst)
        os.chmod(dst, 0o755)
        run("install_name_tool", "-id", "@rpath/" + name, dst)
        for dep in run("otool", "-L", dst).splitlines()[1:]:
            dep = dep.split()[0]
            if dep.endswith("/libjaccl.dylib") and not dep.startswith("@rpath/"):
                run("install_name_tool", "-change", dep, "@rpath/libjaccl.dylib", dst)
        files["runtime/" + name] = dst
    files["runtime/mlx.metallib"] = os.path.join(lib, "mlx.metallib")
    for f in (exe, files["runtime/libmlx.dylib"], files["runtime/libjaccl.dylib"]):
        run("codesign", "-f", "-s", "-", f)
    return files, runtime_hash(files)


def runtime_hash(files):
    h = hashlib.sha256()
    for name in sorted(files):
        with open(files[name], "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
    return h.hexdigest()[:16]


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def text_shard(path):
    """A shard's text tensors: (header bytes, [(src offset, size)]); None if nothing to drop."""
    header, base = read_header(path)
    keys = [k for k in header if k != "__metadata__"]
    if all(k.startswith(KEEP) for k in keys):
        return None
    kept = sorted((k for k in keys if k.startswith(KEEP)), key=lambda k: header[k]["data_offsets"][0])
    out, ranges, pos = {}, [], 0
    if "__metadata__" in header:
        out["__metadata__"] = header["__metadata__"]
    for k in kept:
        b0, b1 = header[k]["data_offsets"]
        out[k] = dict(header[k], data_offsets=[pos, pos + b1 - b0])
        ranges.append((base + b0, b1 - b0))
        pos += b1 - b0
    hb = json.dumps(out, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    return struct.pack("<Q", len(hb)) + hb, ranges


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.entries = {}

    def pad(self):
        self.f.write(b"\0" * (-self.f.tell() % ALIGN))

    def copy(self, src, off, size):
        with open(src, "rb") as s:
            s.seek(off)
            while size:
                b = s.read(min(size, 64 << 20))
                if not b:
                    raise IOError("short read: " + src)
                self.f.write(b)
                size -= len(b)

    def add(self, name, parts):
        """parts: bytes, or (path, offset, size) ranges, concatenated."""
        self.pad()
        start = self.f.tell()
        for p in parts:
            if isinstance(p, bytes):
                self.f.write(p)
            else:
                self.copy(*p)
        self.entries[name] = {"offset": start, "size": self.f.tell() - start}
        print(f"  {name:<40} {self.entries[name]['size'] / 1e9:7.3f} GB", file=sys.stderr)


def add_model(w, model):
    with open(os.path.join(model, "model.safetensors.index.json")) as f:
        index = json.load(f)
    index["weight_map"] = {k: v for k, v in index["weight_map"].items() if k.startswith(KEEP)}
    w.add("model.safetensors.index.json", [json.dumps(index, indent=1).encode()])
    for shard in sorted(set(index["weight_map"].values())):
        path = os.path.join(model, shard)
        t = text_shard(path)
        if t is None:
            w.add(shard, [(path, 0, os.path.getsize(path))])
        else:
            hb, ranges = t
            w.add(shard, [hb] + [(path, o, n) for o, n in ranges])
    for name in MODEL_FILES:
        path = os.path.join(model, name)
        if os.path.exists(path):
            w.add(name, [(path, 0, os.path.getsize(path))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="?", const="", default=None, metavar="MODEL_DIR",
                    help="pack the weights too (default model: ./inkling2-mini, else MTPLX's copy)")
    ap.add_argument("--build", default=os.path.join(HERE, "build"), help="the cmake build directory")
    ap.add_argument("-o", "--output")
    a = ap.parse_args()
    if a.weights == "":
        linked = os.path.join(HERE, "inkling2-mini")
        a.weights = linked if os.path.exists(os.path.join(linked, "config.json")) else DEFAULT_MODEL
    if not a.output:
        a.output = os.path.join(HERE, "dist", "inkspeed-inkling2-mini" if a.weights else "inkspeed")

    stub = os.path.join(a.build, "inkspeed-stub")
    need = [stub, os.path.join(a.build, "inkspeed")]
    if a.weights:
        need.append(os.path.join(a.weights, "config.json"))
    for p in need:
        if not os.path.exists(p):
            sys.exit(f"missing {p} (build first: cmake --build build)")
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        runtime, runtime_id = prepare_runtime(a.build, tmp)
        tmp_out = a.output + ".partial"
        w = Writer(tmp_out)
        with open(stub, "rb") as s:
            w.f.write(s.read())
        print(f"runtime {runtime_id}", file=sys.stderr)
        for name, path in runtime.items():
            w.add(name, [(path, 0, os.path.getsize(path))])

        if a.weights:
            add_model(w, a.weights)
        idx = json.dumps({"version": 1, "runtime_id": runtime_id, "files": w.entries}).encode()
        off = w.f.tell()
        w.f.write(idx)
        w.f.write(struct.pack("<QQ", off, len(idx)) + b"INKPACK1")
        w.f.close()
        os.chmod(tmp_out, 0o755)
        os.replace(tmp_out, a.output)
    print(f"wrote {a.output} ({os.path.getsize(a.output) / 1e9:.2f} GB)", file=sys.stderr)


if __name__ == "__main__":
    main()
