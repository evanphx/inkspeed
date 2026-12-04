import json, struct, sys, glob, os, re
d = os.path.expanduser(sys.argv[1]); pat = re.compile(sys.argv[2] if len(sys.argv) > 2 else ".")
for f in sorted(glob.glob(d + "/*.safetensors")):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
    for k, v in sorted(h.items()):
        if k != "__metadata__" and pat.search(k): print(os.path.basename(f)[:14], k, v["dtype"], v["shape"])
