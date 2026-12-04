"""Summarize a Metal System Trace export (metal-gpu-intervals): GPU busy vs idle, buffers."""
import sys, xml.etree.ElementTree as ET
from collections import defaultdict
root = ET.parse(sys.argv[1]).getroot()
ids = {}
def val(e):
    if e is None: return None
    if "ref" in e.attrib: return ids[e.attrib["ref"]]
    v = e.text
    if "id" in e.attrib: ids[e.attrib["id"]] = v
    for c in e: val(c)
    return v
rows = []
for row in root.iter("row"):
    cells = list(row)
    vals = [val(c) for c in cells]
    tags = [c.tag for c in cells]
    d = dict(zip(tags, vals))
    rows.append(d)
print("columns:", list(rows[0].keys()) if rows else None)
from collections import Counter
print("levels:", Counter((r.get("gpu-channel-name"), r.get("metal-nesting-level")) for r in rows).most_common(8))
level = sys.argv[2] if len(sys.argv) > 2 else "0"
comp = [r for r in rows if r.get("gpu-channel-name") == "Compute" and r.get("metal-nesting-level") == level]
print("compute intervals:", len(comp))
comp.sort(key=lambda r: int(r["start-time"]))
# take the last 60% of the run (steady decode), ignore load/prefill
t0 = int(comp[0]["start-time"]); t1 = int(comp[-1]["start-time"]) + int(comp[-1]["duration"])
cut = t0 + 0.55 * (t1 - t0)
win = [r for r in comp if int(r["start-time"]) >= cut]
busy = 0; last_end = None; gaps = []
for r in win:
    s, d = int(r["start-time"]), int(r["duration"])
    if last_end is not None:
        gaps.append(max(0, s - last_end))
    busy += d
    last_end = max(last_end or 0, s + d)
span = last_end - int(win[0]["start-time"])
cbs = len({r.get("metal-command-buffer-id") for r in win})
print(f"window {span/1e6:.1f} ms: GPU busy {busy/1e6:.1f} ms ({100*busy/span:.0f}%), intervals {len(win)}, command buffers {cbs}")
gaps.sort()
if gaps:
    print(f"gaps: median {gaps[len(gaps)//2]/1e3:.1f} us, p90 {gaps[int(len(gaps)*.9)]/1e3:.1f} us, total {sum(gaps)/1e6:.1f} ms")
durs = sorted(int(r["duration"]) for r in win)
print(f"interval durations: median {durs[len(durs)//2]/1e3:.1f} us, p90 {durs[int(len(durs)*.9)]/1e3:.1f} us")
