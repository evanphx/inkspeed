#!/usr/bin/env python3
"""Compare Inkling 2 Mini decode speed across OpenAI-compatible servers (streaming): Ollama,
MTPLX, and inkspeed server (run it with --port 8001).

    python3 bench/servers.py [target ...]
"""
import json, sys, time, urllib.request, statistics

TARGETS = {
    "ollama": ("http://127.0.0.1:11434/v1/chat/completions", "inkling-2-mini:latest"),
    "mtplx": ("http://127.0.0.1:8000/v1/chat/completions", "mtplx-inkling-2-mini-bare-speed"),
    "inkspeed": ("http://127.0.0.1:8001/v1/chat/completions", "inkling-2-mini"),
}

PROMPTS = {
    "code": "Write a Python implementation of an LRU cache class with get/put in O(1), "
            "using a dict and a doubly linked list. Include docstrings and a short usage example.",
    "prose": "Explain how TCP congestion control works (slow start, congestion avoidance, "
             "fast retransmit, fast recovery) in about 400 words.",
}

def run(name, prompt, max_tokens=512):
    url, model = TARGETS[name]
    body = {
        "model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
        "stream_options": {"include_usage": True},
    }
    # Thinking left at model default on both engines: MTPLX's enable_thinking=false still
    # generates a hidden <think> block, so we time every generated token (reasoning + content).
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); t_first = None; chunks = 0; usage = None; text = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            ev = json.loads(data)
            if ev.get("usage"): usage = ev["usage"]
            for c in ev.get("choices", []):
                d = c.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    if t_first is None: t_first = time.perf_counter()
                    chunks += 1; text.append(piece)
    t1 = time.perf_counter()
    ntok = (usage or {}).get("completion_tokens") or chunks
    decode = (ntok - 1) / (t1 - t_first) if t_first and t1 > t_first else 0
    return {"ttft": t_first - t0 if t_first else None, "tokens": ntok, "decode_tps": decode,
            "total_s": t1 - t0, "cps": len("".join(text)) / (t1 - t_first) if t_first else 0, "text": "".join(text)}

if __name__ == "__main__":
    names = sys.argv[1:] or list(TARGETS)
    reps = 3
    for name in names:
        run(name, "Say hi.", 16)  # warm-up / model load
        for pname, prompt in PROMPTS.items():
            res = [run(name, prompt) for _ in range(reps)]
            tps = [r["decode_tps"] for r in res]
            print(f"{name:7s} {pname:6s} tokens={res[-1]['tokens']:4d} "
                  f"ttft={statistics.median(r['ttft'] for r in res):.3f}s "
                  f"decode median={statistics.median(tps):6.1f} tok/s  runs={[round(t,1) for t in tps]} "
                  f"chars/s={statistics.median(r['cps'] for r in res):.0f}",
                  flush=True)
            with open(f"out-{name}-{pname}.txt", "w") as f: f.write(res[-1]["text"])
