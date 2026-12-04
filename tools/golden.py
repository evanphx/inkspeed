"""Golden reference from MTPLX's own Inkling model: prefill logits + greedy decode trajectory.

Run with the MTPLX venv python:  ~/.local/share/uv/tools/mtplx/bin/python -I tools/golden.py
"""
import os, sys, json, time
os.environ.setdefault("MTPLX_INKLING_PROJECTION", "stock")
import mlx.core as mx
from mtplx.models.inkling.model import load_target

PACK = os.path.expanduser("~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed")
OUT = sys.argv[1] if len(sys.argv) > 1 else "golden"
STEPS = int(os.environ.get("STEPS", "32"))

# "Thinking effort level: 0.9" system + user "Write a haiku about the sea."
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(PACK)
prompt = tok.apply_chat_template([{"role": "user", "content": "Write a haiku about the sea."}], tokenize=False)
ids = tok(prompt, add_special_tokens=False).input_ids

model, _, cfg = load_target(PACK)
cache = model.make_cache()
x = mx.array([ids])
t = time.perf_counter()
logits, hidden = model(x, cache, return_hidden=True)
mx.eval(logits, hidden)
print(f"prefill {len(ids)} tok in {time.perf_counter()-t:.2f}s")
prefill_last = logits[0, -1].astype(mx.float32)
tokens, step_logits = [], []
nxt = int(mx.argmax(prefill_last).item())
t = time.perf_counter()
for _ in range(STEPS):
    tokens.append(nxt)
    lg = model(mx.array([[nxt]]), cache)[0, -1].astype(mx.float32)
    mx.eval(lg)
    step_logits.append(lg)
    nxt = int(mx.argmax(lg).item())
dt = time.perf_counter() - t
print(f"decode {STEPS} tok in {dt:.2f}s = {STEPS/dt:.1f} tok/s (python stock path)")
os.makedirs(OUT, exist_ok=True)
mx.save_safetensors(f"{OUT}/golden.safetensors", {
    "prompt_ids": mx.array(ids, mx.int32),
    "prefill_logits_all": logits[0].astype(mx.float32),
    "prefill_hidden_capture": hidden[0].astype(mx.float32),
    "greedy_tokens": mx.array(tokens, mx.int32),
    "step_logits": mx.stack(step_logits),
})
json.dump({"prompt": prompt, "ids": ids, "greedy_tokens": tokens, "text": tok.decode(tokens)},
          open(f"{OUT}/golden.json", "w"), indent=1)
print(repr(tok.decode(tokens)))
