"""Reference data for `inkspeed golden` on Qwen4: mlx-lm's own run of the model.

Needs mlx-lm with Qwen4 (PR #2140) in its own venv:
    uv venv .venv-qwen4 && uv pip install --python .venv-qwen4/bin/python "mlx==0.32.5" \
        "git+https://github.com/ml-explore/mlx-lm.git@7b35ab57159442082a64f0a8282ea61b4940cd17"

    ./inkspeed render -m MODEL conversation.json > ids.txt     # the prompt, as token ids
    .venv-qwen4/bin/python -I tools/qwen4_golden.py MODEL ids.txt golden/qwen4.safetensors [steps] [--dense]

--dense makes mlx-lm compute QSA attention past the 2,048-token budget as masked dense
attention (its non-kernel path), as inkspeed does, for an exact comparison of long prompts.

Saves prompt_ids, prefill_logits_all (every prompt row), greedy_tokens and step_logits (the
logits after each greedy token), as tools/golden.py does for Inkling.
"""
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def main():
    model_dir, ids_file, out = sys.argv[1:4]
    rest = [a for a in sys.argv[4:] if not a.startswith("--")]
    steps = int(rest[0]) if rest else 32
    ids = [int(t) for t in open(ids_file).read().split()]
    model, _ = load(model_dir)
    if "--dense" in sys.argv:  # QSA as masked dense attention, as inkspeed computes it
        for layer in model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.sparse_attention = False
    cache = make_prompt_cache(model)
    logits = model(mx.array(ids)[None], cache=cache)[0]
    prefill = logits.astype(mx.float32)
    tok = mx.argmax(logits[-1])
    tokens, step_logits = [], []
    for _ in range(steps):
        tokens.append(tok)
        l = model(tok.reshape(1, 1), cache=cache)[0, -1]
        step_logits.append(l.astype(mx.float32))
        tok = mx.argmax(l)
        mx.eval(tok)
    mx.save_safetensors(out, {
        "prompt_ids": mx.array(ids, dtype=mx.int32),
        "prefill_logits_all": prefill,
        "greedy_tokens": mx.stack(tokens).astype(mx.int32),
        "step_logits": mx.stack(step_logits),
    })
    print(f"wrote {out}: {len(ids)} prompt tokens, {steps} steps (MLX {mx.__version__})")


if __name__ == "__main__":
    main()
