"""Per-op cost at verify widths, with Inkling's shapes (same MLX as the C++ runner)."""
import time, mlx.core as mx
def bench(f, n=100, reps=5):
    """Queue n independent calls per eval so per-eval sync latency amortizes away."""
    mx.eval([f() for _ in range(n)])
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter(); mx.eval([f() for _ in range(n)]); best = min(best, time.perf_counter() - t)
    return best / n * 1e6
D, E, I = 2304, 128, 1152
w13 = mx.random.randint(0, 2**32-1, (E, 2*I, D//8), dtype=mx.uint32); s13 = mx.random.randint(100, 120, (E, 2*I, D//16), dtype=mx.uint8)
w2 = mx.random.randint(0, 2**32-1, (E, D, I//8), dtype=mx.uint32); s2 = mx.random.randint(100, 120, (E, D, I//16), dtype=mx.uint8)
wq = mx.random.normal((3072, D)).astype(mx.bfloat16); qw, qs, qb = mx.quantize(wq, 64, 4)
for M in (1, 2, 4, 8):
    x = mx.random.normal((M, 1, D)); ex = mx.random.randint(0, E, (M*8,)).astype(mx.uint32); rid = mx.repeat(mx.arange(M), 8).astype(mx.uint32)
    xm = mx.random.normal((M*8, 1, I))
    g1 = bench(lambda: mx.gather_qmm(x, w13, s13, None, lhs_indices=rid, rhs_indices=ex, transpose=True, group_size=16, bits=4, mode="nvfp4"))
    g2 = bench(lambda: mx.gather_qmm(xm, w2, s2, None, rhs_indices=ex, transpose=True, group_size=16, bits=4, mode="nvfp4"))
    xb = mx.random.normal((1, M, D)).astype(mx.bfloat16)
    qm = bench(lambda: mx.quantized_matmul(xb, qw, qs, qb, transpose=True, group_size=64, bits=4))
    q = mx.random.normal((1, 24, M, 128)).astype(mx.bfloat16); k = mx.random.normal((1, 8, 1025, 128)).astype(mx.bfloat16)
    mask = mx.zeros((1, 24, M, 1025), mx.bfloat16)
    at = bench(lambda: mx.fast.scaled_dot_product_attention(q, k, k, scale=128**-0.5, mask=mask))
    print(f"M={M}: gate_up gather_qmm {g1:6.0f}us | down gather_qmm {g2:6.0f}us | 4bit qmm 3072x2304 {qm:5.0f}us | sdpa+mask 1025 keys {at:5.0f}us")

print("-- short conv / depth read")
for T in (1, 2, 4, 8):
    out = []
    for C in (2304, 1024):
        h = mx.random.normal((1, 3 + T, C)); w = mx.random.normal((C, 4, 1))
        out.append(bench(lambda: mx.conv1d(h, w, groups=C)))
    vals = mx.random.normal((1, T, 4, D)); qq = mx.random.normal((3, D))
    rb = bench(lambda: mx.softmax(qq @ mx.fast.rms_norm(vals, None, 1e-6).swapaxes(-1, -2), axis=-1) @ vals)
    print(f"T={T}: depthwise conv1d C=2304 {out[0]:6.0f}us  C=1024 {out[1]:6.0f}us | depth read {rb:5.0f}us")

print("-- small dense matmuls / routing")
router = mx.random.normal((128, D)); sinkw = mx.random.normal((24, D)).astype(mx.bfloat16)
down = mx.random.normal((64, 2 * D)).astype(mx.bfloat16); fg = mx.random.normal((D, 64))
for M in (1, 2, 4, 8):
    xf = mx.random.normal((1, M, D)); xb = xf.astype(mx.bfloat16); x2 = mx.random.normal((1, M, 2 * D)).astype(mx.bfloat16)
    st = mx.random.normal((1, M, 64))
    r = bench(lambda: mx.sigmoid(xf.reshape(-1, D) @ router.T))
    a = bench(lambda: mx.argpartition(-mx.random.normal((M, 128)), kth=7, axis=-1)[:, :8])
    sk = bench(lambda: xb @ sinkw.T)
    cd = bench(lambda: x2 @ down.T)
    cf = bench(lambda: st @ fg.T)
    print(f"M={M}: router f32 {r:5.1f}us | argpartition {a:5.1f}us | sink bf16 {sk:5.1f}us | ctrl down {cd:5.1f}us | ctrl forget f32 {cf:5.1f}us")

print("-- vocabulary head (4-bit, 201024 x 2304)")
V = 201024; hw, hs, hb = mx.quantize(mx.random.normal((V, D)).astype(mx.bfloat16), 64, 4)
for M in (1, 2, 4, 8):
    xh = mx.random.normal((1, M, D))
    t = bench(lambda: mx.quantized_matmul(xh, hw, hs, hb, transpose=True, group_size=64, bits=4), n=20)
    tb = bench(lambda: mx.quantized_matmul(xh.astype(mx.bfloat16), hw, hs, hb, transpose=True, group_size=64, bits=4), n=20)
    print(f"M={M}: head f32 input {t:7.0f}us | bf16 input {tb:7.0f}us")
