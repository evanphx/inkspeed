import sys, collections
MB = 4.48  # one expert: gate/up + down, NVFP4 with scales
def load(path):
    v = []
    for line in open(path):
        p = list(map(int, line.split()))
        v.append((p[0], set(p[2:])))
    return v

def stats(trace, name, tokens):
    layers = sorted({l for l, _ in trace})
    per_layer = collections.defaultdict(list)
    for l, e in trace: per_layer[l].append(e)
    visits = len(trace)
    print(f"\n== {name}: {visits} expert visits, {len(layers)} layers, {tokens} steps, "
          f"{visits/len(layers)/tokens:.1f} visits/layer/step")
    # overlap of a visit with the previous visit of the same layer
    ov = []; d_tok = []
    for l, seq in per_layer.items():
        for a, b in zip(seq, seq[1:]): ov.append(len(a & b) / len(b))
    print(f"  same layer, consecutive visits share {100*sum(ov)/len(ov):.0f}% of experts")
    def run(C, policy):
        acc = miss = 0
        for l, seq in per_layer.items():
            if policy == "static":
                half = len(seq) // 2
                freq = collections.Counter(x for s in seq[:half] for x in s)
                hot = {x for x, _ in freq.most_common(C)}
                for s in seq[half:]:
                    acc += len(s); miss += len(s - hot)
                continue
            if policy == "belady":
                cache = set(); nxt = collections.defaultdict(list)
                for i, s in enumerate(seq):
                    for x in s: nxt[x].append(i)
                ptr = collections.Counter()
                for i, s in enumerate(seq):
                    for x in s: ptr[x] += 1
                    for x in s:
                        acc += 1
                        if x in cache: continue
                        miss += 1
                        if len(cache) >= C:
                            def nu(y):
                                lst = nxt[y]; k = ptr[y]
                                return lst[k] if k < len(lst) else 10**9
                            cand = [y for y in cache if y not in s]
                            if not cand: continue
                            cache.remove(max(cand, key=nu))
                        cache.add(x)
                continue
            lru = collections.OrderedDict()
            for s in seq:
                for x in s:
                    acc += 1
                    if x in lru: lru.move_to_end(x)
                    else:
                        miss += 1
                        lru[x] = 1
                        if len(lru) > C:
                            for y in list(lru):
                                if y not in s: del lru[y]; break
                for x in s: lru.move_to_end(x)
        return miss / acc, miss
    print(f"  {'C':>4} {'mem GB':>7} | {'LRU hit':>8} {'MB/step':>8} | {'static hit':>10} | {'optimal hit':>11} {'MB/step':>8}")
    for C in (8, 16, 24, 32, 48, 64, 96):
        m_l, n_l = run(C, "lru"); m_s, _ = run(C, "static"); m_b, n_b = run(C, "belady")
        print(f"  {C:4d} {24*C*MB/1e3:7.1f} | {100*(1-m_l):7.1f}% {n_l*MB/tokens:8.0f} | {100*(1-m_s):9.1f}% | "
              f"{100*(1-m_b):10.1f}% {n_b*MB/tokens:8.0f}")

for path, name, tokens in [(a.split(':')[0], a.split(':')[1], int(a.split(':')[2])) for a in sys.argv[1:]]:
    stats(load(path), name, tokens)
