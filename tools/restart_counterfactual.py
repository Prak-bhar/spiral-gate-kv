"""Session 30 (2026-11-29), offline, no GPU. Restart idea (paper, Future Work) and the equal-memory V2 base budget:
 (1) restart counterfactual: when V2's gate fires, throw the problem's K samples away and rerun from scratch.
     V2 is byte-identical to R-KV b512 up to gate_first, and every problem is seeded from its unique_id with the
     counter reset, so a from-scratch rerun at budget B equals the existing R-KV bB (or FullKV) run of that problem.
 (2) V2 base budget B0 that matches R-KV b512's memory-time, replaying V2's own traces with a lower base.
     python3 -I tools/restart_counterfactual.py <score-dir with scored/ + raw arms>
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1]); CAP = 16384; STEP = 128; K = 4


def replay(prefill, T, base, gated_from=None, gated=1024):
    """slot-steps of one sample (same block arithmetic as tools/slot_steps.py)."""
    c, ss, t = prefill, 0, 0
    while t < T:
        n = min(STEP - t % STEP, T - t)
        ss += n * c + n * (n + 1) // 2
        b = None if base is None else (gated if gated_from is not None and t + n >= gated_from else base)
        c += n; t += n
        if b is not None and t % STEP == 0 and c >= b:
            c = b
    return ss


def load(tag):
    sc = defaultdict(list)
    for d in map(json.loads, open(D / "scored" / tag / "evaluation/math/default-math_math_eval.jsonl")):
        sc[d["question"]].append(bool(d["score"][0]))
    out, seen = defaultdict(list), defaultdict(int)
    for r in map(json.loads, open(D / f"{tag}.jsonl")):
        q = r["question"]; i = seen[q]; seen[q] += 1
        out[r["unique_id"]].append(dict(ok=sc[q][i], T=r["output_tokens"], P=r["prefill_tokens"],
                                        g=r.get("gate_first"), cap=r["output_tokens"] + r["prefill_tokens"] >= CAP - 2))
    return out


A = {a: load(f"math_{a}_8b") for a in ("rkv_b512", "rkv_b1024", "rkv_b2048", "fullkv", "gate_b512")}
probs = sorted(A["rkv_b512"]); assert all(sorted(v) == probs for v in A.values())
fired = {u for u in probs if A["gate_b512"][u][0]["g"] is not None}
BUD = {"rkv_b512": 512, "rkv_b1024": 1024, "rkv_b2048": 2048, "fullkv": None}


def acc(rows): return 100 * sum(s["ok"] for s in rows) / len(rows)
def cost(arm, u): return sum(replay(s["P"], s["T"], BUD[arm]) for s in A[arm][u]) / K


def v2_cost(u, base=512, gated=1024):
    return sum(replay(s["P"], s["T"], base, s["g"], gated) for s in A["gate_b512"][u]) / K


def policy(ps, target):
    """per-problem (correct-share, slot-steps/sample, generated tokens/sample) for each policy."""
    out = {}
    for u in ps:
        g = A["gate_b512"][u][0]["g"]
        if target == "rkv_b512": rows, ss, tok = A["rkv_b512"][u], cost("rkv_b512", u), sum(s["T"] for s in A["rkv_b512"][u]) / K
        elif target == "v2": rows, ss, tok = A["gate_b512"][u], v2_cost(u), sum(s["T"] for s in A["gate_b512"][u]) / K
        elif u not in fired: rows, ss, tok = A["rkv_b512"][u], cost("rkv_b512", u), sum(s["T"] for s in A["rkv_b512"][u]) / K
        else:  # restart: the b512 prefix up to g is spent (memory-time and tokens), then a fresh run on `target`
            pre = sum(replay(s["P"], min(g, s["T"]), 512) for s in A["rkv_b512"][u]) / K
            rows = A[target][u]
            ss = pre + cost(target, u)
            tok = sum(min(g, s["T"]) for s in A["rkv_b512"][u]) / K + sum(s["T"] for s in rows) / K
        out[u] = (sum(s["ok"] for s in rows) / K, ss, tok)
    return out


def summ(p, ps):
    return (100 * sum(p[u][0] for u in ps) / len(ps), sum(p[u][1] for u in ps) / len(ps), sum(p[u][2] for u in ps) / len(ps))


def boot_diff(pa, pb, reps=10000, seed=0):
    rng = random.Random(seed); n = len(probs)
    d = sorted(sum(pa[u][0] - pb[u][0] for u in (rng.choice(probs) for _ in range(n))) * 100 / n for _ in range(reps))
    return d[249], d[9749]


print(f"n = {len(probs)} problems x K = {K}; V2's gate fired on {len(fired)}\n")
P = {name: policy(probs, t) for name, t in
     (("R-KV b512", "rkv_b512"), ("V2 (512 -> 1024 in place)", "v2"), ("restart -> R-KV b1024", "rkv_b1024"),
      ("restart -> R-KV b2048", "rkv_b2048"), ("restart -> FullKV", "fullkv"))}
base_tok = summ(P["R-KV b512"], probs)[2]
print(f"{'policy':28} {'acc':>6} {'vs V2 [95% CI]':>22} {'slot-steps/sample':>18} {'tokens/sample':>14} {'extra tokens':>13}")
for name, p in P.items():
    a, ss, tok = summ(p, probs)
    lo, hi = boot_diff(p, P["V2 (512 -> 1024 in place)"])
    print(f"{name:28} {a:6.1f} {a - summ(P['V2 (512 -> 1024 in place)'], probs)[0]:+7.1f} [{lo:+.1f}, {hi:+.1f}] {ss/1e6:16.2f} M {tok:14.0f} {100*(tok/base_tok-1):+12.0f}%")
F = sorted(fired)
print(f"\non the {len(F)} fired problems only:")
for name, p in P.items():
    a, ss, tok = summ(p, F)
    print(f"  {name:28} acc {a:5.1f}   slot-steps {ss/1e6:5.2f} M   tokens {tok:6.0f}")
gf = sorted(A["gate_b512"][u][0]["g"] for u in F)
print(f"  gate_first: median {gf[len(gf)//2]}, quartiles {gf[len(gf)//4]} / {gf[3*len(gf)//4]}")

# equal memory-time for R-KV: interpolate R-KV's accuracy between b512, b1024, b2048 at a policy's slot-steps
pts = sorted((summ(P[n], probs)[1], summ(P[n], probs)[0]) for n in ("R-KV b512",))
curve = [(sum(cost(a, u) for u in probs) / len(probs), 100 * sum(acc(A[a][u]) for u in probs) / 100 / len(probs)) for a in ("rkv_b512", "rkv_b1024", "rkv_b2048")]
print("\nR-KV curve (slot-steps/sample, acc):", [(round(c / 1e6, 2), round(x, 1)) for c, x in curve])
def on_curve(c):
    for (c0, a0), (c1, a1) in zip(curve, curve[1:]):
        if c <= c1: return a0 + (c - c0) / (c1 - c0) * (a1 - a0)
    return float("nan")
for name in ("V2 (512 -> 1024 in place)", "restart -> R-KV b1024", "restart -> R-KV b2048"):
    a, ss, _ = summ(P[name], probs)
    print(f"  {name:28} acc {a:5.1f} vs R-KV at equal memory-time {on_curve(ss):5.1f}  -> {a - on_curve(ss):+.1f}")

# (2) base budget for an equal-memory V2, replaying V2's traces (lower base -> longer traces/more fires in reality,
#     so these costs are LOWER bounds)
target = sum(cost("rkv_b512", u) for u in probs) / len(probs)
print(f"\nR-KV b512 slot-steps/sample = {target/1e6:.3f} M; V2 at 512->1024 = {sum(v2_cost(u) for u in probs)/len(probs)/1e6:.3f} M")
for gated in (768, 1024):
    for b0 in (256, 320, 384, 448, 512):
        c = sum(v2_cost(u, b0, gated) for u in probs) / len(probs)
        print(f"  V2 base {b0:4} -> {gated:4}: {c/1e6:.3f} M  ({100*(c/target-1):+.0f}% vs R-KV b512)")

# (3) restart only the sample that runs to the cap, same budget (512), fresh seed. Not replayable: estimated from the
#     problem's other three samples (a fresh draw is another draw from the same per-problem distribution). Uses the cap
#     as the detector, where the real gate counts "Wait" (it caught 20 of 22 capped pilot traces).
R5 = A["rkv_b512"]
def reroll(u, tries):
    s, res = R5[u], []
    for i, x in enumerate(s):
        if not x["cap"]: res.append(x["ok"]); continue
        oth = [y for j, y in enumerate(s) if j != i]
        p_ok, p_cap = sum(y["ok"] for y in oth) / 3, sum(y["cap"] for y in oth) / 3
        e, carry = 0.0, 1.0
        for _ in range(tries): e += carry * p_ok; carry *= p_cap
        res.append(e)
    return sum(res) / K
print("\nper-sample re-roll at b512 (estimate from sibling samples):")
for t in (1, 2):
    d = [reroll(u, t) - acc(R5[u]) / 100 for u in probs]
    rng = random.Random(0); n = len(d)
    bs = sorted(100 * sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    print(f"  up to {t} retr{'y' if t == 1 else 'ies'}: {100 * sum(reroll(u, t) for u in probs) / n:.1f}"
          f"  (+{100 * sum(d) / n:.1f} [{bs[249]:+.1f}, {bs[9749]:+.1f}] over R-KV b512)")
