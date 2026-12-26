"""What the gate targets, how it compares with a length trigger, and why it ties at equal memory-time. ALL POST HOC.

    <python with numpy> tools/gate_targeting.py > our_results/adaptive_scorecard/targeting.txt      (from optionA_rkv/)

Written 2026-12-23 after an internal review. Uses only logged fields (gate_first, token counts) and the official scores.
The gated run is identical to its base run until it fires, so "problems the gate fired on" is also what the gate would
flag on the base run. Intervals: 10,000 paired resamples over problems, seed 0, drawn jointly for the two models.
"""
import json, numpy as np
from collections import defaultdict
from pathlib import Path
CAP, STEP = 16384, 128
SETS = {"Llama": ("our_results/grid_k4_score_s31", "8b"), "Qwen": ("our_results/qwen7b_score_s34", "q7b")}
ARMS = {"rkv_b320": (320, None), "rkv_b512": (512, None), "rkv_b1024": (1024, None), "v2eq_b320": (320, 768),
        "gate_b512": (512, 1024), "rand_b512": (512, None)}


def replay(p, T, base, gf, g, end=None):
    """slot-steps; with end, a finished row keeps its cache until the longest sample of the batch ends (as our code ran)."""
    end = end or T; c = p; ss = t = 0
    while t < end:
        n = min(STEP - t % STEP, end - t); ss += n * c + n * (n + 1) // 2
        c += n; t += n; b = g if gf and t >= gf else base
        if t % STEP == 0 and c >= b: c = b
    return ss


def load(D, suf, arm):
    b, g = ARMS[arm]; tag = f"math_{arm}_{suf}"; sc, seen, out = defaultdict(list), defaultdict(int), defaultdict(list)
    for d in map(json.loads, open(Path(D) / "scored" / tag / "evaluation/math/default-math_math_eval.jsonl")): sc[d["question"]].append(bool(d["score"][0]))
    for r in map(json.loads, open(Path(D) / f"{tag}.jsonl")):
        q = r["question"]; i = seen[q]; seen[q] += 1; out[r["unique_id"]].append((sc[q][i], r, r["level"]))
    U = sorted(out); assert len(U) == 250 and all(len(out[u]) == 4 for u in U)
    A = lambda f: np.array([[f(*s) for s in out[u]] for u in U], float)
    T = A(lambda s, r, l: r["output_tokens"]); gf = lambda r: r.get("gate_first") if g else None
    return dict(U=U, acc=100 * A(lambda s, r, l: s), T=T, cap=A(lambda s, r, l: r["output_tokens"] + r["prefill_tokens"] >= CAP - 2),
                ss=A(lambda s, r, l: replay(r["prefill_tokens"], r["output_tokens"], b, gf(r), g)) / 1e6,
                run=np.array([[replay(r["prefill_tokens"], r["output_tokens"], b, gf(r), g, max(x[1]["output_tokens"] for x in out[u])) for _, r, _ in out[u]] for u in U]) / 1e6,
                first=np.array([gf(out[u][0][1]) or 0 for u in U]), level=np.array([out[u][0][2] for u in U]))


D = {(m, a): load(d, s, a) for m, (d, s) in SETS.items() for a in ARMS}
assert all(D[k]["U"] == D["Llama", "rkv_b512"]["U"] for k in D)
IDX = np.random.default_rng(0).integers(0, 250, (10000, 250)); ALL = np.arange(250)[None]
def P(m, a, k="acc"): return D[m, a][k].mean(1)
def show(lbl, f): b = f(IDX); lo, hi = np.nanpercentile(b, [2.5, 97.5]); print(f"  {lbl:66} {f(ALL)[0]:+8.2f}  [{lo:+.2f}, {hi:+.2f}]")
def avg(fs): return lambda I: sum(f(I) for f in fs) / len(fs)
def diff(m, a, b, k="acc"): d = P(m, a, k) - P(m, b, k); return lambda I: d[I].mean(1)
def on(m, a, b, s): d = P(m, a) - P(m, b); return lambda I: (d * s)[I].sum(1) / s[I].sum(1)
def pct(m, a, b, k): return lambda I: 100 * (P(m, a, k)[I].mean(1) / P(m, b, k)[I].mean(1) - 1)
FIRED = {(m, g): D[m, g]["first"] > 0 for m in SETS for g in ("gate_b512", "v2eq_b320")}

print("1. Does the gate flag the failing traces? (base run, problem level; threshold frozen on the pilot)")
for (m, g), f in FIRED.items():
    base = "rkv_b512" if g == "gate_b512" else "rkv_b320"; cap = D[m, base]["cap"]; pc = cap.any(1); pos = D[m, g]["first"][f]
    print(f"  {m:6} {g:10} flagged {f.sum():3} of 250 | capped samples on flagged problems {int(cap[f].sum())}/{int(cap.sum())}"
          f" | flagged with a capped sample {(f & pc).sum()}/{f.sum()} | flagged and already 4/4 right {(f & (P(m, base) == 100)).sum()}"
          f" | median firing step {np.median(pos):.0f} (quartiles {np.percentile(pos, 25):.0f}-{np.percentile(pos, 75):.0f})")
print("\n2. Where does a larger budget pay? R-KV 1024 minus R-KV 512, on problems the 512-base gate flags / does not flag")
for m in SETS:
    f = FIRED[m, "gate_b512"]; d = P(m, "rkv_b1024") - P(m, "rkv_b512")
    show(f"{m} flagged ({f.sum()})", on(m, "rkv_b1024", "rkv_b512", f)); show(f"{m} not flagged ({(~f).sum()})", on(m, "rkv_b1024", "rkv_b512", ~f))
    print(f"  {m}: share of the whole 512->1024 gain on flagged problems {(d * f).sum() / d.sum():.2f}; V2 recovers {(P(m, 'gate_b512') - P(m, 'rkv_b512')).sum() / d.sum():.2f} of that gain")
print("\n3. V2 against raising the budget on equally many RANDOM problems from token 0 (that control uses less memory-time)")
def rg(m):
    f, q, h, v = FIRED[m, "gate_b512"], P(m, "rkv_b512"), P(m, "rkv_b1024"), P(m, "gate_b512")
    return lambda I: v[I].mean(1) - q[I].mean(1) - f[I].mean(1) * (h - q)[I].mean(1)
for m in SETS: show(m, rg(m))
show("pooled", avg([rg(m) for m in SETS]))
print("\n4. A plain length trigger on R-KV 512 (flag a problem once any sample reaches L tokens)")
for m in SETS:
    cap, d = D[m, "rkv_b512"]["cap"], P(m, "rkv_b1024") - P(m, "rkv_b512")
    f = FIRED[m, "gate_b512"]; rows = [("Wait >= 10", f, np.median(D[m, "gate_b512"]["first"][f]))]
    rows += [(f"length {L}", (D[m, "rkv_b512"]["T"] >= L).any(1), L) for L in (2048, 3072, 4096, 5120, 6144)]
    for n, s, pos in rows: print(f"  {m:6} {n:12} flags {s.sum():3} | capped samples caught {cap[s].sum() / cap.sum():.3f} | of these, no capped sample {(s & ~cap.any(1)).sum():3} | share of 512->1024 gain {(d * s).sum() / d.sum():.2f} | fires at {pos:.0f}")
print("\n5. Why the tie: share of the base run's memory-time on flagged problems, and a perfectly timed gate")
def curve(m, y, x, k="ss"):
    X = [P(m, a, k) for a in ("rkv_b320", "rkv_b512", "rkv_b1024")]; Y = [P(m, a) for a in ("rkv_b320", "rkv_b512", "rkv_b1024")]
    def f(I):
        xs, ys = [v[I].mean(1) for v in X], [v[I].mean(1) for v in Y]; xx = x[I].mean(1); lo = xx <= xs[1]
        x0, x1, y0, y1 = np.where(lo, xs[0], xs[1]), np.where(lo, xs[1], xs[2]), np.where(lo, ys[0], ys[1]), np.where(lo, ys[1], ys[2])
        return y[I].mean(1) - (y0 + (xx - x0) / (x1 - x0) * (y1 - y0))
    return f
for (m, g), f in FIRED.items():
    base = "rkv_b512" if g == "gate_b512" else "rkv_b320"; s = P(m, base, "ss"); print(f"  {m:6} {base}: flagged problems hold {s[f].sum() / s.sum():.2f} of memory-time")
pf = []
for m in SETS:
    f = FIRED[m, "gate_b512"]; y, x = (np.where(f, P(m, "rkv_b1024", k), P(m, "rkv_b512", k)) for k in ("acc", "ss"))
    c = curve(m, y, x); pf.append(c); print(f"  {m}: 1024 from token 0 on exactly the flagged problems costs {100 * (1 - x.mean() / P(m, 'rkv_b1024', 'ss').mean()):.1f}% less memory-time than 1024 for all"); show(f"{m}: that perfectly timed gate minus R-KV's curve", c)
show("pooled", avg(pf))
print("\n6. Gain by MATH level, and problems better / worse")
for m in SETS:
    lv = D[m, "gate_b512"]["level"]; f = FIRED[m, "gate_b512"]
    for l in sorted(set(lv)): s = lv == l; print(f"  {m} level {l} (n={s.sum()}): fires on {100 * f[s].mean():.0f}%", end=""); show("  V2 - R-KV 512", on(m, "gate_b512", "rkv_b512", s))
for m in SETS:
    for a, b in (("gate_b512", "rkv_b512"), ("v2eq_b320", "rkv_b320")): d = P(m, a) - P(m, b); print(f"  {m} {a} - {b}: better {(d > 0).sum()}, worse {(d < 0).sum()}, same {(d == 0).sum()}")
print("\n7. Memory-time as our batched code ran it (finished rows keep their cache until the batch ends)")
for a, b in (("v2eq_b320", "rkv_b512"), ("gate_b512", "rkv_b512"), ("gate_b512", "rkv_b1024")): show(f"pooled {a} vs {b}, %", avg([pct(m, a, b, "run") for m in SETS]))
show("both configs, both models - R-KV curve, as-run cost", avg([curve(m, P(m, g), P(m, g, "run"), "run") for m, g in FIRED]))
show("the same, main cost", avg([curve(m, P(m, g), P(m, g, "ss")) for m, g in FIRED]))
print("\n8. Random eviction (prompt kept) at 512 against the gate")
for m in SETS:
    for g in ("v2eq_b320", "gate_b512"): show(f"{m} random 512 - {g}", diff(m, "rand_b512", g)); print(f"      memory-time {pct(m, 'rand_b512', g, 'ss')(ALL)[0]:+.1f}%")
show("pooled V2-eq - R-KV 512 accuracy", avg([diff(m, "v2eq_b320", "rkv_b512") for m in SETS]))
