"""Adaptive (gated) arms against fixed R-KV budgets on every cost and quality measure, with paired bootstrap CIs.

    python3 -I tools/adaptive_scorecard.py > our_results/adaptive_scorecard/scorecard.txt      (run from optionA_rkv/)

POST HOC (2026-12-23): written after rules A and B were scored. The pre-registered tests stay in equal_memory_curve.py.
Cache replay as in equal_memory_curve.py. Per sample: slot-steps (memory-time), peak slots, generated tokens, capped.
"occ" is slot-steps / tokens: the slots held at an average
decoding step, which is what an active trace costs a busy server. "mean peak" is the peak of each sample averaged over samples. The max over samples (885 for R-KV b320 and b512) is set by one
problem with a 757-token prompt and says nothing about the method. 10,000 resamples of problems, seed 0; the two
models are pooled by averaging their differences. Both ran the SAME 250 problems, so problems are resampled jointly
(changed after the 2026-12-23 review; the earlier output is kept as scorecard_independent_resampling.txt).
"""
import json, random
from collections import defaultdict
from pathlib import Path
STEP, CAP, K, REPS = 128, 16384, 4, 10000
SETS = {"Llama-8B": ("our_results/grid_k4_score_s31", "8b"), "Qwen-7B": ("our_results/qwen7b_score_s34", "q7b")}
ARMS = {"rkv_b320": (320, None), "rkv_b512": (512, None), "rkv_b1024": (1024, None), "v2eq_b320": (320, 768), "gate_b512": (512, 1024)}
M = ["acc", "cap", "tok", "ss", "peak"]


def replay(p, T, base, gf, g):
    c, ss, peak, t = p, 0, p, 0
    while t < T:
        n = min(STEP - t % STEP, T - t); ss += n * c + n * (n + 1) // 2; peak = max(peak, c + n)
        b = g if gf is not None and t + n >= gf else base
        c += n; t += n
        if t % STEP == 0 and c >= b: c = b
    return ss, peak


def load(D, suf, arm):
    b, g = ARMS[arm]; tag = f"math_{arm}_{suf}"; sc = defaultdict(list); seen = defaultdict(int); out = defaultdict(list)
    for d in map(json.loads, open(Path(D) / "scored" / tag / "evaluation/math/default-math_math_eval.jsonl")): sc[d["question"]].append(bool(d["score"][0]))
    for r in map(json.loads, open(Path(D) / f"{tag}.jsonl")):
        q = r["question"]; i = seen[q]; seen[q] += 1
        ss, pk = replay(r["prefill_tokens"], r["output_tokens"], b, r.get("gate_first") if g else None, g)
        out[r["unique_id"]].append((100 * sc[q][i], 100 * (r["output_tokens"] + r["prefill_tokens"] >= CAP - 2), r["output_tokens"], ss / 1e6, pk))
    assert len(out) == 250 and all(len(v) == K for v in out.values())
    return {u: [sum(s[j] for s in v) / K for j in range(5)] for u, v in out.items()}


DATA = {m: {a: load(D, s, a) for a in ARMS} for m, (D, s) in SETS.items()}
def mean(m, a, j, ps): return sum(DATA[m][a][u][j] for u in ps) / len(ps)
def occ(m, a, ps): return 1e6 * mean(m, a, 3, ps) / mean(m, a, 2, ps)   # slots held per decoding step
def ci(f, seed=0):
    rng = random.Random(seed); P = {m: sorted(DATA[m]["rkv_b512"]) for m in SETS}
    def draw(): i = [rng.randrange(250) for _ in range(250)]; return {m: [p[k] for k in i] for m, p in P.items()}
    bs = sorted(f(draw()) for _ in range(REPS))
    return f(P), bs[int(.025 * REPS)], bs[int(.975 * REPS) - 1]
def show(lbl, f, unit=""): d, lo, hi = ci(f); print(f"  {lbl:44} {d:+7.2f}{unit}  [{lo:+.2f}, {hi:+.2f}]")

for m in SETS:
    ps = sorted(DATA[m]["rkv_b512"]); print(f"\n{m}: means over 250 problems x 4\n  {'arm':10}" + "".join(f"{x:>10}" for x in [*M, "occ"]))
    for a in ARMS: print(f"  {a:10}" + "".join(f"{mean(m, a, j, ps):10.3f}" for j in range(5)) + f"{occ(m, a, ps):10.1f}")
for g, r in (("v2eq_b320", "rkv_b512"), ("gate_b512", "rkv_b512"), ("gate_b512", "rkv_b1024"), ("v2eq_b320", "rkv_b320")):
    print(f"\n== {g} - {r}  (acc, cap in points; others in % of {r})")
    for scope in [*SETS, "pooled"]:
        ms = list(SETS) if scope == "pooled" else [scope]
        for j, x in enumerate(M):
            if j < 2: f = lambda P: sum(mean(m, g, j, P[m]) - mean(m, r, j, P[m]) for m in ms) / len(ms)
            else: f = lambda P: sum(100 * (mean(m, g, j, P[m]) / mean(m, r, j, P[m]) - 1) for m in ms) / len(ms)
            show(f"{scope} {x}", f, "" if j < 2 else "%")
        show(f"{scope} occ", lambda P: sum(100 * (occ(m, g, P[m]) / occ(m, r, P[m]) - 1) for m in ms) / len(ms), "%")
def curve(g, j, m, ps):
    pts = sorted((mean(m, a, j, ps), mean(m, a, 0, ps)) for a in ("rkv_b320", "rkv_b512", "rkv_b1024")); x = mean(m, g, j, ps)
    i = 0 if x <= pts[1][0] else 1; (x0, y0), (x1, y1) = pts[i], pts[i + 1]
    return mean(m, g, 0, ps) - (y0 + (x - x0) / (x1 - x0) * (y1 - y0))
for j, nm in ((3, "memory-time (slot-steps), the pre-registered axis"), (4, "mean per-sample peak (POST HOC axis)")):
    print(f"\n== gated - R-KV curve interpolated on {nm}")
    for g in ("v2eq_b320", "gate_b512"):
        for m in SETS: show(f"{g} {m}", lambda P: curve(g, j, m, P[m]))
        show(f"{g} pooled", lambda P: sum(curve(g, j, m, P[m]) for m in SETS) / 2)
    show("both configs, both models, pooled", lambda P: sum(curve(g, j, m, P[m]) for m in SETS for g in ("v2eq_b320", "gate_b512")) / 4)
