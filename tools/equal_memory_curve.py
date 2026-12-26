"""Session 31: the primary test of rules A and B (queue_2026-11-29_s30.txt): a gated arm against R-KV's
accuracy-vs-memory-time curve.

    python3 -I tools/equal_memory_curve.py <dir> SUF GATED:BASE:GATED_BUDGET [...] RKV_ARM:BUDGET [RKV_ARM:BUDGET ...]

    e.g. python3 -I tools/equal_memory_curve.py our_results/grid_k4_score_s31 8b \\
             v2eq_b320:320:768 gate_b512:512:1024 rkv_b320:320 rkv_b512:512 rkv_b1024:1024

<dir> holds math_<arm>_<SUF>.jsonl (raw run) and scored/math_<arm>_<SUF>/ (score_each.sh output). An argument with two
colons is a gated arm (base budget, then the budget from gate_first on); one colon is a point on R-KV's curve.

Cost = slot-steps per sample, replayed exactly as in tools/slot_steps.py: the cache grows by one slot per generated
token and is cut back to the budget at every 128-multiple once it has reached it; a gated arm's budget becomes
GATED_BUDGET from gate_first (shared by a problem's K samples). R-KV's accuracy at the gated arm's cost is interpolated
piecewise-linearly between adjacent curve points (sorted by cost), or extrapolated from the end segment if the cost is
outside the curve (flagged). Paired bootstrap over the problems common to every arm: 10,000 resamples, seed 0, costs
and accuracies recomputed in each. Rule A: the gated arm is above R-KV's curve only if the whole 95% CI is above 0.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

D, SUF, *specs = sys.argv[1:]
D = Path(D); CAP = 16384; STEP = 128; K = 4; REPS = 10000


def replay(prefill, T, base, gated_from=None, gated=1024):
    """Slot-steps and peak slots of one sample (block arithmetic as in slot_steps.py.replay)."""
    c, ss, peak, t = prefill, 0, prefill, 0
    while t < T:
        n = min(STEP - t % STEP, T - t)
        ss += n * c + n * (n + 1) // 2; peak = max(peak, c + n)
        b = gated if gated_from is not None and t + n >= gated_from else base
        c += n; t += n
        if t % STEP == 0 and c >= b:
            c = b
    return ss, peak


def load(arm, base, gated=None):
    tag = f"math_{arm}_{SUF}"
    sc = defaultdict(list)
    for d in map(json.loads, open(D / "scored" / tag / "evaluation/math/default-math_math_eval.jsonl")):
        sc[d["question"]].append(bool(d["score"][0]))
    byq, seen = defaultdict(list), defaultdict(int)
    for r in map(json.loads, open(D / f"{tag}.jsonl")):
        q = r["question"]; i = seen[q]; seen[q] += 1
        g = r.get("gate_first") if gated else None
        ss, peak = replay(r["prefill_tokens"], r["output_tokens"], base, g, gated)
        byq[r["unique_id"]].append(dict(ok=sc[q][i], ss=ss, peak=peak, T=r["output_tokens"], g=g,
                                        cap=r["output_tokens"] + r["prefill_tokens"] >= CAP - 2))
    assert all(len(v) == K for v in byq.values()), f"{arm}: not {K} samples per problem"
    return byq


gated_arms, curve = [], []
for s in specs:
    p = s.split(":")
    (gated_arms if len(p) == 3 else curve).append((p[0], *map(int, p[1:])))
data = {a: load(a, b) for a, b in curve}
data.update({a: load(a, b, g) for a, b, g in gated_arms})
probs = sorted(set.intersection(*(set(v) for v in data.values())))
print(f"{D}  suffix {SUF}: {len(probs)} problems common to all arms x K = {K}"
      + "".join(f"\n  {a}: {len(v)} problems in its file" for a, v in data.items() if len(v) != len(probs)))

# per-problem means, so a resample's arm mean is the mean of its problems' values
P = {a: {u: (sum(s["ok"] for s in v[u]) / K, sum(s["ss"] for s in v[u]) / K) for u in probs} for a, v in data.items()}


def mean_at(a, ps):
    return (100 * sum(P[a][u][0] for u in ps) / len(ps), sum(P[a][u][1] for u in ps) / len(ps))


print(f"\n{'arm':12} {'budget':>11} {'acc':>6} {'cap%':>6} {'tokens/sample':>14} {'slot-steps/sample':>18} {'peak slots':>11} {'fired':>8}")
for a, b, *g in curve + gated_arms:
    v = [s for u in probs for s in data[a][u]]
    acc, ss = mean_at(a, probs)
    fired = sum(1 for u in probs if data[a][u][0]["g"] is not None)
    print(f"{a:12} {str(b) + (f'->{g[0]}' if g else ''):>11} {acc:6.1f} {100 * sum(s['cap'] for s in v) / len(v):6.1f} "
          f"{sum(s['T'] for s in v) / len(v):14.0f} {ss / 1e6:16.3f} M {max(s['peak'] for s in v):11d} "
          f"{(f'{fired}/{len(probs)}' if g else '-'):>8}")


def diff(arm, ps):
    pts = sorted((mean_at(a, ps)[1], mean_at(a, ps)[0], a) for a, *_ in curve)
    acc, x = mean_at(arm, ps)
    i = next((j for j in range(len(pts) - 1) if x <= pts[j + 1][0]), len(pts) - 2)
    (x0, y0, a0), (x1, y1, a1) = pts[i], pts[i + 1]
    w = (x - x0) / (x1 - x0)
    return acc - (y0 + w * (y1 - y0)), (a0, a1, w)


print("\nGated arm minus R-KV interpolated at its slot-steps/sample (w = position between the two curve points it falls\n"
      "between: 0 = the lower, 1 = the upper; outside [0, 1] = extrapolation)")
for a, *_ in gated_arms:
    d, (a0, a1, w) = diff(a, probs)
    rng = random.Random(0)
    boots = sorted(diff(a, [rng.choice(probs) for _ in probs])[0] for _ in range(REPS))
    lo, hi = boots[int(0.025 * REPS)], boots[int(0.975 * REPS) - 1]
    flag = "  EXTRAPOLATED" if not 0 <= w <= 1 else ""
    verdict = "above the curve" if lo > 0 else ("below the curve" if hi < 0 else "on the curve (CI spans 0)")
    print(f"  {a:12} between {a0} and {a1}, w = {w:+.2f}{flag}   diff {d:+.1f}  [{lo:+.1f}, {hi:+.1f}]   -> {verdict}")
