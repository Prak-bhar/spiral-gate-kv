"""Session 34: rule D (AIME24, Llama-8B) is descriptive only; this prints its table.

    python3 -I tools/aime_descriptive.py <dir> REF ARM[:BASE[:GATED]] [...]
    e.g. python3 -I tools/aime_descriptive.py our_results/aime24_score_s34 rkv_b512:512 \\
             rkv_b512:512 gate_b512:512:1024 v2eq_b320:320:768 rkv_b1024:1024

<dir> holds aime24_<arm>_8b.jsonl (merged: index += FROM) and scored/aime24_<arm>_8b/ (score_each.sh ... aime24).
The first spec is the reference for the paired differences. Per arm: accuracy, cap rate (prefill + output >= 16382, as in
paired_pilot.py), tokens/sample, slot-steps/sample (same replay as equal_memory_curve.py; a gated arm's budget becomes
GATED from gate_first), problems fired, and the paired difference to the reference with a bootstrap 95% CI over the
30 problems (10,000 resamples, seed 0). 30 problems is too few for a confirmatory test: the CI is descriptive.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1]); specs = sys.argv[2:]
CAP, STEP, K, REPS = 16384, 128, 4, 10000


def replay(prefill, T, base, gated_from=None, gated=1024):
    """Copied from equal_memory_curve.py."""
    c, ss, peak, t = prefill, 0, prefill, 0
    while t < T:
        n = min(STEP - t % STEP, T - t)
        ss += n * c + n * (n + 1) // 2; peak = max(peak, c + n)
        b = gated if gated_from is not None and t + n >= gated_from else base
        c += n; t += n
        if t % STEP == 0 and c >= b:
            c = b
    return ss, peak


def load(arm, base, gated):
    tag = f"aime24_{arm}_8b"
    sc = defaultdict(list)
    for d in map(json.loads, open(D / "scored" / tag / "evaluation/aime24/default-aime24_math_eval.jsonl")):
        sc[d["question"]].append(bool(d["score"][0]))
    byq, seen = defaultdict(list), defaultdict(int)
    for r in map(json.loads, open(D / f"{tag}.jsonl")):
        q = r["question"]; i = seen[q]; seen[q] += 1
        g = r.get("gate_first") if gated else None
        ss, _ = replay(r["prefill_tokens"], r["output_tokens"], base, g, gated)
        byq[r["id"]].append(dict(ok=sc[q][i], ss=ss, T=r["output_tokens"], g=g,
                                 cap=r["output_tokens"] + r["prefill_tokens"] >= CAP - 2))
    assert all(len(v) == K for v in byq.values()), f"{arm}: not {K} samples per problem"
    return byq


arms = []
for s in specs:
    p = s.split(":"); arms.append((p[0], int(p[1]), int(p[2]) if len(p) == 3 else None))
data = {a: load(a, b, g) for a, b, g in arms}
ids = sorted(set.intersection(*(set(v) for v in data.values())))
acc = {a: {u: sum(x["ok"] for x in data[a][u]) / K for u in ids} for a in data}
ref = arms[0][0]
rng = random.Random(0)
boot = [[rng.choice(ids) for _ in ids] for _ in range(REPS)]
print(f"{D}  AIME24, {len(ids)} problems x K = {K}; reference {ref}; descriptive only (rule D)")
print(f"{'arm':12} {'budget':>10} {'acc':>6} {'cap%':>6} {'tokens':>7} {'slot-steps':>11} {'fired':>6}   diff vs {ref} [95% CI]")
for a, b, g in arms:
    rows = [x for u in ids for x in data[a][u]]
    fired = sum(data[a][u][0]["g"] is not None for u in ids) if g else None
    m = lambda f: sum(f(x) for x in rows) / len(rows)
    line = (f"{a:12} {(f'{b}->{g}' if g else str(b)):>10} {100 * m(lambda x: x['ok']):6.1f} {100 * m(lambda x: x['cap']):6.1f} "
            f"{m(lambda x: x['T']):7.0f} {m(lambda x: x['ss']) / 1e6:9.3f} M {(f'{fired}/{len(ids)}' if g else '-'):>6}")
    if a != ref:
        d = [acc[a][u] - acc[ref][u] for u in ids]
        bs = sorted(sum(acc[a][u] - acc[ref][u] for u in s) / len(s) for s in boot)
        line += (f"   {100 * sum(d) / len(d):+5.1f} [{100 * bs[int(.025 * REPS)]:+5.1f}, {100 * bs[int(.975 * REPS)]:+5.1f}]"
                 f"  (+{sum(x > 0 for x in d)} / -{sum(x < 0 for x in d)})")
    print(line)
