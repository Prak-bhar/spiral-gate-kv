"""E2: when a sample runs to the length cap, does it already know the answer?

    python3 -I tools/e2_analysis.py <scored-dir> <raw-dir> E2NAT E2FORCED ARM REF

E2NAT / E2FORCED: the E2 rows scored on the natural output and on forced_output (tools/merge_s18.py).
ARM: the full grid run the E2 problems came from (e.g. math_rkv_b512_8b); REF: the uncompressed run.
Samples are matched by question and sample order (both files keep run_math.py's order).
Prints the forced accuracy of the unfinished samples, set against what the same problems give when a
sample does finish (the arm's own finished samples, and REF), and what forcing does to ARM's accuracy and
its gap to REF over all of ARM's problems.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

scored, raw, nat, frc, arm, ref = sys.argv[1:7]


def load(tag):
    """question -> [(correct, row)] in sample order."""
    sc = defaultdict(list)
    for d in map(json.loads, open(Path(scored) / tag / "evaluation/math/default-math_math_eval.jsonl")):
        sc[d["question"]].append((bool(d["score"][0]), d["pred"]))
    out, seen = defaultdict(list), defaultdict(int)
    for r in map(json.loads, open(Path(raw) / f"{tag}.jsonl")):
        q = r["question"]
        c, pred = sc[q][seen[q]]
        seen[q] += 1
        r["_pred"] = pred
        out[q].append((c, r))
    return out


N, F, A, Rf = load(nat), load(frc), load(arm), load(ref)
probs = sorted(F)
unf = [(q, i) for q in probs for i, (_, r) in enumerate(F[q]) if not r["finished"]]
fin = [(q, i) for q in probs for i, (_, r) in enumerate(F[q]) if r["finished"]]
pct = lambda xs: 100 * sum(xs) / len(xs) if xs else float("nan")

print(f"E2 problems {len(probs)}, samples {sum(len(F[q]) for q in probs)}: "
      f"{len(unf)} unfinished, {len(fin)} finished")
closed = sum(bool(F[q][i][1]["forced_closed"]) for q, i in unf)
print(f"forced box closed: {closed}/{len(unf)}; forced tokens median "
      f"{sorted(F[q][i][1]['forced_tokens'] for q, i in unf)[len(unf) // 2]}")
print()
print(f"unfinished samples, natural output correct : {pct([N[q][i][0] for q, i in unf]):5.1f}%")
print(f"unfinished samples, forced answer correct  : {pct([F[q][i][0] for q, i in unf]):5.1f}%")
print(f"finished samples on the same problems      : {pct([F[q][i][0] for q, i in fin]):5.1f}%  (arm)")
print(f"REF, all samples on the same problems      : {pct([c for q in probs for c, _ in Rf[q]]):5.1f}%")
rfin = [c for q in probs for c, r in Rf[q] if r["output_tokens"] + r["prefill_tokens"] < 16382]
print(f"REF, finished samples on the same problems : {pct(rfin):5.1f}%")
# problem-weighted: for each problem with an unfinished sample, forced accuracy vs REF's accuracy
pw = [(pct([F[q][i][0] for qq, i in unf if qq == q]), pct([c for c, _ in Rf[q]])) for q in probs
      if any(qq == q for qq, _ in unf)]
print(f"per problem (n={len(pw)}), forced unfinished vs REF: {sum(a for a, _ in pw) / len(pw):5.1f}% vs "
      f"{sum(b for _, b in pw) / len(pw):5.1f}%")

# does each forced answer agree with the problem's other samples?
agree = defaultdict(int)
for q, i in unf:
    p = F[q][i][1]["_pred"]
    others = [r["_pred"] for c, r in Rf[q]]
    agree["matches a REF sample's answer"] += p in others
    agree["matches another forced sample of the problem"] += any(
        F[q][j][1]["_pred"] == p for qq, j in unf if qq == q and j != i)
for k, v in agree.items():
    print(f"forced answer {k}: {v}/{len(unf)}")

# effect on ARM's accuracy: swap in E2 rows for the problems E2 covered
def acc_by_problem(D):
    return {q: sum(c for c, _ in D[q]) / len(D[q]) for q in D}


a_arm, a_ref = acc_by_problem(A), acc_by_problem(Rf)
a_frc = dict(a_arm)
for q in probs:
    a_frc[q] = sum(c for c, _ in F[q]) / len(F[q])
qs = sorted(set(a_arm) & set(a_ref))
rng = random.Random(0)


def ci(f):
    bs = sorted(sum(f(qs[rng.randrange(len(qs))]) for _ in qs) / len(qs) for _ in range(10000))
    return 100 * bs[250], 100 * bs[9750]


for name, d in (("natural", a_arm), ("forced", a_frc)):
    m = 100 * sum(d[q] - a_ref[q] for q in qs) / len(qs)
    lo, hi = ci(lambda q: d[q] - a_ref[q])
    print(f"{arm} {name:7}: {100 * sum(d[q] for q in qs) / len(qs):5.1f}%  vs REF {100 * sum(a_ref[q] for q in qs) / len(qs):5.1f}%"
          f"  diff {m:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]  (n={len(qs)})")
