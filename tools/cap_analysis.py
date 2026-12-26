"""How much of an arm's accuracy loss against a reference comes from generations that never finish?

    python3 tools/cap_analysis.py <scored-dir> <raw-dir> REF ARM [ARM ...]

Same inputs as paired_pilot.py (score_each.sh output + the raw run files), matched by question,
on the problems both runs contain. k samples per problem are allowed (k = 1 works too).

Per problem p, with c = share of samples that hit the length cap, a = accuracy among samples
that finished (0 by convention when none did), and z = accuracy among capped samples (about 0):

    acc_arm - acc_ref = (1 - c_arm)(a_arm - a_ref)    finished: lower accuracy when it does finish
                      + a_ref (c_ref - c_arm)         cap: more samples run to the cap
                      + (c_arm z_arm - c_ref z_ref)   capped but correct (tiny)

This is an exact identity. The cap term values each extra capped sample at the reference's
finished accuracy on that problem. The mirrored split, (1 - c_ref)(a_arm - a_ref) + a_arm (c_ref - c_arm) + ...,
values it at the arm's own finished accuracy and is printed as a sensitivity check.
Every term is averaged over problems with a paired bootstrap 95% CI (problems resampled).

Also printed: strata by the reference's solve rate (a covariate the arm cannot affect), the share of
each arm's wrong samples that are cap hits, a loop check on capped outputs (zlib ratio of the last
4,000 characters: ordinary reasoning text compresses to ~0.3-0.4, a loop to well under 0.1), and
the length inflation among samples that finished.
"""
import json, random, sys, zlib
from collections import defaultdict
from pathlib import Path

CAP = 16384


def load(scored, raw, tag):
    """question -> list of (correct, capped, output_tokens, tail_zlib_ratio), in sample order."""
    sc = defaultdict(list)
    for d in map(json.loads, open(Path(scored) / tag / "evaluation/math/default-math_math_eval.jsonl")):
        sc[d["question"]].append(bool(d["score"][0]))
    out, seen = defaultdict(list), defaultdict(int)
    for r in map(json.loads, open(Path(raw) / f"{tag}.jsonl")):
        q = r["question"]
        i = seen[q]
        seen[q] += 1
        tail = r["output"][-4000:].encode()
        ratio = len(zlib.compress(tail, 9)) / max(1, len(tail))
        out[q].append((sc[q][i], r["output_tokens"] + r["prefill_tokens"] >= CAP - 2, r["output_tokens"], ratio))
    return out


def stats(samples):
    n = len(samples)
    fin = [s for s in samples if not s[1]]
    cap = [s for s in samples if s[1]]
    c = len(cap) / n
    a = sum(s[0] for s in fin) / len(fin) if fin else 0.0
    z = sum(s[0] for s in cap) / len(cap) if cap else 0.0
    acc = sum(s[0] for s in samples) / n
    return acc, c, a, z


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def boot(vals, reps=10000, seed=0):
    rng, n = random.Random(seed), len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1]


def fmt(vals):
    lo, hi = boot(vals)
    return f"{100 * mean(vals):+6.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]"


scored, raw, ref, *arms = sys.argv[1:]
R = load(scored, raw, ref)
for arm in arms:
    A = load(scored, raw, arm)
    qs = sorted(set(R) & set(A))
    k_ref, k_arm = len(R[qs[0]]), len(A[qs[0]])
    print(f"\n=== {arm} vs {ref}: {len(qs)} problems, k = {k_arm} / {k_ref}")

    rows = []
    for q in qs:
        accR, cR, aR, zR = stats(R[q])
        accA, cA, aA, zA = stats(A[q])
        rows.append(dict(
            q=q, accR=accR, accA=accA, cR=cR, cA=cA,
            diff=accA - accR,
            fin=(1 - cA) * (aA - aR), cap=aR * (cR - cA), rest=cA * zA - cR * zR,
            fin2=(1 - cR) * (aA - aR), cap2=aA * (cR - cA),
        ))
    accR = mean([r["accR"] for r in rows])
    accA = mean([r["accA"] for r in rows])
    print(f"accuracy  ref {100 * accR:.1f}  arm {100 * accA:.1f}")
    print(f"cap rate  ref {100 * mean([r['cR'] for r in rows]):.1f}%  arm {100 * mean([r['cA'] for r in rows]):.1f}%")
    print("decomposition of arm - ref (points, 95% CI over problems):")
    print(f"  total                       {fmt([r['diff'] for r in rows])}")
    print(f"  cap (more runs to the cap)  {fmt([r['cap'] for r in rows])}")
    print(f"  finished (worse when done)  {fmt([r['fin'] for r in rows])}")
    print(f"  capped-but-correct          {fmt([r['rest'] for r in rows])}")
    print(f"  sensitivity, cap valued at the arm's own finished accuracy: cap {fmt([r['cap2'] for r in rows])}"
          f"  finished {fmt([r['fin2'] for r in rows])}")

    print("strata by the reference's solve rate on the problem:")
    for name, lo, hi in [("ref always right", 1.0, 1.0), ("ref sometimes", 1e-9, 1 - 1e-9), ("ref never right", 0.0, 0.0)]:
        S = [r for r in rows if lo <= r["accR"] <= hi]
        if not S:
            continue
        print(f"  {name:17} n={len(S):3}  ref {100 * mean([r['accR'] for r in S]):5.1f}  arm {100 * mean([r['accA'] for r in S]):5.1f}"
              f"  diff {100 * mean([r['diff'] for r in S]):+5.1f}  of which cap {100 * mean([r['cap'] for r in S]):+5.1f}"
              f"  cap rate ref/arm {100 * mean([r['cR'] for r in S]):4.1f}/{100 * mean([r['cA'] for r in S]):4.1f}%")

    for name, D in [("ref", R), ("arm", A)]:
        S = [s for q in qs for s in D[q]]
        wrong = [s for s in S if not s[0]]
        capped = [s for s in S if s[1]]
        fin = [s for s in S if not s[1]]
        loops = sum(s[3] < 0.1 for s in capped)
        print(f"{name}: {len(wrong)} wrong samples, {sum(s[1] for s in wrong)} of them capped "
              f"({100 * sum(s[1] for s in wrong) / max(1, len(wrong)):.0f}%); capped tail zlib ratio median "
              f"{sorted(s[3] for s in capped)[len(capped) // 2] if capped else float('nan'):.3f} ({loops}/{len(capped)} < 0.1), "
              f"finished median {sorted(s[3] for s in fin)[len(fin) // 2]:.3f}")

    both = [q for q in qs if any(not s[1] for s in R[q]) and any(not s[1] for s in A[q])]
    infl = [mean([s[2] for s in A[q] if not s[1]]) / mean([s[2] for s in R[q] if not s[1]]) for q in both]
    tot = sum(mean([s[2] for s in A[q] if not s[1]]) for q in both) / sum(mean([s[2] for s in R[q] if not s[1]]) for q in both)
    print(f"finished-sample length, arm / ref, on {len(both)} problems where both finish: "
          f"pooled {tot:.2f}x, median per problem {sorted(infl)[len(infl) // 2]:.2f}x")
