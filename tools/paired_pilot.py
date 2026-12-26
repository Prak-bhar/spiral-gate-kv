"""Paired comparison of scored MATH runs (score_each.sh output), matched by question.

    python3 tools/paired_pilot.py <scored-dir> <raw-dir> REF ARM [ARM ...]

For each ARM against REF, on the problems both contain: accuracy, flips each way,
exact two-sided McNemar, and length-cap hits from the raw outputs.

With k samples per problem (run_math.py --num_return_sequences k), a problem's
accuracy is the mean over its samples and cap hits are counted per sample / k.
arm+ / arm- are then the problems where the arm's mean is higher / lower, and the
McNemar p is replaced by a paired bootstrap 95% CI of the difference (problems
resampled), since McNemar needs one binary outcome per problem.
"""
import json, math, random, sys
from collections import defaultdict
from pathlib import Path

scored, raw, ref, *arms = sys.argv[1:]
CAP = 16384


def correct(tag):
    """question -> correctness of each sample (one entry when k = 1)."""
    f = Path(scored) / tag / "evaluation/math/default-math_math_eval.jsonl"
    out = defaultdict(list)
    for d in map(json.loads, open(f)):
        out[d["question"]].append(bool(d["score"][0]))
    return out


def capped(tag):
    out = defaultdict(list)
    for r in map(json.loads, open(Path(raw) / f"{tag}.jsonl")):
        out[r["problem"]].append(r["output_tokens"] + r["prefill_tokens"] >= CAP - 2)
    return out


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_ci(diffs, reps=10000, seed=0):
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def mean(xs):
    return sum(xs) / len(xs)


R, Rc = correct(ref), capped(ref)
print(f"{'arm':18} {'n':>4} {'k':>3} {'ref%':>6} {'arm%':>6} {'diff':>6} {'arm+':>5} {'arm-':>5}"
      f" {'p | 95% CI':>15} {'cap ref/arm':>12}")
for arm in arms:
    A, Ac = correct(arm), capped(arm)
    common = [q for q in A if q in R]
    n = len(common)
    r = [mean(R[q]) for q in common]; a = [mean(A[q]) for q in common]
    k = max(len(A[q]) for q in common)
    up = sum(x > y for x, y in zip(a, r)); down = sum(x < y for x, y in zip(a, r))
    if k == 1 and max(len(R[q]) for q in common) == 1:
        stat = f"{mcnemar(up, down):.3f}"
    else:
        lo, hi = bootstrap_ci([x - y for x, y in zip(a, r)])
        stat = f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"
    cap_r = sum(mean(Rc.get(q, [False])) for q in common); cap_a = sum(mean(Ac.get(q, [False])) for q in common)
    print(f"{arm:18} {n:4} {k:3} {100 * mean(r):6.1f} {100 * mean(a):6.1f} {100 * (mean(a) - mean(r)):+6.1f}"
          f" {up:5} {down:5} {stat:>15} {cap_r:5g}/{cap_a:g}")
