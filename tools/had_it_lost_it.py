"""Session 31: among wrong samples that finished (not at the 16k cap), how often does the gold answer appear in the
output before the final answer (the model had it, then lost it)? Paired per arm on the problems all arms share.

    python3 -I tools/had_it_lost_it.py <dir> SUF ARM [ARM ...]
"""
import json, re, sys
from collections import defaultdict
from pathlib import Path

D, SUF, *arms = sys.argv[1:]; D = Path(D); CAP = 16384


def norm(s):
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "").replace("\\left", "").replace("\\right", "")
    return s.strip("$").rstrip(".")


def forms(gold):
    g = norm(gold); out = {g}
    m = re.fullmatch(r"-?\\frac\{(\d+)\}\{(\d+)\}", g)
    if m:
        out.add(("-" if g.startswith("-") else "") + f"{m[1]}/{m[2]}")
    return {f for f in out if len(f) >= 2 or not f.isdigit()}  # single digits match everywhere; skip them


def load(a):
    sc = defaultdict(list)
    for d in map(json.loads, open(D / "scored" / f"math_{a}_{SUF}" / "evaluation/math/default-math_math_eval.jsonl")):
        sc[d["question"]].append(bool(d["score"][0]))
    rows, seen = defaultdict(list), defaultdict(int)
    for r in map(json.loads, open(D / f"math_{a}_{SUF}.jsonl")):
        q = r["question"]; r["ok"] = sc[q][seen[q]]; seen[q] += 1; rows[r["unique_id"]].append(r)
    return rows


data = {a: load(a) for a in arms}
common = sorted(set.intersection(*(set(v) for v in data.values())))
print(f"{D} {SUF}: {len(common)} problems")
for a in arms:
    wf = had = skipped = 0
    for u in common:
        for r in data[a][u]:
            if r["ok"] or r["output_tokens"] + r["prefill_tokens"] >= CAP - 2:
                continue
            F = forms(r["answer"])
            if not F:
                skipped += 1; continue
            wf += 1
            body = norm(r["output"])
            last = body.rfind("\\boxed")
            body = body[:last] if last > 0 else body
            had += any(f in body for f in F)
    print(f"  {a:12} wrong & finished {wf:4}  gold appeared earlier {had:4} ({100 * had / max(1, wf):.0f}%)  [single-digit golds skipped {skipped}]")
