"""Session 23: accuracy difference vs a reference by FullKV-length tertile (and MATH level 1-3 / 4-5), paired bootstrap CIs.

    python3 -I tools/tertile_split.py <score-dir with math_fullkv_8b.jsonl + scored/> REF ARM [ARM ...]

Reproduces OSINT round 5 section 1b for SR-KV exactly (+0.3 / +0.9 / -22.6)."""
import json, sys, random
from collections import defaultdict
from pathlib import Path
D = Path(sys.argv[1]); REF = sys.argv[2]; ARMS = sys.argv[3:]
def acc(tag):
    out = defaultdict(list)
    for l in open(D/"scored"/tag/"evaluation/math/default-math_math_eval.jsonl"):
        d = json.loads(l); out[d["question"]].append(bool(d["score"][0]))
    return {q: sum(v)/len(v) for q, v in out.items()}
flen, lvl = defaultdict(list), {}
for l in open(D/"math_fullkv_8b.jsonl"):
    r = json.loads(l); flen[r["problem"]].append(r["output_tokens"]); lvl[r["problem"]] = r.get("level")
ref = acc(REF); arms = {a: acc(a) for a in ARMS}
qs = sorted(set(ref) & set(flen) & set.intersection(*[set(v) for v in arms.values()]), key=lambda q: sum(flen[q])/len(flen[q]))
n = len(qs); cut = [0, n//3, 2*n//3, n]
def ci(ds, B=4000):
    rng = random.Random(0); m = len(ds); bs = sorted(sum(rng.choice(ds) for _ in range(m))/m for _ in range(B))
    return 100*sum(ds)/m, 100*bs[int(.025*B)], 100*bs[int(.975*B)]
print(f"ref = {REF}, {n} problems, tertiles by FullKV mean output length")
for name, (a, b) in zip(["short", "medium", "long"], zip(cut, cut[1:])):
    sub = qs[a:b]; ml = sum(sum(flen[q])/len(flen[q]) for q in sub)/len(sub)
    line = f"{name:7} n={len(sub):3} mean_len={ml:6.0f}  ref {100*sum(ref[q] for q in sub)/len(sub):5.1f}"
    for t, A in arms.items():
        m, lo, hi = ci([A[q]-ref[q] for q in sub]); line += f" | {t.replace('math_','').replace('_8b','')} {100*sum(A[q] for q in sub)/len(sub):5.1f} {m:+5.1f} [{lo:+.1f},{hi:+.1f}]"
    print(line)
    for lab, keep in [("L1-3", lambda q: str(lvl[q]) in "123"), ("L4-5", lambda q: str(lvl[q]) in "45")]:
        s2 = [q for q in sub if lvl[q] is not None and keep(q)]
        if not s2: continue
        line = f"   {lab} n={len(s2):3}"
        for t, A in arms.items():
            m, lo, hi = ci([A[q]-ref[q] for q in s2]); line += f" | {t.replace('math_','').replace('_8b','')} {m:+5.1f} [{lo:+.1f},{hi:+.1f}]"
        print(line)
