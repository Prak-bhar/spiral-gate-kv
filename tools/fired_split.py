"""Session 31: integrity check and fired/unfired split for a gated arm.

    python3 -I tools/fired_split.py <dir> SUF GATED BASE_ARM [OTHER ...]
    e.g. python3 -I tools/fired_split.py our_results/grid_k4_score_s31 8b v2eq_b320 rkv_b320 rkv_b512 fullkv

<dir> holds math_<arm>_<SUF>.jsonl and scored/math_<arm>_<SUF>/ (score_each.sh). On problems where the gate never fired,
GATED must equal BASE_ARM (R-KV at the gate's base budget) byte for byte; the count is printed. Then each arm's accuracy
on the problems where GATED fired vs never fired (an arm missing some problems is split on the ones it has).
"""
import json, sys
from collections import defaultdict
from pathlib import Path
D, SUF, G, B, *O = sys.argv[1:]; D = Path(D)
def raw(a): 
    out = defaultdict(list)
    for r in map(json.loads, open(D / f"math_{a}_{SUF}.jsonl")): out[r["unique_id"]].append(r)
    return out
def acc(a):
    sc = defaultdict(list)
    for d in map(json.loads, open(D / "scored" / f"math_{a}_{SUF}" / "evaluation/math/default-math_math_eval.jsonl")): sc[d["question"]].append(bool(d["score"][0]))
    rw = raw(a); return {u: sum(sc[v[0]["question"]]) / len(v) for u, v in rw.items()}
g, b = raw(G), raw(B)
common = sorted(set(g) & set(b))
fired = [u for u in common if g[u][0].get("gate_first") is not None]; unf = [u for u in common if u not in fired]
same = sum(x["output"] == y["output"] for u in unf for x, y in zip(sorted(g[u], key=lambda r: r["sample_idx"]), sorted(b[u], key=lambda r: r["sample_idx"])))
print(f"{G} vs {B}: n={len(common)}, fired {len(fired)}, unfired {len(unf)}; unfired rows byte-identical: {same}/{4*len(unf)}")
gf = [g[u][0]["gate_first"] for u in fired]; print(f"  gate_first (generated tokens at firing): median {sorted(gf)[len(gf)//2]}, min {min(gf)}, max {max(gf)}")
for a in [G, B, *O]:
    A = acc(a); f = [u for u in fired if u in A]; n = [u for u in unf if u in A]
    print(f"  {a:12} fired {100*sum(A[u] for u in f)/len(f):5.1f} (n={len(f)})   unfired {100*sum(A[u] for u in n)/len(n):5.1f} (n={len(n)})")
