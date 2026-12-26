"""Session 19: merge chunked grid arms (same rule as merge_s18.py merge(): index += FROM, full 50-problem chunks only).

    python3 -I tools/merge_s19.py <grid_k4-dir> <out-dir> ARM [ARM ...]    e.g. rand_b512 srkv_t025_b1c snapkv_b512

Writes <out-dir>/math_<ARM>_8b.jsonl and prints rows, problems, gen seconds per problem (sum over the k rows) and peak memory.
Session 31: SUF=q7b (env) merges the Qwen-7B files math_<ARM>_<FROM>_q7b.jsonl instead; unset it is "8b" as before.
"""
import json, os, re, sys
from pathlib import Path
grid, out = map(Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True)
K, CHUNK = 4, 50
SUF = os.environ.get("SUF", "8b")
rows = lambda f: [json.loads(l) for l in open(f)]
def merge(arm):
    merged = []
    for f in sorted(grid.glob(f"math_{arm}_*_{SUF}.jsonl"), key=lambda p: int(re.search(rf"_(\d+)_{SUF}", p.name)[1])):
        frm = int(re.search(rf"_(\d+)_{SUF}", f.name)[1]); rs = rows(f)
        if len(rs) != CHUNK * K:
            print(f"  skip {f.name}: {len(rs)} rows (partial)"); continue
        for r in rs: r["index"] += frm
        merged += rs
    idx = sorted({r["index"] for r in merged})
    assert idx == list(range(len(idx))), f"{arm}: indices not contiguous"
    assert len(merged) == K * len(idx), f"{arm}: not {K} per problem"
    return merged
for arm in sys.argv[3:]:
    rs = merge(arm); name = f"math_{arm}_{SUF}.jsonl"
    with open(out / name, "w") as fh:
        for r in rs: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sec = sum(r["gen_seconds"] for r in rs)
    print(f"{name:32} {len(rs):5} rows {len({r['unique_id'] for r in rs}):4} problems  gen {sec/len({r['unique_id'] for r in rs}):.0f} s/problem  peak {max(r['peak_mem_gb'] for r in rs):.1f} GB")
