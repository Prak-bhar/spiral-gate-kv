"""Build the Session 18 scoring folder from the chunked grid and the E2 runs.

    python3 -I tools/merge_s18.py <grid_k4-dir> <e2e4-dir> <out-dir>

Writes into <out-dir>, one file per run tag (what score_each.sh, cap_analysis.py and paired_pilot.py read):
  math_fullkv_8b.jsonl          FullKV 0-99 + the 100/150/200 chunks, index += FROM
  math_rkv_b512_8b.jsonl        R-KV b512 0-249, copied
  math_avokv_b512_8b.jsonl      every complete AvoKV-E chunk found, index += FROM
  math_e2nat_rkv_b512_8b.jsonl  E2 runs merged, natural output (to check against the grid)
  math_e2forced_rkv_b512_8b.jsonl  same rows, output := forced_output where the sample did not finish

Chunk files are math_<arm>_<FROM>_8b.jsonl; a chunk counts only if it holds 50 problems x 4 samples.
The E2 check: every E2 row's natural output must equal the grid R-KV row with the same unique_id and
candidate_idx, otherwise the forced answers are not answers of the grid's samples.
"""
import json, re, sys
from pathlib import Path

grid, e2dir, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
K, CHUNK = 4, 50


def rows(f):
    return [json.loads(l) for l in open(f)]


def write(name, rs):
    with open(out / name, "w") as fh:
        for r in rs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name:34} {len(rs):5} rows  {len({r['unique_id'] for r in rs}):4} problems")


def merge(arm, base=None):
    merged = rows(grid / base) if base else []
    for f in sorted(grid.glob(f"math_{arm}_*_8b.jsonl"), key=lambda p: int(re.search(r"_(\d+)_8b", p.name)[1])):
        frm = int(re.search(r"_(\d+)_8b", f.name)[1])
        rs = rows(f)
        if len(rs) != CHUNK * K:
            print(f"  skip {f.name}: {len(rs)} rows (partial)")
            continue
        for r in rs:
            r["index"] += frm
        merged += rs
    idx = sorted({r["index"] for r in merged})
    assert idx == list(range(len(idx))), f"{arm}: problem indices not contiguous"
    assert len(merged) == K * len(idx), f"{arm}: not {K} samples per problem"
    return merged


write("math_fullkv_8b.jsonl", merge("fullkv", "math_fullkv_8b.jsonl"))
rkv = rows(grid / "math_rkv_b512_8b.jsonl")
write("math_rkv_b512_8b.jsonl", rkv)
write("math_avokv_b512_8b.jsonl", merge("avokv_b512"))

e2 = []
for f in sorted(e2dir.glob("math_e2_rkv_b512_cap_*_8b.jsonl")):
    e2 += rows(f)
grid_out = {(r["unique_id"], r["candidate_idx"]): r for r in rkv}
same = sum(grid_out[(r["unique_id"], r["candidate_idx"])]["output"] == r["output"] for r in e2)
tok = sum(grid_out[(r["unique_id"], r["candidate_idx"])]["output_tokens"] == r["output_tokens"] for r in e2)
print(f"E2 natural == grid R-KV: output {same}/{len(e2)}, output_tokens {tok}/{len(e2)}")

forced = []
for r in e2:
    r = dict(r)
    if not r["finished"]:
        r["natural_output"], r["output"] = r["output"], r["forced_output"]
    forced.append(r)
unf = [r for r in e2 if not r["finished"]]
print(f"E2: {len(unf)} unfinished of {len(e2)}, box closed in {sum(bool(r['forced_closed']) for r in unf)}")
write("math_e2nat_rkv_b512_8b.jsonl", e2)
write("math_e2forced_rkv_b512_8b.jsonl", forced)
