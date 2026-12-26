"""Gate for P1, SR-KV-P (persistent noise): read the GPU smoke and write <smoke-dir>/PASS only if every check passes.

    python3 ../../tools/check_persist_smoke.py ../../our_results/p1_smoke ../../our_results/grid_k4

The smoke runs test problems 0, 2 and 18 at K = 4, per-problem seeds, twice with --srkv_persist:
  p1_smoke_t0  tau = beta = 0, rounds 1 (grid rkv_b512's path)  -> must be byte-identical to grid rkv_b512 (rule 1)
  p1_smoke     the frozen SR-KV cell (tau 0.25, beta 1, centred, 4 rounds) + persistent noise
Checks:
  1. both files have 3 problems x 4 rows;
  2. p1_smoke_t0 == grid rkv_b512, output and output_tokens, every row;
  3. p1_smoke's dup file: persistent draws were reused (persist_reuse > 0), started fresh once per layer per
     problem (persist_fresh a multiple of 32, at least 32), and never hit a cache mismatch (persist_mismatch == 0);
  4. p1_smoke is not a no-op: at least one row differs from grid srkv_t025_b1c (the frozen SR-KV);
  5. pairing: every p1_smoke row shares a prefix with grid rkv_b512's row (same seed, identical until the first
     compression), at least 200 characters wherever both outputs are longer than 1000.
The queue's P1 test jobs start with `[ -f .../p1_smoke/PASS ] &&`, so a failure skips them.
"""
import glob
import json
import os
import sys
from collections import defaultdict

smoke_dir, grid_dir = sys.argv[1], sys.argv[2]
fails = []


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        fails.append(name)


def load(path):
    return {(r["unique_id"], r["candidate_idx"]): r for r in map(json.loads, open(path))}


t0 = load(os.path.join(smoke_dir, "math_p1_smoke_t0_8b.jsonl"))
p1 = load(os.path.join(smoke_dir, "math_p1_smoke_8b.jsonl"))
rkv = load(os.path.join(grid_dir, "math_rkv_b512_8b.jsonl"))
srkv = {}
for f in glob.glob(os.path.join(grid_dir, "math_srkv_t025_b1c_*_8b.jsonl")):
    srkv.update(load(f))

for name, rows in (("p1_smoke_t0", t0), ("p1_smoke", p1)):
    probs = defaultdict(int)
    for uid, _ in rows:
        probs[uid] += 1
    check(f"{name}: 3 problems x 4 rows (got {len(probs)} problems, {len(rows)} rows)",
          len(probs) == 3 and all(n == 4 for n in probs.values()))

same = all(rkv[k]["output"] == r["output"] and rkv[k]["output_tokens"] == r["output_tokens"] for k, r in t0.items())
check("p1_smoke_t0 (tau 0, persist on) byte-identical to grid rkv_b512, all rows", same)

dup = json.load(open(os.path.join(smoke_dir, "dup_p1_smoke.json")))
fresh, reuse, mism = dup.get("persist_fresh", 0), dup.get("persist_reuse", 0), dup.get("persist_mismatch", -1)
print(f"      persist_fresh {fresh}, persist_reuse {reuse}, persist_mismatch {mism}, compressions {dup.get('events')}")
check("persistent draws reused across compressions", reuse > 0)
check("fresh draws once per layer per problem (multiple of 32, >= 32)", fresh >= 32 and fresh % 32 == 0)
check("no cache mismatch inside a problem", mism == 0)
check("fresh + reuse == compressions recorded", fresh + reuse == dup.get("events"))

differs = sum(srkv[k]["output"] != r["output"] for k, r in p1.items())
check(f"SR-KV-P differs from frozen SR-KV in at least one row ({differs}/12)", differs >= 1)

for k, r in sorted(p1.items()):
    g = rkv[k]
    common = len(os.path.commonprefix([g["output"], r["output"]]))
    need = 200 if min(len(g["output"]), len(r["output"])) > 1000 else 0
    print(f"      {k[0]} row {k[1]}: tokens R-KV {g['output_tokens']}, SR-KV {srkv[k]['output_tokens']}, "
          f"SR-KV-P {r['output_tokens']}; prefix shared with R-KV {common} chars")
    check(f"{k[0]} row {k[1]}: shares >= {need} chars with R-KV (paired seeds)", common >= need)

ok = not fails
if ok:
    open(os.path.join(smoke_dir, "PASS"), "w").write("all SR-KV-P smoke checks passed\n")
print(f"\n{'ALL PASS -> wrote PASS' if ok else f'{len(fails)} FAILED (no PASS file; P1 test jobs will skip)'}")
sys.exit(0 if ok else 1)
