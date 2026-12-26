"""Gate for P2 (layer budgets, ReasonAlloc's layer tier): read the GPU smoke and write <smoke-dir>/PASS only if all pass.

    python3 ../../tools/check_alloc_smoke.py ../../our_results/p2_smoke ../../our_results/p2_alloc/layer_budgets_b512.json \
        ../../our_results/grid_k4 ../../our_results/p1_smoke

Runs (test problems 0, 2, 18, K = 4, per-problem seeds, both with --layer_budgets):
  rkv_alloc_smoke    tau = beta = 0, rounds 1 (grid rkv_b512's path)            -> the R-KV + allocation control
  srkvp_alloc_smoke  SR-KV-P (frozen cell + --srkv_persist)                     -> P2
Checks:
  1. the budgets file: 32 layers, sum 16384 (equal memory), within [128, 1024], and NOT uniform (max - min >= 32;
     otherwise P2 would just repeat P1 and R-KV, so it is skipped);
  2. both runs: 3 problems x 4 rows;
  3. the allocation took effect: each run differs from its uniform-budget twin (grid rkv_b512 / p1_smoke) in >= 1 row;
  4. equal memory: mean peak memory within 10% of grid rkv_b512 on the same rows;
  5. SR-KV-P bookkeeping under per-layer budgets: persist_mismatch == 0, 32 <= fresh <= 96 (one per layer per
     problem at most; short problems compress only in low-budget layers), fresh + reuse == compressions.
The queue's P2 test jobs start with `[ -f .../p2_smoke/PASS ] &&`.
"""
import json
import os
import sys
from collections import defaultdict

smoke_dir, budgets_file, grid_dir, p1_dir = sys.argv[1:5]
fails = []


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        fails.append(name)


def load(path):
    return {(r["unique_id"], r["candidate_idx"]): r for r in map(json.loads, open(path))}


bud = json.load(open(budgets_file))["budgets"]
print(f"      budgets: {bud}")
check(f"budgets: 32 layers, sum {sum(bud)} == 16384, range [{min(bud)}, {max(bud)}] within [128, 1024]",
      len(bud) == 32 and sum(bud) == 16384 and min(bud) >= 128 and max(bud) <= 1024)
check(f"budgets not uniform (max - min = {max(bud) - min(bud)} >= 32)", max(bud) - min(bud) >= 32)

rkv = load(os.path.join(grid_dir, "math_rkv_b512_8b.jsonl"))
p1 = load(os.path.join(p1_dir, "math_p1_smoke_8b.jsonl"))
runs = {"rkv_alloc_smoke": rkv, "srkvp_alloc_smoke": p1}
for tag, twin in runs.items():
    rows = load(os.path.join(smoke_dir, f"math_{tag}_8b.jsonl"))
    probs = defaultdict(int)
    for uid, _ in rows:
        probs[uid] += 1
    check(f"{tag}: 3 problems x 4 rows ({len(probs)} problems, {len(rows)} rows)",
          len(probs) == 3 and all(n == 4 for n in probs.values()))
    differs = sum(twin[k]["output"] != r["output"] for k, r in rows.items())
    check(f"{tag}: differs from its uniform-budget twin in >= 1 row ({differs}/12)", differs >= 1)
    mem = sum(r["peak_mem_gb"] for r in rows.values()) / len(rows)
    ref = sum(rkv[k]["peak_mem_gb"] for k in rows) / len(rows)
    check(f"{tag}: mean peak memory {mem:.2f} GB within 10% of rkv_b512 {ref:.2f} GB", abs(mem - ref) <= 0.1 * ref)
    for k, r in sorted(rows.items()):
        print(f"      {k[0]} row {k[1]}: tokens twin {twin[k]['output_tokens']} -> alloc {r['output_tokens']}")

dup = json.load(open(os.path.join(smoke_dir, "dup_srkvp_alloc_smoke.json")))
fresh, reuse, mism = dup.get("persist_fresh", 0), dup.get("persist_reuse", 0), dup.get("persist_mismatch", -1)
print(f"      persist_fresh {fresh}, persist_reuse {reuse}, persist_mismatch {mism}, compressions {dup.get('events')}")
# a short problem may compress only in its low-budget layers, so fresh is at most one per layer per problem
check("SR-KV-P + alloc: no cache mismatch, 32 <= fresh <= 96, fresh + reuse == compressions",
      mism == 0 and 32 <= fresh <= 96 and fresh + reuse == dup.get("events"))

ok = not fails
if ok:
    open(os.path.join(smoke_dir, "PASS"), "w").write("all P2 allocation smoke checks passed\n")
print(f"\n{'ALL PASS -> wrote PASS' if ok else f'{len(fails)} FAILED (no PASS file; P2 test jobs will skip)'}")
sys.exit(0 if ok else 1)
