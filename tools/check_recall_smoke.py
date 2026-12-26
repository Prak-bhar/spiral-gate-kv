"""Gate for RecallKV (rkv/compression/recall_kv.py): read the GPU smoke and write <smoke-dir>/PASS only if every check
passes.

    python3 ../../tools/check_recall_smoke.py ../../our_results/recall_smoke ../../our_results/grid_k4

The smoke runs test problems 0, 2 and 18 (tools/e2_ids/gate_smoke.txt) on Llama-8B at K = 4, per-problem seeds, budget
512, twice with --method recallkv:
  rcl_smoke_r0    recall_slots 0                 -> must be byte-identical to grid rkv_b512 (R = 0 is R1KV)
  rcl_smoke_r128  recall_slots 128, block 16     -> the arm the pilot and the test would run
Checks:
  1. both files have 3 problems x 4 rows;
  2. rcl_smoke_r0 == grid rkv_b512, output and output_tokens, every row;
  3. rcl_smoke_r128's stats file (dup_rcl_smoke_r128.json, written by recall_kv.py at exit): recall fired
     (compressions > 0, recalled == 128 x 8 KV heads x K per compression), and every new problem reset the store
     once per layer (resets a multiple of 32);
  4. rcl_smoke_r128 is not a no-op: at least one row differs from grid rkv_b512;
  5. pairing: every rcl_smoke_r128 row shares a prefix with grid rkv_b512's row (same seed, identical until the first
     compression that recalls), at least 200 characters wherever both outputs are longer than 1000.
Also printed, not gated: generation seconds and peak GPU memory against rkv_b512 on the same rows (the store sits on
the GPU unless --recall_offload).
The queue's RecallKV pilot jobs start with `[ -f .../recall_smoke/PASS ] &&`, so a failure skips them.
"""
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


r0 = load(os.path.join(smoke_dir, "math_rcl_smoke_r0_8b.jsonl"))
r128 = load(os.path.join(smoke_dir, "math_rcl_smoke_r128_8b.jsonl"))
rkv = load(os.path.join(grid_dir, "math_rkv_b512_8b.jsonl"))

for name, rows in (("rcl_smoke_r0", r0), ("rcl_smoke_r128", r128)):
    probs = defaultdict(int)
    for uid, _ in rows:
        probs[uid] += 1
    check(f"{name}: 3 problems x 4 rows (got {len(probs)} problems, {len(rows)} rows)",
          len(probs) == 3 and all(n == 4 for n in probs.values()))

check("rcl_smoke_r0 (recall_slots 0) byte-identical to grid rkv_b512, all rows",
      all(k in rkv and rkv[k]["output"] == r["output"] and rkv[k]["output_tokens"] == r["output_tokens"]
          for k, r in r0.items()))

st = json.load(open(os.path.join(smoke_dir, "dup_rcl_smoke_r128.json")))
comp, rec, resets = st.get("compressions", 0), st.get("recalled", 0), st.get("resets", -1)
print(f"      compressions {comp}, recalled {rec}, resets {resets}, store_max {st.get('store_max')}, "
      f"mean recalled age {st.get('mean_recalled_age', 0):.0f} tokens")
check("recall fired, 128 slots x 8 KV heads x 4 rows per compression", comp > 0 and rec == comp * 128 * 8 * 4)
check("store reset once per layer per new problem (multiple of 32)", resets >= 0 and resets % 32 == 0)

check("rcl_smoke_r128 is not a no-op (some row differs from rkv_b512)",
      any(rkv[k]["output"] != r["output"] for k, r in r128.items() if k in rkv))


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


short = [(k, common_prefix(rkv[k]["output"], r["output"])) for k, r in r128.items()
         if k in rkv and min(len(rkv[k]["output"]), len(r["output"])) > 1000]
print("      shared prefix (chars): " + ", ".join(str(n) for _, n in short))
check("pairing: shared prefix >= 200 chars with rkv_b512 wherever both outputs > 1000 chars",
      all(n >= 200 for _, n in short))

for name, rows in (("rcl_smoke_r0", r0), ("rcl_smoke_r128", r128)):
    ks = [k for k in rows if k in rkv]
    sec = sum(rows[k]["gen_seconds"] for k in ks) / max(1, sum(rkv[k]["gen_seconds"] for k in ks))
    tok = sum(rows[k]["output_tokens"] for k in ks) / max(1, sum(rkv[k]["output_tokens"] for k in ks))
    mem = max(rows[k]["peak_mem_gb"] for k in ks), max(rkv[k]["peak_mem_gb"] for k in ks)
    print(f"      {name}: gen seconds x{sec:.2f} of rkv_b512, output tokens x{tok:.2f}, "
          f"peak GPU {mem[0]:.2f} GB vs {mem[1]:.2f} GB")

if fails:
    print(f"\n{len(fails)} check(s) failed; no PASS written")
    sys.exit(1)
open(os.path.join(smoke_dir, "PASS"), "w").write("ok\n")
print(f"\nall checks passed; wrote {os.path.join(smoke_dir, 'PASS')}")
