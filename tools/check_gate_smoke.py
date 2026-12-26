"""Gate for V2 (spiral-gated budget): read the GPU smoke and write <smoke-dir>/PASS only if every check passes.

    python3 ../../tools/check_gate_smoke.py ../../our_results/gate_smoke ../../our_results/grid_k4/math_rkv_b512_8b.jsonl

The smoke runs test problems 0, 2 and 18 at K = 4 with --gate_budget 1024 --gate_wait_thresh 10, on the same path as
grid_k4's rkv_b512 (srkv at tau = beta = 0, per-problem seeds). Checks:
  1. every problem has 4 rows, and gate_first is set on all its rows or on none;
  2. a problem where the gate never fired is byte-identical to grid rkv_b512 (output and output_tokens);
  3. at least one problem never fired and at least one fired (problem 18 spirals early under R-KV);
  4. on a fired problem, each row matches its grid row up to the firing point (the common prefix covers at least 90%
     of the characters the grid row had produced by gate_first tokens), and at least one row differs afterwards.
The queue's V2 test jobs start with `[ -f .../gate_smoke/PASS ] &&`, so a failure skips V2 without pausing V1.
"""
import json
import os
import sys
from collections import defaultdict

smoke_dir, grid_file = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(os.path.join(smoke_dir, "math_gate_smoke_8b.jsonl"))]
grid = {(r["unique_id"], r["candidate_idx"]): r for r in map(json.loads, open(grid_file))}
fails = []


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        fails.append(name)


by = defaultdict(list)
for r in rows:
    by[r["unique_id"]].append(r)
check(f"3 problems x 4 rows (got {len(by)} problems, {len(rows)} rows)", len(by) == 3 and len(rows) == 12)
fired, quiet = [], []
for uid, rs in by.items():
    firsts = {r.get("gate_first") for r in rs}
    check(f"{uid}: gate_first shared by its rows ({firsts})", len(firsts) == 1 and "gate_first" in rs[0])
    (fired if rs[0].get("gate_first") is not None else quiet).append(uid)
check(f"at least one problem never fired ({quiet}) and one fired ({fired})", quiet and fired)

for uid in quiet:
    same = all(grid[(uid, r["candidate_idx"])]["output"] == r["output"]
               and grid[(uid, r["candidate_idx"])]["output_tokens"] == r["output_tokens"] for r in by[uid])
    check(f"{uid}: gate never fired, rows byte-identical to grid rkv_b512", same)

for uid in fired:
    g0 = by[uid][0]["gate_first"]
    differs = 0
    for r in by[uid]:
        gr = grid[(uid, r["candidate_idx"])]
        need = int(0.9 * g0 * len(gr["output"]) / max(1, gr["output_tokens"]))
        common = len(os.path.commonprefix([gr["output"], r["output"]]))
        differs += gr["output"] != r["output"]
        check(f"{uid} row {r['candidate_idx']}: fired at {g0} tok; common prefix {common} chars >= {need}", common >= need)
        print(f"      tokens grid {gr['output_tokens']} -> gated {r['output_tokens']}, "
              f"peak mem {gr['peak_mem_gb']} -> {r['peak_mem_gb']} GB")
    check(f"{uid}: at least one row differs from grid after firing ({differs}/4)", differs >= 1)

ok = not fails
if ok:
    open(os.path.join(smoke_dir, "PASS"), "w").write("all gate smoke checks passed\n")
print(f"\n{'ALL PASS -> wrote PASS' if ok else f'{len(fails)} FAILED (no PASS file; V2 test jobs will skip)'}")
sys.exit(0 if ok else 1)
