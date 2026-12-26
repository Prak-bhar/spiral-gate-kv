"""Session 30 gate for the second model (DeepSeek-R1-Distill-Qwen-7B): read the GPU smoke and write <smoke-dir>/PASS
only if every check passes; on any failure, touch ~/gpu_queue/PAUSE so the queue stops before the Qwen arms.

    python3 ../../tools/check_qwen_smoke.py ../../our_results/qwen7b_smoke

The smoke runs test problems 0, 2 and 18 (tools/e2_ids/gate_smoke.txt) at K = 4, per-problem seeds, budget 512, three ways:
  q_rkv    METHOD=rkv, upstream R-KV (R1KV) on the patched Qwen2 attention
  q_grid   the grid path (srkv at tau = beta = 0, rounds 1), which every R-KV arm of the grid uses
  q_gate   q_grid plus V2's gate (--gate_budget 1024 --gate_wait_thresh 10 --gate_window 1024 --gate_warmup 1024 --gate_every 64)
Checks:
  1. each run has 3 problems x 4 rows, every output non-empty;
  2. q_grid == q_rkv byte for byte (output and output_tokens), as on Llama: the grid path is R-KV exactly;
  3. q_gate: gate_first is shared by a problem's rows; a problem where it never fired is byte-identical to q_grid; on a
     fired problem every row matches q_grid up to the firing point (common prefix >= 90% of the characters q_grid had
     produced by gate_first tokens). At least one problem must never fire. If none fires, the raise itself is not
     exercised on Qwen: reported as WARN (the compressor class and the budget switch are the Llama ones);
  4. answers are extracted at all: >= 6 of q_rkv's 12 rows contain "\\boxed".
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1]); fails = []


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        fails.append(name)


def load(tag):
    f = d / f"math_{tag}_q7b.jsonl"
    if not f.exists():
        check(f"{f.name} exists", False)
        return {}
    rows = [json.loads(l) for l in open(f)]
    by = defaultdict(list)
    for r in rows:
        by[r["unique_id"]].append(r)
    check(f"{tag}: 3 problems x 4 rows (got {len(by)} problems, {len(rows)} rows)", len(by) == 3 and len(rows) == 12)
    check(f"{tag}: every output non-empty", all(r["output"].strip() for r in rows))
    return {(r["unique_id"], r["candidate_idx"]): r for r in rows}


rkv, grid, gate = load("q_rkv"), load("q_grid"), load("q_gate")
if rkv and grid:
    same = rkv.keys() == grid.keys() and all(rkv[k]["output"] == grid[k]["output"] and
                                             rkv[k]["output_tokens"] == grid[k]["output_tokens"] for k in rkv)
    check("grid path (srkv tau=beta=0) byte-identical to upstream R-KV on Qwen", same)
    boxed = sum("\\boxed" in r["output"] for r in rkv.values())
    check(f"q_rkv rows with \\boxed: {boxed}/12 (need >= 6)", boxed >= 6)
    for k, r in sorted(rkv.items()):
        print(f"      {k[0]} #{k[1]}: {r['output_tokens']} tokens, peak {r['peak_mem_gb']} GB, answer {r['output'][-60:]!r}")
if gate and grid:
    by = defaultdict(list)
    for (u, _), r in gate.items():
        by[u].append(r)
    fired, quiet = [], []
    for u, rs in by.items():
        firsts = {r.get("gate_first") for r in rs}
        check(f"{u}: gate_first shared by its rows ({firsts})", len(firsts) == 1 and "gate_first" in rs[0])
        (fired if rs[0].get("gate_first") is not None else quiet).append(u)
    check(f"at least one problem never fired ({quiet})", bool(quiet))
    for u in quiet:
        check(f"{u}: gate never fired, rows byte-identical to q_grid",
              all(grid[(u, r["candidate_idx"])]["output"] == r["output"] for r in by[u]))
    for u in fired:
        g0 = by[u][0]["gate_first"]
        for r in by[u]:
            gr = grid[(u, r["candidate_idx"])]
            need = int(0.9 * g0 * len(gr["output"]) / max(1, gr["output_tokens"]))
            common = len(os.path.commonprefix([gr["output"], r["output"]]))
            check(f"{u} row {r['candidate_idx']}: fired at {g0} tok; common prefix {common} chars >= {need}", common >= need)
    if not fired:
        print("WARN  the gate fired on none of the 3 problems: the budget raise is not exercised on Qwen by this smoke")

ok = not fails
if ok:
    (d / "PASS").write_text("all Qwen-7B smoke checks passed\n")
else:
    Path.home().joinpath("gpu_queue", "PAUSE").touch()
print(f"\n{'ALL PASS -> wrote PASS' if ok else f'{len(fails)} FAILED -> no PASS, touched ~/gpu_queue/PAUSE'}")
sys.exit(0 if ok else 1)
