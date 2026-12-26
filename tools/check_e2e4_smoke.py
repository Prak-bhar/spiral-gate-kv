"""Gate for the E2/E4 GPU smoke (Session 16). Run from R-KV/HuggingFace after the smoke jobs; exit 1 on any failure,
so the queue line `python3 ../../tools/check_e2e4_smoke.py || touch ~/gpu_queue/PAUSE` stops the queue before
anything else runs on the new run_math.py.

  def_s        default path (srkv tau = beta = 0, K = 4, PERSEED, problems 0-2) == grid_k4 rkv_b512 rows 0-11
  def_full_s   default path, FullKV, problem 0 == grid_k4 fullkv rows 0-3
  e4_s         --no_counter_reset == proto_smoke s3_rkv_k4 (run on 10-29, before the counter fix), all 12 rows;
               its problem 0 == grid (first problem of a process), problems 1-2 differ from grid in >= 1 row
  e2_2048_s    --force_answer, cap 2048: finished rows == grid; unfinished rows are a prefix of the grid row and
               carry a forced answer; problem 1 is unfinished in all 4 rows
  e2_p9_s      --force_answer at the real 16k cap on problem 9 (all 4 grid samples capped): natural rows == grid,
               4 forced answers
  e2_full2048_s FullKV, --force_answer, cap 2048: same checks as e2_2048_s against grid_k4 fullkv
"""
import json
import sys
from pathlib import Path

R = Path("../../our_results")
S = R / "e2e4_smoke"
SUFFIX = "\n</think>\n\nFinal answer: \\boxed{"
ok_all = True


def rows(p):
    return [json.loads(l) for l in open(p)]


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def by_problem(rs):
    out = {}
    for r in rs:
        out.setdefault(r["unique_id"], []).append(r)
    return out


grid = by_problem(rows(R / "grid_k4/math_rkv_b512_8b.jsonl"))
gfull = by_problem(rows(R / "grid_k4/math_fullkv_8b.jsonl"))


def same_as(tag, ref, name):
    try:
        got = by_problem(rows(S / f"math_{tag}_8b.jsonl"))
    except FileNotFoundError:
        return check(name, False, "missing file")
    bad = [(u, i) for u, rs in got.items() for i, r in enumerate(rs) if r["output"] != ref[u][i]["output"]]
    n = sum(len(v) for v in got.values())
    check(name, not bad and n > 0, f"{n - len(bad)}/{n} rows identical")
    return got


def forced_run(tag, ref, name, must_force_index=()):
    try:
        got = rows(S / f"math_{tag}_8b.jsonl")
    except FileNotFoundError:
        return check(name, False, "missing file")
    seen, fin_ok, pre_ok, forced_ok, n_forced = {}, True, True, True, 0
    for r in got:
        i = seen.get(r["unique_id"], 0)
        seen[r["unique_id"]] = i + 1
        g = ref[r["unique_id"]][i]["output"]
        if r["finished"]:
            fin_ok &= r["output"] == g and r["forced_output"] is None
        else:
            n_forced += 1
            pre_ok &= g.startswith(r["output"][:-10])
            fo = r["forced_output"] or ""
            forced_ok &= fo.startswith(SUFFIX) and r["forced_tokens"] > 0
            print(f"      {r['unique_id']} sample {i}: forced {fo[len(SUFFIX) - 7:]!r} closed={r['forced_closed']}"
                  f"  (reference answer {r['answer']!r})")
    for k in must_force_index:  # index within this run (FROM = 0)
        if not all(not r["finished"] for r in got if r["index"] == k):
            forced_ok = False
    check(name + ": finished rows == grid", fin_ok)
    check(name + ": unfinished rows are a prefix of the grid row", pre_ok)
    check(name + f": every unfinished row has a forced answer ({n_forced})", forced_ok and n_forced > 0)


same_as("def_s", grid, "def_s: default path == grid rkv_b512 rows 0-11")
same_as("def_full_s", gfull, "def_full_s: default FullKV path == grid fullkv rows 0-3")

s3 = by_problem(rows(R / "proto_smoke/math_s3_rkv_k4_8b.jsonl"))
e4 = same_as("e4_s", s3, "e4_s: --no_counter_reset == pre-fix proto_smoke s3_rkv_k4")
if isinstance(e4, dict):
    ids = list(e4)
    p0 = all(r["output"] == g["output"] for r, g in zip(e4[ids[0]], grid[ids[0]]))
    later = any(r["output"] != g["output"] for u in ids[1:] for r, g in zip(e4[u], grid[u]))
    check("e4_s: problem 0 == grid, problems 1-2 differ from grid (coupling back)", p0 and later)

forced_run("e2_2048_s", grid, "e2_2048_s", must_force_index=[1])
forced_run("e2_p9_s", grid, "e2_p9_s")
try:
    p9 = rows(S / "math_e2_p9_s_8b.jsonl")
    check("e2_p9_s: all 4 samples capped and forced", len(p9) == 4 and all(not r["finished"] for r in p9))
    check("e2_p9_s: natural rows == grid exactly (same 16k cap)",
          all(r["output"] == grid[r["unique_id"]][i]["output"] for i, r in enumerate(p9)))
except FileNotFoundError:
    check("e2_p9_s: all 4 samples capped and forced", False, "missing file")
forced_run("e2_full2048_s", gfull, "e2_full2048_s")

print("ALL PASS" if ok_all else "SOME CHECKS FAILED: queue paused")
sys.exit(0 if ok_all else 1)
