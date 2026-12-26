"""Gate for rule E (Session 34), R-KV + keep the prompt on Qwen-7B: read the GPU smoke and write <smoke-dir>/PASS only
if every check passes. A failure only skips the kp_b512 test jobs (they start with `[ -f .../kp_smoke/PASS ] &&`);
it does not pause the queue, so the FullKV re-runs after them still go.

    python3 ../../tools/check_keep_prompt_smoke.py ../../our_results/kp_smoke ../../our_results/qwen7b

The smoke runs test problems 0, 2 and 18 (tools/e2_ids/gate_smoke.txt) at K = 4, per-problem seeds, budget 512, twice:
  kp_smoke_off  the grid R-KV path (srkv at tau = beta = 0, rounds 1) on the newly deployed code
  kp_smoke      the same plus --srkv_keep_prompt
Reference: Qwen rkv_b512 chunk 0 (math_rkv_b512_0_q7b.jsonl), which holds problems 0, 2 and 18 with the same seeds.
Checks:
  1. both runs have 3 problems x 4 rows, every output non-empty;
  2. kp_smoke_off == rkv_b512, output and output_tokens, every row (the deploy did not move the R-KV path);
  3. dup_kp_smoke.json: the prompt was pinned (kp_events > 0) and never lost (kp_missing == 0), with a plausible
     prompt length (kp_pinned / kp_events between 30 and 504); dup_kp_smoke_off.json has no kp keys;
  4. the arm is not a no-op: at least one kp_smoke row differs from rkv_b512;
  5. pairing: every kp_smoke row shares >= 200 characters with its rkv_b512 row wherever both are longer than 1000
     (same seed, identical until the first compression);
  6. answers are extracted: >= 6 of kp_smoke's 12 rows contain "\\boxed".
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

d, ref_dir = Path(sys.argv[1]), Path(sys.argv[2])
fails = []


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        fails.append(name)


def load(path, want=None):
    if not path.exists():
        check(f"{path.name} exists", False)
        return {}
    rows = {(r["unique_id"], r["candidate_idx"]): r for r in map(json.loads, open(path))}
    return {k: r for k, r in rows.items() if want is None or k[0] in want}


off, kp = load(d / "math_kp_smoke_off_q7b.jsonl"), load(d / "math_kp_smoke_q7b.jsonl")
for name, rows in (("kp_smoke_off", off), ("kp_smoke", kp)):
    probs = defaultdict(int)
    for uid, _ in rows:
        probs[uid] += 1
    check(f"{name}: 3 problems x 4 rows (got {len(probs)} problems, {len(rows)} rows)",
          len(probs) == 3 and all(n == 4 for n in probs.values()))
    check(f"{name}: every output non-empty", bool(rows) and all(r["output"].strip() for r in rows.values()))
ref = load(ref_dir / "math_rkv_b512_0_q7b.jsonl", {u for u, _ in kp} | {u for u, _ in off})

check("kp_smoke_off byte-identical to Qwen rkv_b512 (output and output_tokens), all rows",
      bool(off) and off.keys() <= ref.keys() and
      all(ref[k]["output"] == r["output"] and ref[k]["output_tokens"] == r["output_tokens"] for k, r in off.items()))

dup = json.load(open(d / "dup_kp_smoke.json")) if (d / "dup_kp_smoke.json").exists() else {}
ev, pinned, missing = dup.get("kp_events", 0), dup.get("kp_pinned", 0), dup.get("kp_missing", -1)
print(f"      kp_events {ev}, kp_pinned {pinned}, kp_missing {missing}, compressions recorded {dup.get('events')}")
check("the prompt was pinned at every compression (kp_events > 0 and == compressions recorded)",
      ev > 0 and ev == dup.get("events"))
check("no prompt key was ever evicted (kp_missing == 0)", missing == 0)
check(f"plausible prompt length ({pinned / max(ev, 1):.0f} tokens pinned per compression)", 30 <= pinned / max(ev, 1) <= 504)
dup_off = json.load(open(d / "dup_kp_smoke_off.json")) if (d / "dup_kp_smoke_off.json").exists() else None
check("kp_smoke_off's dup file exists and has no kp keys", dup_off is not None and not any(k.startswith("kp_") for k in dup_off))

differs = sum(ref[k]["output"] != r["output"] for k, r in kp.items() if k in ref)
check(f"keep-prompt differs from R-KV in at least one row ({differs}/12)", differs >= 1)
for k, r in sorted(kp.items()):
    if k not in ref:
        check(f"{k} in the rkv_b512 reference", False)
        continue
    g = ref[k]
    common = len(os.path.commonprefix([g["output"], r["output"]]))
    need = 200 if min(len(g["output"]), len(r["output"])) > 1000 else 0
    print(f"      {k[0]} row {k[1]}: tokens R-KV {g['output_tokens']}, keep-prompt {r['output_tokens']}; "
          f"prefix shared {common} chars")
    check(f"{k[0]} row {k[1]}: shares >= {need} chars with R-KV (paired seeds)", common >= need)
boxed = sum("\\boxed" in r["output"] for r in kp.values())
check(f"kp_smoke rows with \\boxed: {boxed}/12 (need >= 6)", boxed >= 6)

ok = not fails
if ok:
    (d / "PASS").write_text("all keep-prompt smoke checks passed\n")
print(f"\n{'ALL PASS -> wrote PASS' if ok else f'{len(fails)} FAILED -> no PASS; the kp_b512 jobs will be skipped'}")
sys.exit(0 if ok else 1)
