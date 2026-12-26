"""Gate for V2-Q (spiral gate + simulated 4-bit KV, Session 25): read the GPU smoke and write <smoke-dir>/PASS only if
every hard check passes.

    python3 ../../tools/check_v2q_smoke.py ../../our_results/v2q_smoke \
        ../../our_results/gate_smoke/math_gate_smoke_8b.jsonl ../../our_results/grid_k4/math_fullkv_8b.jsonl

Two smoke runs on test problems 0, 2 and 18 (K = 4, per-problem seeds, srkv path at tau = beta = 0 = R-KV):
  v2q_off_smoke  V2 exactly as run in Session 19 (b512 -> 1024), quantization off, on the Session 25 code.
  v2q_smoke      V2-Q: b1984 -> 3968 with --kv_quant_bits 4 (1984 x 528 bits = 511.5 bf16 slots: V2's memory).
Hard checks:
  1. off: every row byte-identical to V2's own smoke rows (output, output_tokens, gate_first): the new hook is the
     identity when off, on the real model and GPU;
  2. on: 3 problems x 4 rows, every row says kvq_bits 4, relative MSE in [0.004, 0.02] (the 4-bit range);
  3. on: the vector count proves every cached K/V vector was quantized exactly once:
     kvq_vectors = 2 x 32 layers x 4 rows x 8 KV heads x (prompt + generated - 1);
  4. on, the two short problems (no eviction at 1984, so only quantization differs from FullKV): at least 6 of 8 rows
     give the reference answer, every row finishes, and their mean length is at most 2x FullKV's (no quantization loops).
Information only: shared prefix with FullKV on the short problems, problem 18's lengths, gate and caps, peak memory.
The queue's V2-Q jobs start with `[ -f .../v2q_smoke/PASS ] &&`, so a failure skips V2-Q without stopping R-KV b2048.
"""
import json
import os
import sys
from collections import defaultdict

smoke_dir, gate_ref, fullkv_file = sys.argv[1:4]
LAYERS, KV_HEADS, K, CAP = 32, 8, 4, 16384
SHORT = ["test/precalculus/807.json", "test/algebra/2584.json"]
fails = []


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        fails.append(name)


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = s.index("{", i), 0
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k]
    return None


def norm(a):
    if a is None:
        return None
    for t in ["\\left", "\\right", "\\!", "\\,", "$", " "]:
        a = a.replace(t, "")
    return a.replace("dfrac", "frac").rstrip(".")


off = load(os.path.join(smoke_dir, "math_v2q_off_smoke_8b.jsonl"))
on = load(os.path.join(smoke_dir, "math_v2q_smoke_8b.jsonl"))
ref = {(r["unique_id"], r["candidate_idx"]): r for r in load(gate_ref)}
full = defaultdict(dict)
for r in load(fullkv_file):
    full[r["unique_id"]][r["candidate_idx"]] = r

# 1. off == V2's own smoke rows
check(f"off: 12 rows (got {len(off)})", len(off) == 12)
same = [r for r in off if (r["unique_id"], r["candidate_idx"]) in ref
        and all(r[f] == ref[(r["unique_id"], r["candidate_idx"])][f] for f in ("output", "output_tokens", "gate_first"))]
check(f"off: rows byte-identical to V2's smoke (output, tokens, gate_first): {len(same)}/{len(off)}",
      len(off) == 12 and len(same) == 12)
check("off: no quantization fields", not any("kvq_bits" in r for r in off))

# 2-3. on
by = defaultdict(list)
for r in on:
    by[r["unique_id"]].append(r)
check(f"on: 3 problems x 4 rows (got {len(by)} problems, {len(on)} rows)", len(by) == 3 and len(on) == 12)
for uid, rs in sorted(by.items()):
    stats = {(r.get("kvq_bits"), r.get("kvq_vectors"), r.get("kvq_rel_mse")) for r in rs}
    bits, vec, mse = next(iter(stats))
    check(f"{uid}: kvq fields shared by its rows, bits 4 ({stats if len(stats) > 1 else (bits, vec, mse)})",
          len(stats) == 1 and bits == 4)
    check(f"{uid}: relative MSE {mse} in [0.004, 0.02]", mse is not None and 0.004 <= mse <= 0.02)
    P, longest = rs[0]["prefill_tokens"], max(r["output_tokens"] for r in rs)
    per = 2 * LAYERS * K * KV_HEADS
    steps = vec / per if vec else -1
    check(f"{uid}: every cached vector quantized once: {vec} / {per} = {steps} = prompt {P} + generated - 1, "
          f"generated in {{{longest}, {longest + 1}}}", vec and vec % per == 0 and steps - (P - 1) in (longest, longest + 1))
    gf = {r.get("gate_first") for r in rs}
    caps = sum(r["prefill_tokens"] + r["output_tokens"] >= CAP - 2 for r in rs)
    print(f"      {uid}: tokens {[r['output_tokens'] for r in sorted(rs, key=lambda r: r['candidate_idx'])]} "
          f"gate_first {gf} caps {caps}/4 peak {rs[0]['peak_mem_gb']} GB (simulated quantization: bf16 storage)")

# 4. the short problems: only quantization differs from FullKV
right = total = 0
lens_q, lens_f, ends = [], [], []
for uid in SHORT:
    for r in sorted(by.get(uid, []), key=lambda r: r["candidate_idx"]):
        f = full[uid].get(r["candidate_idx"])
        if f is None:
            continue
        total += 1
        got = norm(last_boxed(r["output"]))
        ok = got is not None and got in (norm(r["answer"]), norm(last_boxed(f["output"])))
        right += ok
        lens_q.append(r["output_tokens"]); lens_f.append(f["output_tokens"]); ends.append(r["prefill_tokens"] + r["output_tokens"])
        pre = next((i for i, (a, b) in enumerate(zip(r["output"], f["output"])) if a != b), min(len(r["output"]), len(f["output"])))
        print(f"      {uid} row {r['candidate_idx']}: tokens 4-bit {r['output_tokens']} FullKV {f['output_tokens']}; "
              f"prefix shared {pre} chars; answer {last_boxed(r['output'])!r} ({'ok' if ok else 'WRONG'})")
check(f"short problems: 8 rows paired with FullKV (got {total})", total == 8)
check(f"short problems: >= 6 of 8 rows give the reference answer ({right}/8)", right >= 6)
check("short problems: every row finishes (none at the length cap)", ends and all(e < CAP - 2 for e in ends))
check(f"short problems: mean length {sum(lens_q) / max(len(lens_q), 1):.0f} <= 2 x FullKV's "
      f"{sum(lens_f) / max(len(lens_f), 1):.0f}", lens_q and sum(lens_q) <= 2 * sum(lens_f))

print()
if fails:
    print(f"{len(fails)} FAILED -> no PASS written: " + "; ".join(fails))
    sys.exit(1)
open(os.path.join(smoke_dir, "PASS"), "w").write("ok\n")
print("ALL PASS -> wrote PASS")
