"""Gate for the sliding-window baseline (Session 24; criticism D6 of kv-compression-review.docx): read the GPU smoke and
write <smoke-dir>/PASS only if every check passes. Run from R-KV/HuggingFace (the queue's cwd), .venv-gpu active:

    python3 ../../tools/check_window_smoke.py ../../our_results/win_smoke ../../our_results/grid_k4

The arm is run_math.py --method streamingllm (rkv/compression/streamingllm.py, upstream code, never run in this project
before): at every 128-step trigger, a cache that has reached the 512 budget keeps its first 4 tokens (sinks) plus the
last 508. This uses the same trigger and memory as R-KV b512, and the problem statement is NOT protected.
The smoke runs test problems 0, 2 and 18 at K = 4 with per-problem seeds. Checks:
  1. 3 problems x 4 rows;
  2. CPU unit check of StreamingLLM.update_kv: below budget it changes nothing; at 640 it keeps positions 0-3 and 132-639;
  3. pairing: each row matches grid rkv_b512 byte for byte if that row never reached the budget (prefill + output < 512).
     Otherwise it shares at least 200 characters with it (same seed, identical until the first compression) wherever
     both outputs are longer than 1000;
  4. not a no-op: at least one row differs from grid rkv_b512;
  5. equal memory: peak_mem_gb at most R-KV's peak on the same rows + 0.5 GB.
Rows are matched on (unique_id, candidate_idx); sample_idx is the problem's position in the run, not the sample.
The queue's window_b512_* jobs start with `[ -f .../win_smoke/PASS ] &&`, so a failure skips them (nothing else pauses).
"""
import importlib.util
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


win = load(os.path.join(smoke_dir, "math_win_smoke_8b.jsonl"))
rkv = load(os.path.join(grid_dir, "math_rkv_b512_8b.jsonl"))

probs = defaultdict(int)
for uid, _ in win:
    probs[uid] += 1
check(f"win_smoke: 3 problems x 4 rows (got {len(probs)} problems, {len(win)} rows)",
      len(probs) == 3 and all(n == 4 for n in probs.values()))

import torch  # noqa: E402
spec = importlib.util.spec_from_file_location("streamingllm", "rkv/compression/streamingllm.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sl = mod.StreamingLLM(budget=512, first_tokens=4)
pos = lambda n: torch.arange(n, dtype=torch.float32).view(1, 1, n, 1).expand(1, 8, n, 2).contiguous()
k, v = sl.update_kv(pos(511), None, pos(511))
check("StreamingLLM: below budget (511) unchanged", torch.equal(k, pos(511)) and torch.equal(v, pos(511)))
k, v = sl.update_kv(pos(640), None, pos(640))
want = torch.cat([torch.arange(4), torch.arange(132, 640)]).float()
check("StreamingLLM: at 640 keeps 0-3 + 132-639 (512 slots), keys and values alike",
      k.shape[2] == 512 and torch.equal(k[0, 0, :, 0], want) and torch.equal(v[0, 3, :, 1], want))

for key, r in sorted(win.items()):
    g = rkv[key]
    common = len(os.path.commonprefix([g["output"], r["output"]]))
    never = g["prefill_tokens"] + g["output_tokens"] < 512
    print(f"      {key[0]} row {key[1]}: tokens R-KV {g['output_tokens']}, window {r['output_tokens']}; "
          f"prefix shared {common} chars{' (R-KV never compressed)' if never else ''}")
    if never:
        check(f"{key[0]} row {key[1]}: identical to R-KV (no compression in either)", g["output"] == r["output"])
    else:
        need = 200 if min(len(g["output"]), len(r["output"])) > 1000 else 0
        check(f"{key[0]} row {key[1]}: shares >= {need} chars with R-KV (paired seeds)", common >= need)

differs = sum(rkv[key]["output"] != r["output"] for key, r in win.items())
check(f"window differs from R-KV in at least one row ({differs}/12)", differs >= 1)

pw, pr = max(r["peak_mem_gb"] for r in win.values()), max(rkv[key]["peak_mem_gb"] for key in win)
check(f"peak memory {pw:.2f} GB <= R-KV's {pr:.2f} + 0.5 GB", pw <= pr + 0.5)

ok = not fails
if ok:
    open(os.path.join(smoke_dir, "PASS"), "w").write("all sliding-window smoke checks passed\n")
print(f"\n{'ALL PASS -> wrote PASS' if ok else f'{len(fails)} FAILED (no PASS file; window_b512 jobs will skip)'}")
sys.exit(0 if ok else 1)
