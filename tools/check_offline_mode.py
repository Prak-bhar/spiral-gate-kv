"""Session 24: offline-mode check. The HF_HUB_OFFLINE=1 rerun of 2 problems (R-KV + alloc, K=4, PERSEED) must equal
grid_k4/math_rkv_alloc_b512_0_8b.jsonl byte for byte (output text and token counts), matched by (unique_id, candidate_idx; sample_idx is the problem position).
Writes PASS if so; otherwise touches ~/gpu_queue/PAUSE so nothing runs on a changed setup."""
import json, os, sys
from pathlib import Path
c = Path(sys.argv[1]); ref = Path(sys.argv[2])
new = [json.loads(l) for l in open(c / "math_rkv_alloc_offchk_8b.jsonl")] if (c / "math_rkv_alloc_offchk_8b.jsonl").exists() else []
want = {r["unique_id"] for r in new}
old = {(r["unique_id"], r["candidate_idx"]): r for r in map(json.loads, open(ref)) if r["unique_id"] in want}
ok = len(new) == 8 and len(want) == 2
for r in new:
    o = old.get((r["unique_id"], r["candidate_idx"]))
    same = o is not None and all(o[k] == r[k] for k in ("output", "output_tokens", "prefill_tokens", "prompt"))
    print(f"{r['unique_id']:28} s{r["candidate_idx"]}  tokens {r['output_tokens']:5}  {'SAME' if same else 'DIFF'}")
    ok &= same
print(f"rows {len(new)} (want 8)  ->", "PASS" if ok else "FAIL")
if ok: (c / "PASS").touch()
else: Path(os.path.expanduser("~/gpu_queue/PAUSE")).touch()
