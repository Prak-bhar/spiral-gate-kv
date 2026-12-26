"""Session 24, analysis 5 of the external review (kv-compression-review.docx): memory-time accounting.

    python3 -I tools/slot_steps.py our_results/v2_full

Nominal budget is a poor cost metric: a run shorter than the budget never fills it, and a capped run holds its slots
for 16k steps. This replays each sample's KV-cache size step by step, following rkv/modeling.py: the cache grows by one
slot per generated token, and every 128 generated tokens it is cut back to the budget if it has reached it. FullKV never
cuts. For V2 (gate_b512) the budget becomes 1024 from `gate_first` (generated tokens when the gate fired, shared by the
problem's K = 4 samples).

Costs per arm, as a mean over samples or problems:
  slot-steps/sample   sum over that sample's decode steps of its cache size (memory-time when finished
                      sequences are freed, as in a continuous-batching server)
  slot-steps/batch    K x sum over the batch's steps up to its longest sample (our HF runs, where finished rows
                      keep their cache until the whole batch ends)
  peak slots          largest cache size reached
  mean budget         nominal budget averaged over all decode steps of all samples (token-weighted; 512 before the
                      gate fires, 1024 after). This reproduces the 794 used in Sessions 20-22.
Then V2 vs R-KV at equal cost: R-KV's accuracy is interpolated linearly between b512 and b1024 at V2's cost (the same
convention as the "equal mean budget" comparison in Sessions 20-22), with a paired bootstrap over problems
(10,000 resamples, seed 0; costs and accuracies are recomputed in every resample).
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1]); CAP = 16384; STEP = 128
ARMS = {"fullkv": "math_fullkv_8b", "rkv_b512": "math_rkv_b512_8b", "rkv_b1024": "math_rkv_b1024_8b",
        "v2_gate": "math_gate_b512_8b"}
BUDGET = {"fullkv": None, "rkv_b512": 512, "rkv_b1024": 1024, "v2_gate": 512}


def replay(prefill, T, base, gated_from=None, gated=1024):
    """Return (slot_steps, peak, budget_steps, per-step cache list is not kept). Block arithmetic over 128-step blocks."""
    c, ss, peak, bsteps, t = prefill, 0, prefill, 0, 0
    while t < T:
        n = min(STEP - t % STEP, T - t)              # steps until the next 128-multiple (or the end)
        ss += n * c + n * (n + 1) // 2; peak = max(peak, c + n)
        b = None if base is None else (gated if gated_from is not None and t + n >= gated_from else base)
        if b is not None:
            # nominal budget, time-weighted: 512 before gate_first, 1024 from it
            lo = max(0, min(n, (gated_from - t) if gated_from is not None else n))
            bsteps += lo * base + (n - lo) * (gated if gated_from is not None else base)
        c += n; t += n
        if b is not None and t % STEP == 0 and c >= b:
            c = b
    return ss, peak, bsteps


def load(arm):
    tag = ARMS[arm]
    sc = defaultdict(list)
    for d in map(json.loads, open(D / "scored" / tag / "evaluation/math/default-math_math_eval.jsonl")):
        sc[d["question"]].append(bool(d["score"][0]))
    byq, seen = defaultdict(list), defaultdict(int)
    for r in map(json.loads, open(D / f"{tag}.jsonl")):
        q = r["question"]; i = seen[q]; seen[q] += 1
        g = r.get("gate_first") if arm == "v2_gate" else None
        ss, peak, bst = replay(r["prefill_tokens"], r["output_tokens"], BUDGET[arm], g)
        T = r["output_tokens"]
        byq[r["unique_id"]].append(dict(ok=sc[q][i], T=T, ss=ss, peak=peak, bst=bst,
                                        cap=T + r["prefill_tokens"] >= CAP - 2, g=g, P=r["prefill_tokens"]))
    # batch memory-time: every row holds the batch's cache until the longest row ends
    for u, v in byq.items():
        Tmax = max(s["T"] for s in v); longest = max(v, key=lambda s: s["T"])
        bss, _, _ = replay(longest["P"], Tmax, BUDGET[arm], longest["g"])
        for s in v:
            s["bss"] = bss  # per-problem, same for its K rows
    return byq


data = {a: load(a) for a in ARMS}
probs = sorted(data["rkv_b512"])
assert all(sorted(data[a]) == probs for a in ARMS), "arms cover different problems"
K = 4


def summary(arm, ps):
    v = [s for u in ps for s in data[arm][u]]
    acc = 100 * sum(sum(s["ok"] for s in data[arm][u]) / K for u in ps) / len(ps)
    return dict(acc=acc, ss=sum(s["ss"] for s in v) / len(v), bss=sum(data[arm][u][0]["bss"] * K for u in ps) / len(ps),
                peak=max(s["peak"] for s in v), bud=(sum(s["bst"] for s in v) / sum(s["T"] for s in v)), tok=sum(s["T"] for s in v) / len(v),
                cap=100 * sum(s["cap"] for s in v) / len(v))


S = {a: summary(a, probs) for a in ARMS}
print(f"n = {len(probs)} problems x K = {K}  ({D})\n")
print(f"{'arm':10} {'acc':>6} {'cap%':>6} {'tokens/sample':>14} {'slot-steps/sample':>18} {'slot-steps/batch':>17} {'peak slots':>11} {'mean budget':>12}")
for a in ARMS:
    s = S[a]
    print(f"{a:10} {s['acc']:6.1f} {s['cap']:6.1f} {s['tok']:14.0f} {s['ss']/1e6:16.2f} M {s['bss']/1e6:15.2f} M {s['peak']:11d} "
          f"{(s['bud'] if BUDGET[a] else float('nan')):12.0f}")
fired = sum(1 for u in probs if data["v2_gate"][u][0]["g"] is not None)
print(f"\nV2 fired on {fired}/{len(probs)} problems")


def interp_diff(ps, key):
    lo, hi, v2 = summary("rkv_b512", ps), summary("rkv_b1024", ps), summary("v2_gate", ps)
    w = (v2[key] - lo[key]) / (hi[key] - lo[key])
    return v2["acc"] - (lo["acc"] + w * (hi["acc"] - lo["acc"])), w


rng = random.Random(0)
print("\nV2 minus R-KV interpolated to V2's cost (w = V2's position between b512 (0) and b1024 (1); outside [0,1] = extrapolation)")
for key, name in (("bud", "mean nominal budget"), ("ss", "slot-steps per sample"), ("bss", "slot-steps per batch"),
                  ("tok", "generated tokens per sample")):
    d, w = interp_diff(probs, key)
    boots = sorted(interp_diff([rng.choice(probs) for _ in probs], key)[0] for _ in range(10000))
    print(f"  equal {name:28} w = {w:+.2f}   diff {d:+.1f}  [{boots[249]:+.1f}, {boots[9749]:+.1f}]")
