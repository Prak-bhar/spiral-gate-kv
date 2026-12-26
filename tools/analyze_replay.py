"""Session 31: summarise tools/replay_selection.py output (which tokens R-KV vs random keep, Qwen-7B vs Llama-8B).

    python3 -I tools/analyze_replay.py our_results/replay_s31/*.jsonl

Per replay, averaged over the compressions that evicted something (cache over budget, gen > 0):
  prompt / digit / other  share of the prompt's tokens / generated digit tokens / other generated tokens still cached
  d/o                     digit retention over other retention. Random has no class preference, so its d/o on the same
                          trace is the baseline for any age effect (digits sitting nearer the end, say); R-KV's d/o
                          divided by random's is R-KV's own bias for or against digits.
Then the same pooled per model x rule, per layer for R-KV, and the share of generated tokens that contain a digit.
"""
import json, sys
from collections import defaultdict

recs = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
model = lambda r: "qwen7b" if "qwen" in r["model"].lower() else "llama8b"


def ev(r):
    return [e for e in r["events"] if e["gen"] > 0 and e["prompt"] + e["digit"] + e["other"] < 3 - 1e-9] or \
           [e for e in r["events"] if e["gen"] > 0]


def mean(xs):
    xs = list(xs); return sum(xs) / len(xs) if xs else float("nan")


by = defaultdict(dict)
print(f"{'model':8} {'trace':40} {'rule':6} {'repl':>5} {'dig%':>5} {'agree':>6} {'#cmp':>5} {'prompt':>7} {'digit':>6} {'other':>6} {'d/o':>5}")
for r in recs:
    e = ev(r)
    s = dict(prompt=mean(x["prompt"] for x in e), digit=mean(x["digit"] for x in e), other=mean(x["other"] for x in e))
    s["do"] = s["digit"] / s["other"]
    by[(model(r), r["uid"], r["sample"])][r["rule"]] = (r, s)
    print(f"{model(r):8} {r['uid'] + ':' + str(r['sample']):40} {r['rule']:6} {r['replayed']:5} {100 * r['digit_share']:5.1f} "
          f"{100 * r['argmax_agree']:5.1f}% {len(e):5} {s['prompt']:7.3f} {s['digit']:6.3f} {s['other']:6.3f} {s['do']:5.2f}")

print("\nPooled over traces (mean of per-trace means); bias = R-KV d/o / random d/o on the same trace")
for m in ("qwen7b", "llama8b"):
    keys = [k for k in by if k[0] == m and {"rkv", "random"} <= set(by[k])]
    if not keys:
        continue
    for rule in ("rkv", "random"):
        S = [by[k][rule][1] for k in keys]
        print(f"  {m:8} {rule:6} n={len(keys)}  prompt {mean(s['prompt'] for s in S):.3f}  digit {mean(s['digit'] for s in S):.3f}"
              f"  other {mean(s['other'] for s in S):.3f}  d/o {mean(s['do'] for s in S):.2f}")
    bias = [by[k]["rkv"][1]["do"] / by[k]["random"][1]["do"] for k in keys]
    print(f"  {m:8} R-KV digit bias vs random: mean {mean(bias):.2f}  per trace {' '.join(f'{b:.2f}' for b in bias)}")
    print(f"  {m:8} generated tokens containing a digit: {100 * mean(by[k]['rkv'][0]['digit_share'] for k in keys):.1f}%")
    # per layer, R-KV: prompt retention and digit/other ratio, averaged over traces and compressions
    L = len(by[keys[0]]["rkv"][0]["events"][0]["per_layer"])
    pl = [[mean(e["per_layer"][l][j] for e in ev(by[k]["rkv"][0])) for j in range(3)] for k in keys for l in range(L)]
    pl = [[mean(pl[t * L + l][j] for t in range(len(keys))) for j in range(3)] for l in range(L)]
    print(f"  {m:8} R-KV per layer, prompt kept: " + " ".join(f"{x[0]:.2f}" for x in pl))
    print(f"  {m:8} R-KV per layer, digit/other: " + " ".join(f"{x[1] / x[2]:.2f}" for x in pl))
