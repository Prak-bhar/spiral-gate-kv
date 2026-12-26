#!/usr/bin/env python3
"""Separate two failure channels that `noise_control.py` lumps together.

A compressed run can lose accuracy for two quite different reasons:

  1. BAD TOKEN SELECTION -- it evicted something the answer needed.
  2. TRUNCATION -- compression lengthened the trace past `--max_length`, so the
     generation was cut off mid-reasoning and scores wrong no matter which
     tokens were kept.

Channel 2 is not a statement about the eviction policy, and at low budgets it
grows fast: MATH-500 at 8B went 2.2% at cap (FullKV) -> 6.0% (b1024) -> 11.6%
(b512).  When the number of cap hits approaches the number of flips-to-wrong,
the headline McNemar result is no longer safely attributable to selection.

This script cross-tabulates flip direction against cap-hit status and re-runs
the exact McNemar test on the subset where NEITHER arm was truncated.  That
second number is the one to quote for "does the policy pick worse tokens".

Run after tools/score_each.sh, on the same matched folder:

    python3 tools/cap_confound.py --runs <matched-dir> --dataset math \
        --baseline math_fullkv_8b --max-length 16384
"""

import argparse
import os
import sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise_control import classify, budget_from_name, load_jsonl, load_scores


def mcnemar_exact(b, c):
    """Two-sided exact McNemar. b = flips to right, c = flips to wrong."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--dataset", required=True, choices=["gsm8k", "math", "aime24"])
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--max-length", type=int, required=True)
    ap.add_argument("--scored", default=None)
    args = ap.parse_args()

    scored_root = args.scored or os.path.join(args.runs, "scored")
    if not os.path.isdir(scored_root):
        sys.exit(f"no scored folder at {scored_root} -- run tools/score_each.sh first")

    base_scores = load_scores(scored_root, args.baseline, args.dataset)
    if base_scores is None:
        sys.exit(f"no scored output for baseline '{args.baseline}'")

    base_rows = load_jsonl(os.path.join(args.runs, args.baseline + ".jsonl"))
    base_cap = {r.get("sample_idx"):
                r.get("prefill_tokens", 0) + r.get("output_tokens", 0) >= args.max_length
                for r in base_rows}

    tags = sorted(os.path.splitext(f)[0] for f in os.listdir(args.runs)
                  if f.endswith(".jsonl"))

    print(f"\n### Truncation vs selection — {os.path.abspath(args.runs)}")
    print(f"\nbaseline: `{args.baseline}` · cap = {args.max_length} tokens\n")

    for tag in tags:
        if tag == args.baseline:
            continue
        scores = load_scores(scored_root, tag, args.dataset)
        if scores is None:
            continue
        budget = budget_from_name(tag)
        rows = load_jsonl(os.path.join(args.runs, tag + ".jsonl"))
        total = {r.get("sample_idx"):
                 r.get("prefill_tokens", 0) + r.get("output_tokens", 0) for r in rows}
        bucket = {i: classify(t, budget) for i, t in total.items()}
        cap = {i: t >= args.max_length for i, t in total.items()}

        ids = [i for i in total
               if bucket[i] == "fired" and i in scores and i in base_scores]
        if not ids:
            continue

        # flips, split by whether EITHER arm was truncated
        clean = [i for i in ids if not cap[i] and not base_cap.get(i, False)]
        dirty = [i for i in ids if i not in clean]

        def flips(sub):
            return (sum(1 for i in sub if scores[i] and not base_scores[i]),
                    sum(1 for i in sub if base_scores[i] and not scores[i]))

        fr_all, fw_all = flips(ids)
        fr_c, fw_c = flips(clean)
        fr_d, fw_d = flips(dirty)

        print(f"#### `{tag}` — fired bucket, n = {len(ids)}\n")
        print("| subset | n | →right | →wrong | net | McNemar p |")
        print("|---|---:|---:|---:|---:|---:|")
        print(f"| all fired | {len(ids)} | {fr_all} | {fw_all} | {fr_all-fw_all:+d} "
              f"| {mcnemar_exact(fr_all, fw_all):.5f} |")
        print(f"| **neither arm truncated** | {len(clean)} | {fr_c} | {fw_c} "
              f"| {fr_c-fw_c:+d} | **{mcnemar_exact(fr_c, fw_c):.5f}** |")
        print(f"| either arm truncated | {len(dirty)} | {fr_d} | {fw_d} "
              f"| {fr_d-fw_d:+d} | {mcnemar_exact(fr_d, fw_d):.5f} |")
        print()

        run_only = sum(1 for i in ids if cap[i] and not base_cap.get(i, False))
        share = (fw_d / fw_all * 100) if fw_all else 0.0
        print(f"- cap hits in this run, fired bucket: "
              f"{sum(1 for i in ids if cap[i])} of {len(ids)}")
        print(f"- truncated here but NOT in the baseline: {run_only} "
              f"(these are caused by compression)")
        print(f"- share of all flips-to-wrong that involve a truncation: "
              f"{fw_d}/{fw_all} = {share:.0f}%")
        print()

    print("""**Reading this.** The middle row is the answer to "does this policy pick
worse tokens". It drops every problem where either arm ran out of length, so what
remains is a like-for-like comparison of two complete reasoning traces.

- middle row still significant -> the degradation is **selection**. Quote it.
- middle row goes null while `all fired` is significant -> the degradation is
  **truncation**. The honest claim is that compression lengthened traces past the
  cap, not that it evicted the wrong tokens; report the cap rate as the finding and
  note that `--max_length` is now a load-bearing experimental parameter.

Either way, state the cap rate next to every accuracy at this budget.""")


if __name__ == "__main__":
    main()
