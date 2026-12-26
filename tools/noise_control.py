#!/usr/bin/env python3
"""Split each run's accuracy difference into signal and sampling noise.

`run_math.py` seeds once per run, so a compressed run and the FullKV baseline
share one random stream.  On every problem where the compression trigger was
never reached, R-KV ran the *uncompressed* algorithm -- identical math -- and
differs from FullKV only because that stream drifted after an earlier problem.

Those problems are therefore a free, measured control:

    never-fired rows  ->  how much accuracy moves from RESAMPLING ALONE
    fired rows        ->  resampling PLUS compression

An accuracy gap on the fired rows is only interpretable if it is larger than
what the never-fired rows show.  That comparison is what this script prints.

Run after tools/score_each.sh:

    python3 tools/noise_control.py --runs <results-dir> --dataset gsm8k
"""

import argparse
import json
import os
import sys

BUFFER = 128


def classify(total_tokens, budget):
    if budget is None:
        return "n/a"
    if total_tokens >= budget + BUFFER:
        return "fired"
    if total_tokens >= budget:
        return "maybe"
    return "never"


def budget_from_name(name):
    import re
    if "fullkv" in name.lower():
        return None
    m = re.search(r"b(\d+)", name)
    return int(m.group(1)) if m else None


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_scores(scored_root, tag, dataset):
    """Per-sample correctness written by eval_math.py -> {idx: bool}."""
    path = os.path.join(scored_root, tag, "evaluation", dataset,
                        f"default-{dataset}_math_eval.jsonl")
    if not os.path.exists(path):
        return None
    out = {}
    for row in load_jsonl(path):
        score = row.get("score")
        if isinstance(score, list):
            score = bool(score[0]) if score else False
        out[row.get("idx")] = bool(score)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder of run_math.py outputs")
    ap.add_argument("--dataset", required=True, choices=["gsm8k", "math", "aime24"])
    ap.add_argument("--scored", default=None,
                    help="scored tree (default: <runs>/scored)")
    ap.add_argument("--baseline", default=None, help="baseline run tag")
    args = ap.parse_args()

    scored_root = args.scored or os.path.join(args.runs, "scored")
    if not os.path.isdir(scored_root):
        sys.exit(f"no scored folder at {scored_root} -- run tools/score_each.sh first")

    files = sorted(f for f in os.listdir(args.runs) if f.endswith(".jsonl"))
    tags = [os.path.splitext(f)[0] for f in files]

    baseline = args.baseline
    if baseline is None:
        cands = [t for t in tags if "fullkv" in t.lower()]
        if not cands:
            sys.exit("no fullkv run found; pass --baseline")
        baseline = cands[0]

    base_scores = load_scores(scored_root, baseline, args.dataset)
    if base_scores is None:
        sys.exit(f"no scored output for the baseline '{baseline}'")

    print(f"\n### Signal vs sampling noise — {os.path.abspath(args.runs)}")
    print(f"\nbaseline: `{baseline}`\n")
    print("| run | bucket | n | baseline correct | run correct | flips "
          "(→right / →wrong) | net |")
    print("|" + "---|" * 7)

    for tag in tags:
        if tag == baseline:
            continue
        scores = load_scores(scored_root, tag, args.dataset)
        if scores is None:
            print(f"| `{tag}` | — | — | (not scored) | | | |")
            continue

        budget = budget_from_name(tag)
        rows = load_jsonl(os.path.join(args.runs, tag + ".jsonl"))
        bucket_of = {
            r.get("sample_idx"): classify(
                r.get("prefill_tokens", 0) + r.get("output_tokens", 0), budget)
            for r in rows
        }

        for bucket in ("all", "fired", "maybe", "never"):
            ids = [i for i, b in bucket_of.items()
                   if (bucket == "all" or b == bucket)
                   and i in scores and i in base_scores]
            if not ids:
                continue
            base_ok = sum(base_scores[i] for i in ids)
            run_ok = sum(scores[i] for i in ids)
            to_right = sum(1 for i in ids if scores[i] and not base_scores[i])
            to_wrong = sum(1 for i in ids if base_scores[i] and not scores[i])
            print("| `{}` | {} | {} | {} | {} | {} / {} | {:+d} |".format(
                tag, bucket, len(ids), base_ok, run_ok, to_right, to_wrong,
                run_ok - base_ok))

    print("""
**Reading this.** The `all` row is the headline accuracy difference. The `never`
row is the control: compression provably did nothing on those problems, so every
flip there is pure resampling. If `never` flips at a similar *rate* to `fired`,
the run says nothing about compression — the effect is inside the noise. Compare
flip counts, not the net: opposite flips cancel in the net and hide the variance.

**Caveat on the split.** A problem's bucket is set by its own trace length, and
long traces are the harder problems, so `fired` and `never` are not equal-difficulty
subsets. Use the flip *rate* within a bucket as the noise estimate; do not read the
accuracy difference between two buckets as a compression effect.
""")


if __name__ == "__main__":
    main()
