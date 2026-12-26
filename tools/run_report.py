#!/usr/bin/env python3
"""Report on a folder of run_math.py output files.

Answers, for every run in a results folder, the questions the lab notebook says to
ask *before* looking at any accuracy number:

  - how many problems are actually in the file (catches truncated runs)
  - which problems are missing relative to the baseline
  - how many outputs are empty or hit the length cap
  - how many problems reached the compression trigger

It can also write a matched-denominator copy of the folder (`--matched-out`),
keeping only the problems present in *every* run, so `eval_math.py` scores all
methods on the same set.

Standard library only. Run from anywhere:

    python3 tools/run_report.py ../our_results/phase1_gsm8k_2026-07-27
    python3 tools/run_report.py <dir> --matched-out <dir>/matched
"""

import argparse
import json
import os
import random
import re
import statistics
import sys


# ---------------------------------------------------------------- trigger model
#
# How compression actually fires, read off the code (rkv/modeling.py:601 and
# rkv/compression/r1_kv.py:46), NOT off the budget number alone:
#
#   1. Every 128 forward passes (`--divide_length`) the model sets a compression
#      flag.  The counter (`self.length`) is *never reset between problems*, so
#      within one problem the check lands at an arbitrary offset in 0..127.
#   2. When the flag is set, each layer compresses only if its cache is already
#      at least `budget` long: `if kv_cache_len < self.budget: return uncompressed`.
#
# The cache length is prompt + generated so far, so the quantity to compare
# against the budget is `prefill_tokens + output_tokens`, not the generation
# length on its own.  This is the correction to Session 1's table, which assumed
# a trigger of `budget + 128` generated tokens.
#
# Because a check happens once per 128 steps, a run whose cache stayed at or
# above `budget` for a full 128 steps must have hit one:
#
#   total >= budget + 128  ->  compression certainly fired
#   budget <= total < budget + 128  ->  may or may not have fired (phase-dependent)
#   total < budget  ->  never fired; output is the uncompressed model
#
BUFFER = 128


def classify(total_tokens, budget):
    if budget is None:
        return "n/a"
    if total_tokens >= budget + BUFFER:
        return "fired"
    if total_tokens >= budget:
        return "maybe"
    return "never"


def bootstrap_ci(values, reps=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean. Stdlib only, and deterministic."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.mean(rng.choices(values, k=n)) for _ in range(reps))
    return (means[int(alpha / 2 * reps)], means[int((1 - alpha / 2) * reps) - 1])


def budget_from_name(name):
    """FullKV files have no budget; everything else is tagged `b<N>` in the filename."""
    if "fullkv" in name.lower():
        return None
    m = re.search(r"b(\d+)", os.path.basename(name))
    return int(m.group(1)) if m else None


def load(path):
    rows = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"  !! {os.path.basename(path)}: unparseable line {lineno} "
                      f"(run probably died mid-write)", file=sys.stderr)
    return rows


def key(row):
    return (row.get("sample_idx"), row.get("candidate_idx", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", help="folder of run_math.py .jsonl outputs")
    ap.add_argument("--baseline", default=None,
                    help="baseline filename (default: the file matching *fullkv*)")
    ap.add_argument("--max-length", type=int, default=None,
                    help="the --max_length used, to count generations that hit the cap")
    ap.add_argument("--matched-out", default=None,
                    help="write copies filtered to the common problem set here")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.directory) if f.endswith(".jsonl"))
    if not files:
        sys.exit(f"no .jsonl files in {args.directory}")

    data = {f: load(os.path.join(args.directory, f)) for f in files}

    baseline = args.baseline
    if baseline is None:
        cands = [f for f in files if "fullkv" in f.lower()]
        baseline = cands[0] if cands else None

    # ------------------------------------------------------------------ table
    print(f"\n### {os.path.abspath(args.directory)}\n")
    if baseline:
        print(f"baseline: {baseline}\n")
    hdr = ("| file | budget | rows | empty | at cap | mean tok | median | max "
           "| fired | maybe | never |")
    print(hdr)
    print("|" + "---|" * 11)

    for f in files:
        rows = data[f]
        budget = budget_from_name(f)
        toks = [r.get("output_tokens", 0) for r in rows]
        totals = [r.get("prefill_tokens", 0) + r.get("output_tokens", 0) for r in rows]
        empty = sum(1 for r in rows if not (r.get("output") or "").strip())
        at_cap = (sum(1 for t in totals if args.max_length and t >= args.max_length)
                  if args.max_length else 0)
        buckets = {"fired": 0, "maybe": 0, "never": 0, "n/a": 0}
        for t in totals:
            buckets[classify(t, budget)] += 1
        print("| {} | {} | {} | {} | {} | {:.0f} | {:.0f} | {} | {} | {} | {} |".format(
            f, budget if budget else "—", len(rows), empty,
            at_cap if args.max_length else "—",
            statistics.mean(toks) if toks else 0,
            statistics.median(toks) if toks else 0,
            max(toks) if toks else 0,
            buckets["fired"] or "—" if budget else "—",
            buckets["maybe"] or "—" if budget else "—",
            buckets["never"] or "—" if budget else "—",
        ))

    # --------------------------------------------------- completeness vs baseline
    if baseline:
        base_ids = {r.get("sample_idx") for r in data[baseline]}
        print("\n#### Completeness\n")
        for f in files:
            ids = {r.get("sample_idx") for r in data[f]}
            missing = sorted(i for i in base_ids - ids if i is not None)
            extra = sorted(i for i in ids - base_ids if i is not None)
            note = "complete" if not missing and not extra else ""
            if missing:
                note += f"MISSING {len(missing)}: {missing}  "
            if extra:
                note += f"extra {len(extra)}"
            print(f"- `{f}`: {len(ids)} problems — {note}")

        # ------------------------------------------------------- divergence point
        #
        # run_math.py seeds once for the whole run, so the random stream is shared
        # across problems in order.  Two runs stay byte-identical only until the
        # first problem where compression changes the output; after that every
        # later problem draws different randomness and differs for that reason
        # alone.  So identity is evidence of "no compression" only BEFORE the first
        # divergence -- past that point it proves nothing either way.
        #
        print("\n#### Divergence from baseline "
              "(identity is only informative before the first divergence)\n")
        base_map = {key(r): r for r in data[baseline]}
        for f in files:
            if f == baseline:
                continue
            mine_map = {key(r): r for r in data[f]}
            shared = sorted((k for k in mine_map if k in base_map),
                            key=lambda k: (k[0] if k[0] is not None else -1, k[1]))
            same = 0
            first_div = None
            for k in shared:
                if mine_map[k].get("output") == base_map[k].get("output"):
                    same += 1
                elif first_div is None:
                    first_div = k[0]
            print(f"- `{f}`: identical on {same}/{len(shared)} shared problems; "
                  f"first divergence at sample_idx "
                  f"{first_div if first_div is not None else '— (never diverged)'}")

        # ------------------------------------------------- paired trace length
        #
        # Compare each run against the baseline on the same problems, over ALL
        # shared problems -- deliberately NOT split by whether compression fired.
        #
        # Splitting by trigger bucket looks appealing but is invalid here: a run's
        # bucket is decided by its own trace length, so conditioning on it and then
        # comparing trace lengths conditions on the variable under comparison.
        # "Never fired" selects the problems where this run happened to be short,
        # which drags the paired difference negative no matter what compression did.
        #
        # The honest reading uses the `identical` column instead.  A run whose
        # problems mostly never fired executed the same algorithm as the baseline
        # and differs only through the shared random stream; whatever difference it
        # still shows is the sampling NOISE FLOOR at this sample size, and no
        # effect smaller than that is interpretable.
        #
        print("\n#### Paired trace-length difference vs baseline "
              "(all shared problems)\n")
        print("| file | n | mean diff | median diff | bootstrap 95% CI "
              "| ran identical algorithm |")
        print("|" + "---|" * 6)
        for f in files:
            if f == baseline:
                continue
            budget = budget_from_name(f)
            mine_map = {key(r): r for r in data[f]}
            diffs, never = [], 0
            for k, r in mine_map.items():
                if k not in base_map:
                    continue
                diffs.append(r.get("output_tokens", 0)
                             - base_map[k].get("output_tokens", 0))
                total = r.get("prefill_tokens", 0) + r.get("output_tokens", 0)
                if classify(total, budget) == "never":
                    never += 1
            if not diffs:
                continue
            lo, hi = bootstrap_ci(diffs)
            print("| {} | {} | {:+.0f} | {:+.0f} | [{:+.0f}, {:+.0f}] | {}/{} |".format(
                f, len(diffs), statistics.mean(diffs), statistics.median(diffs),
                lo, hi, never, len(diffs)))
        print("\nA CI that straddles zero means this run size cannot resolve a "
              "trace-length effect. Read it against the last column: a run that ran "
              "the identical algorithm on most problems is measuring pure noise, so "
              "its interval *is* the noise floor.")

    # ------------------------------------------------------------ matched folder
    if args.matched_out:
        common = None
        for f in files:
            ids = {r.get("sample_idx") for r in data[f]}
            common = ids if common is None else (common & ids)
        os.makedirs(args.matched_out, exist_ok=True)
        for f in files:
            out = os.path.join(args.matched_out, f)
            kept = [r for r in data[f] if r.get("sample_idx") in common]
            with open(out, "w") as fh:
                for r in kept:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nWrote {len(files)} files filtered to {len(common)} common problems "
              f"-> {args.matched_out}")
        print("Score that folder to compare every method on one denominator.")


if __name__ == "__main__":
    main()
