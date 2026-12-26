#!/usr/bin/env python3
"""Build a problem subset for run_math.py.

`run_math.py` derives the dataset name from the *filename*
(`args.dataset_path.split("/")[-1].split(".")[0]`) and looks it up in a dict that
only knows `gsm8k` / `math` / `aime24`.  There is no CLI override.  So a subset
must keep the original filename and live in its own directory -- never
`math_n30.jsonl`.  This script enforces that.

    # 30 hardest MATH problems -> data/n30_level5/math.jsonl
    python3 tools/make_subset.py data/math.jsonl --level 5 -n 30 --out-dir data/n30_level5

    # first 50 GSM8K -> data/n50/gsm8k.jsonl
    python3 tools/make_subset.py data/gsm8k.jsonl -n 50 --out-dir data/n50
"""

import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="path to the full dataset .jsonl")
    ap.add_argument("--out-dir", required=True,
                    help="directory to write into; the filename is kept as-is")
    ap.add_argument("-n", type=int, default=None, help="how many problems to keep")
    ap.add_argument("--level", type=int, default=None,
                    help="MATH only: keep problems of this difficulty level (1-5)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.source) if l.strip()]

    if args.level is not None:
        rows = [r for r in rows if r.get("level") == args.level]
        if not rows:
            sys.exit(f"no problems with level={args.level} in {args.source}")

    total_available = len(rows)
    if args.n is not None:
        rows = rows[: args.n]

    name = os.path.basename(args.source)
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, name)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"wrote {len(rows)} problems (of {total_available} matching) -> {out}")
    if args.level is not None:
        print(f"all level {args.level}")


if __name__ == "__main__":
    main()
