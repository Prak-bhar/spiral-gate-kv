#!/usr/bin/env bash
#
# Score every run in a folder, keeping each run's PER-SAMPLE detail.
#
# `eval_math.py` names its per-sample output file after the dataset, not the run,
# so scoring a folder in one pass leaves only the last run's detail on disk --
# every earlier one is silently overwritten and only `all_results.csv` survives.
# Giving each run its own --output_dir keeps all of them, which is what the
# per-problem noise analysis needs.
#
# Run from R-KV/HuggingFace with .venv-gpu active:
#
#     bash ../../tools/score_each.sh <results-dir> <gsm8k|math>
#
# Writes <results-dir>/scored/<run>/... and prints the accuracy of each run.
#
set -euo pipefail

DIR="${1:?usage: score_each.sh <results-dir> <gsm8k|math>}"
DATASET="${2:?usage: score_each.sh <results-dir> <gsm8k|math>}"

SCORED="$DIR/scored"
mkdir -p "$SCORED"

for f in "$DIR"/*.jsonl; do
  [ -e "$f" ] || continue
  tag="$(basename "$f" .jsonl)"

  # eval_math.py scores every .jsonl in --base_dir, so give it a directory
  # containing exactly one run.
  work="$(mktemp -d)"
  cp "$f" "$work/"
  mkdir -p "$SCORED/$tag"

  echo "== scoring $tag"
  python3 evaluation/eval_math.py \
    --exp_name evaluation \
    --output_dir "$SCORED/$tag" \
    --base_dir "$work" \
    --dataset "$DATASET" > "$SCORED/$tag/eval.log" 2>&1 || {
      echo "!! scoring failed for $tag -- see $SCORED/$tag/eval.log"; rm -rf "$work"; continue; }

  rm -rf "$work"
done

echo
echo "== accuracies"
for d in "$SCORED"/*/; do
  tag="$(basename "$d")"
  csv="$d/all_results.csv"
  [ -f "$csv" ] && printf "%-28s %s\n" "$tag" "$(tail -n1 "$csv" | cut -d, -f2)"
done

echo
echo "== next: cross-tabulate correctness against the compression trigger"
echo "   python3 ../../tools/noise_control.py --runs $DIR --dataset $DATASET"
