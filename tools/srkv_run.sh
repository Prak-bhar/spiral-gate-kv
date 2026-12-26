#!/usr/bin/env bash
#
# Phase 2 -- SR-KV arms on R1-Distill-Llama-8B / MATH-500, budget 512.
# Every setting except --method and the srkv_* flags is copied from
# session6_math_sweep.sh, so a run here is paired with rkv_b512 and FullKV.
#
# USAGE (from R-KV/HuggingFace, .venv-gpu active):
#     bash ../../tools/srkv_run.sh TAG TAU BETA [ROUNDS]
#   env: N=250 (prefix 0..N-1)  or  FROM=250 N=100 (slice FROM..FROM+N-1, the pilot split)
#        OUT=../../our_results/srkv   MAXLEN=16384   SEED=0 (noise seed)   BUDGET=512
#        METHOD=srkv (default) | rkv | snapkv | fullkv     SRKV_EXTRA="--srkv_center" (extra srkv flags)
#        K=1 (samples per problem, one batched generate)   PERSEED=0 (1 = seed each problem from its
#        unique_id; Session 14's protocol, K=4 PERSEED=1)   random baseline: SRKV_EXTRA=--srkv_random
#        RUN_EXTRA="--force_answer" (extra run_math.py flags for any METHOD; E2 --force_answer, E4 --no_counter_reset)
#        ONLY=path/ids.txt (one unique_id per line: run just those problems, in data/math.jsonl order; N and FROM
#        are then ignored. Only meaningful with PERSEED=1, where problems are order-independent.)
#        Session 30: MODEL=<hub id or local dir> (default R1-Distill-Llama-8B)  DSET=math | aime24 (reads
#        data/<DSET>.jsonl)  SUF=8b (output file suffix). Unset, all three leave the run exactly as before.
#
set -euo pipefail

TAG="$1"; TAU="$2"; BETA="$3"; ROUNDS="${4:-4}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}"
DSET="${DSET:-math}"; SUF="${SUF:-8b}"
N="${N:-250}"; FROM="${FROM:-0}"
MAXLEN="${MAXLEN:-16384}"
OUT="${OUT:-../../our_results/srkv}"
SEED="${SEED:-0}"
BUDGET="${BUDGET:-512}"
K="${K:-1}"; PERSEED="${PERSEED:-0}"
SAMPLE_ARGS=(--num_return_sequences "$K")
if [ "$PERSEED" = 1 ]; then SAMPLE_ARGS+=(--seed_per_problem); fi
# METHOD=snapkv / rkv run a baseline with the same settings; TAU/BETA/ROUNDS are then ignored.
METHOD="${METHOD:-srkv}"
if [ "$METHOD" = srkv ]; then
  METHOD_ARGS=(--method srkv --srkv_tau "$TAU" --srkv_beta "$BETA" --srkv_rounds "$ROUNDS"
               --srkv_seed "$SEED" --srkv_stats ${SRKV_EXTRA:-})
else
  METHOD_ARGS=(--method "$METHOD")
fi

# Dataset name comes from the FILENAME, so it must stay <DSET>.jsonl (math.jsonl by default).
if [ -n "${ONLY:-}" ]; then
  [ "$PERSEED" = 1 ] || { echo "ONLY needs PERSEED=1 (a subset is only comparable when problems are order-independent)"; exit 1; }
  [ "$DSET" = math ] || { echo "ONLY is implemented for DSET=math only"; exit 1; }
  DATA=./data/only_$(basename "$ONLY" .txt)/math.jsonl
  mkdir -p "$(dirname "$DATA")"
  python3 - "$ONLY" "$DATA" <<'PY'
import json, sys
want = {l.strip() for l in open(sys.argv[1]) if l.strip()}
rows = [l for l in open("data/math.jsonl") if json.loads(l)["unique_id"] in want]
missing = want - {json.loads(l)["unique_id"] for l in rows}
if missing:
    sys.exit(f"ONLY: {len(missing)} ids not in data/math.jsonl, e.g. {sorted(missing)[:3]}")
open(sys.argv[2], "w").writelines(rows)
PY
  N=$(wc -l < "$DATA"); FROM=0
else
  DATA=./data/s${FROM}_n${N}/${DSET}.jsonl
  if [ ! -f "$DATA" ]; then
    mkdir -p "$(dirname "$DATA")"
    sed -n "$((FROM + 1)),$((FROM + N))p" "data/${DSET}.jsonl" > "$DATA"  # not tail|head: SIGPIPE under pipefail
  fi
fi

mkdir -p "$OUT"
SAVE="$OUT/${DSET}_${TAG}_${SUF}.jsonl"
# Idempotent, so the queue can re-run a job a reboot interrupted:
# a complete file is skipped, a partial one is moved aside and redone.
if [ -s "$SAVE" ]; then
  rows=$(wc -l < "$SAVE")
  if [ "$rows" -ge "$((N * K))" ]; then echo "== $SAVE complete ($rows rows), skipping"; exit 0; fi
  mkdir -p "$OUT/partial"
  mv "$SAVE" "$OUT/partial/$(basename "$SAVE" .jsonl).$(date +%Y%m%d_%H%M%S).jsonl"
  echo "== moved partial ($rows rows) to $OUT/partial/"
fi
TIMINGS="$OUT/timings.csv"
[ -f "$TIMINGS" ] || echo "run,tau,beta,rounds,from,n,seconds,rows" > "$TIMINGS"

echo "== $(date +%F_%T)  $TAG  tau=$TAU beta=$BETA rounds=$ROUNDS  problems $FROM..$((FROM + N - 1))"
start=$SECONDS
SRKV_STATS="$OUT/dup_${TAG}.json" python3 run_math.py \
  --dataset_path "$DATA" \
  --save_path "$SAVE" \
  --model_path "$MODEL" \
  --attn_implementation sdpa \
  --use_chat_template \
  --max_length "$MAXLEN" \
  --eval_batch_size 1 \
  --kv_budget "$BUDGET" --window_size 8 --mix_lambda 0.1 "${METHOD_ARGS[@]}" \
  --divide_method step_length --divide_length 128 \
  --do_sample --temperature 0.6 --top_p 0.95 --seed 42 "${SAMPLE_ARGS[@]}" ${RUN_EXTRA:-}
echo "$TAG,$TAU,$BETA,$ROUNDS,$FROM,$N,$((SECONDS - start)),$(wc -l < "$SAVE")" >> "$TIMINGS"
echo "== $(date +%F_%T)  $TAG done in $((SECONDS - start))s"
