#!/usr/bin/env bash
#
# Phase 2, step 2 -- temperature pilot on HELD-OUT problems 250..349 (n = 100).
# Picks tau with beta = 0 (sampling alone); the test split 0..249 is never touched here.
# tau = 0 is R-KV itself on the same problems, the reference no earlier run provides
# (rkv_b512 covers 0..249 only). ~3.8 h per arm at R-KV's measured 2.26 min/problem.
#
#   cd ~/project_phase1/optionA_rkv/R-KV/HuggingFace && source .venv-gpu/bin/activate
#   tmux new -d -s pilot 'bash ../../tools/srkv_pilot_chain.sh 2>&1 | tee -a ~/srkv_pilot.log'
#
set -uo pipefail
export FROM=250 N=100 OUT=../../our_results/srkv_pilot
for arm in "p_t0 0" "p_t1 1.0" "p_t025 0.25" "p_t05 0.5"; do
  set -- $arm
  bash ../../tools/srkv_run.sh "$1" "$2" 0 1 </dev/null || echo "== $1 FAILED, continuing"
done
echo "== pilot chain finished $(date +%F_%T)"
