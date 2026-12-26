#!/usr/bin/env bash
#
# Session 34: wait until the GPU is free before a job starts. The queue runner only sees run_math.py in this WSL distro;
# another distro (another WSL distro) or a Windows program can hold GPU memory unseen, which killed four FullKV jobs with
# CUDA OOM on 12-04..12-07 (our own peak is <= 23.1 GB of 32 GB).
#
#     bash ../../tools/gpu_free.sh [MAX_USED_MIB=6000] [MAX_WAIT_MIN=720] && <job>
#
# Polls nvidia-smi every minute until memory.used < MAX_USED_MIB on 3 polls in a row, then exits 0. After MAX_WAIT_MIN
# minutes it gives up waiting and exits 0 anyway (logs a WARN): a job that might OOM beats a queue stuck for days.
# Every wait is logged to ~/gpu_queue/gpu_free.log.
#
MAX_USED="${1:-6000}"; MAX_WAIT="${2:-720}"
LOG="$HOME/gpu_queue/gpu_free.log"
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
used() { "$SMI" --query-gpu=memory.used --format=csv,noheader,nounits </dev/null 2>/dev/null | head -1 | tr -dc 0-9; }
if [ -z "$(used)" ]; then echo "$(date +%F_%T) WARN nvidia-smi unreadable; not waiting" >> "$LOG"; exit 0; fi
ok=0; waited=0
for ((m = 0; m <= MAX_WAIT; m++)); do
  u=$(used)
  if [ -n "$u" ] && [ "$u" -lt "$MAX_USED" ]; then ok=$((ok + 1)); else ok=0; fi
  if [ "$ok" -ge 3 ]; then
    [ "$waited" = 1 ] && echo "$(date +%F_%T) free after ${m} min (${u} MiB used)" >> "$LOG"
    exit 0
  fi
  if [ "$ok" = 0 ] && { [ "$waited" = 0 ] || [ $((m % 60)) = 0 ]; }; then
    echo "$(date +%F_%T) waiting: ${u:-?} MiB used (limit $MAX_USED)" >> "$LOG"; waited=1
  fi
  sleep 60
done
echo "$(date +%F_%T) WARN gave up after $MAX_WAIT min (${u:-?} MiB used); starting anyway" >> "$LOG"
exit 0
