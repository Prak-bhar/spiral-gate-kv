#!/usr/bin/env bash
#
# GPU job queue. Runs ~/gpu_queue/queue.txt top to bottom, one job at a time,
# so the GPU never sits idle between experiments. Start it by hand in tmux:
#
#     tmux new -d -s queue "bash ~/gpu_queue/runner.sh"
#
#   queue.txt   one shell command per line, run from R-KV/HuggingFace with
#               .venv-gpu active; '#' lines and blank lines are skipped.
#               Edit it any time: add, delete, reorder.
#   PAUSE       touch it to stop taking new jobs (the current one finishes)
#   current.txt the job running now; if the box reboots mid-job, the next
#               start puts it back on top of the queue
#   done.log    finished jobs with exit codes; runner.log, jobs.log: detail
#
# Jobs must be idempotent (srkv_run.sh is), because an interrupted job is re-run.
#
Q="$HOME/gpu_queue"
cd "$HOME/project_phase1/optionA_rkv/R-KV/HuggingFace" || exit 1
source .venv-gpu/bin/activate
exec 9>"$Q/.lock"
log() { echo "$(date +%F_%T) $*" >> "$Q/runner.log"; }
touch "$Q/queue.txt" "$Q/current.txt"

if [ -s "$Q/current.txt" ]; then
  flock 9
  cat "$Q/current.txt" "$Q/queue.txt" > "$Q/q.tmp" && mv "$Q/q.tmp" "$Q/queue.txt"
  log "REQUEUED interrupted: $(cat "$Q/current.txt")"
  : > "$Q/current.txt"
  flock -u 9
fi

log "runner started"
idle=0
while true; do
  # never share the GPU: wait out anything launched by hand
  if [ -f "$Q/PAUSE" ] || pgrep -f "python3 run_math.py" >/dev/null || tmux has -t pilot 2>/dev/null; then
    sleep 60; continue
  fi
  flock 9
  job=$(grep -vE '^[[:space:]]*(#|$)' "$Q/queue.txt" | head -1)
  if [ -z "$job" ]; then
    flock -u 9
    [ $idle = 0 ] && log "IDLE: queue empty"
    idle=1; sleep 60; continue
  fi
  awk 'f || $0 ~ /^[[:space:]]*(#|$)/ {print; next} {f=1}' "$Q/queue.txt" > "$Q/q.tmp" && mv "$Q/q.tmp" "$Q/queue.txt"
  echo "$job" > "$Q/current.txt"
  flock -u 9
  idle=0
  log "START $job"
  start=$SECONDS
  bash -c "$job" </dev/null >> "$Q/jobs.log" 2>&1
  rc=$?
  log "END rc=$rc $((SECONDS - start))s"
  echo "$(date +%F_%T) rc=$rc $((SECONDS - start))s  $job" >> "$Q/done.log"
  : > "$Q/current.txt"
done
