#!/usr/bin/env bash
# Convert the full CANDLE cloze set to the paired QA format (data/candle_qa_full.json).
#
# Wraps data/candle_cloze_to_qa.py with a watchdog for the same reason
# ../llm_judge/run_judge_full.sh has one: the vLLM engine on Qwen3.6-27B-FP8
# intermittently deadlocks mid-run (GPU pegged at 100%, no error, log frozen) with no
# exit code to react to, so we detect it by the log going quiet and restart. Restarting
# is cheap -- accepted questions are cached per item, so a retry resumes where it stopped.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
PY="${VLLM_PYTHON}"

cd "$(dirname "$0")"

export PYTHONUNBUFFERED=1
OUT=data/candle_qa_full.json
LOG=logs/candle_qa_convert.log
IDLE_LIMIT=10      # minutes without log growth before we declare a stall
MAX_ATTEMPTS=20

mkdir -p logs
attempt=0
while [ "$attempt" -lt "$MAX_ATTEMPTS" ]; do
  attempt=$((attempt + 1))
  echo "[$(date '+%F %T')] attempt $attempt -> $OUT" | tee -a "$LOG"
  "$PY" -u data/candle_cloze_to_qa.py --out "$OUT" --overwrite "$@" >>"$LOG" 2>&1 &
  pid=$! last=0 idle=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
    sz=$(stat -c%s "$LOG" 2>/dev/null || echo 0)
    if [ "$sz" -eq "$last" ]; then
      idle=$((idle + 1))
      if [ "$idle" -ge "$IDLE_LIMIT" ]; then
        echo "[$(date '+%F %T')] log idle ${idle}m -- killing stalled engine" | tee -a "$LOG"
        kill -9 "$pid" 2>/dev/null
        pkill -9 -f candle_cloze_to_qa.py 2>/dev/null
        break
      fi
    else
      idle=0
      last=$sz
    fi
  done
  wait "$pid"; rc=$?
  if [ "$rc" -eq 0 ] && [ -f "$OUT" ]; then
    echo "[$(date '+%F %T')] done -> $OUT" | tee -a "$LOG"
    exit 0
  fi
  echo "[$(date '+%F %T')] attempt $attempt failed (rc=$rc); retrying" | tee -a "$LOG"
  sleep 10
done

echo "gave up after $MAX_ATTEMPTS attempts; see $LOG" | tee -a "$LOG"
exit 1
