#!/bin/bash
# Run one team baseline (Agensh, DeLM or Claude Code agent teams) on a ProgramBench task, then grade it.
#
#   HARNESS=agensh|delm|ccteam UPSTREAM=http://127.0.0.1:8100/v1 OUT=/path/to/out bash baselines/run_team_baselines.sh
#
# The model server must already be up (serving/serve_qwen.sh). Every harness reaches it only through
# proxy/qwen_proxy.py, which translates the Responses and Messages APIs to chat completions and sets Qwen3.8's
# sampling on every request. Workers run in TASK's cleanroom image (built with envs/programbench/cleanroom,
# under PB_CLEANROOM_WORK); grading uses ProgramBench's own evaluator through the same image.
#
# Environment: TASK (pandoc), HOURS (6), WORKERS (8), INTEGRATE_S (DeLM's integration window, 900),
# SNAPSHOT_S (600), PROXY_PORT (4190), EXT_TOOLS (baselines/tools), GRADE (1), PY (python3).
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
HARNESS=${HARNESS:?HARNESS=agensh|delm|ccteam}
UPSTREAM=${UPSTREAM:?UPSTREAM=<the model server /v1 URL>}
OUT=${OUT:?OUT=<output directory>}
PB_CLEANROOM_WORK=${PB_CLEANROOM_WORK:?PB_CLEANROOM_WORK=<directory with the cleanroom images>}
TASK=${TASK:-pandoc}
HOURS=${HOURS:-6}
WORKERS=${WORKERS:-8}
PROXY_PORT=${PROXY_PORT:-4190}
SNAPSHOT_S=${SNAPSHOT_S:-600}
PY=${PY:-python3}
export PB_CLEANROOM_WORK TASK
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "[$(date)] harness=$HARNESS task=$TASK hours=$HOURS workers=$WORKERS out=$OUT"

PIDS=()
cleanup() { trap - EXIT INT TERM; kill "${PIDS[@]}" 2>/dev/null || true; wait "${PIDS[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# Qwen3.8's thinking-mode sampling and output cap, as in our own runs.
UPSTREAM=$UPSTREAM PORT=$PROXY_PORT LOG=$OUT/proxy.jsonl THINK_BUDGET=0 TEMPERATURE=1.0 TOP_P=0.95 \
  MAX_OUTPUT_TOKENS=32768 MAX_MODEL_LEN=262144 MODEL_ALIASES=gpt-5.6-sol,claude-opus-5-5,qwen3.8-27b \
  $PY "$HERE/proxy/qwen_proxy.py" > "$OUT/proxy.log" 2>&1 &
PIDS+=($!)
until curl -sf "http://127.0.0.1:$PROXY_PORT/healthz" > /dev/null; do
  kill -0 "${PIDS[-1]}" 2>/dev/null || { tail -20 "$OUT/proxy.log" >&2; exit 1; }
  sleep 1
done

RUN_DIR=$(mktemp -d)
case "$HARNESS" in
  agensh)
    (cd "$HERE/agensh" && RUN_DIR=$RUN_DIR OUT=$OUT WORKERS=$WORKERS HOURS=$HOURS \
       UPSTREAM=http://127.0.0.1:$PROXY_PORT SNAPSHOT_S=$SNAPSHOT_S COPILOT_WIRE_API=completions \
       HARNESS_CONFIG=$HERE/agensh/harness_qwen.json $PY team_run.py)
    GRADE_ARGS=(snapshots "$OUT/snapshots" --parallel 8) ;;
  delm)
    (cd "$HERE/delm" && RUN_DIR=$RUN_DIR OUT=$OUT WORKERS=$WORKERS \
       TIMEOUT_S=$($PY -c "print(int(float('$HOURS') * 3600))") INTEGRATE_S=${INTEGRATE_S:-900} \
       PROXY_PORT=$PROXY_PORT SNAPSHOT_S=$SNAPSHOT_S $PY run_delm.py)
    GRADE_ARGS=(trees "$OUT/integrator/workspace" --parallel 1) ;;
  ccteam)
    (cd "$HERE/cc_team" && RUN_DIR=$RUN_DIR OUT=$OUT WORKERS=$WORKERS HOURS=$HOURS \
       PROXY_PORT=$PROXY_PORT PROXY_LOG=$OUT/proxy.jsonl SNAPSHOT_S=$SNAPSHOT_S $PY run_cc_team.py)
    GRADE_ARGS=(trees "$OUT/workspace" --parallel 1) ;;
  *) echo "HARNESS must be agensh, delm or ccteam" >&2; exit 1 ;;
esac
echo "[$(date)] $HARNESS finished"
tar -czf "$OUT/node_state.tar.gz" -C "$RUN_DIR" . 2>/dev/null || true

echo "GRADER=official TASK=$TASK $PY $HERE/grade.py ${GRADE_ARGS[*]}" > "$OUT/grade_command.txt"
if [ "${GRADE:-1}" = 1 ]; then
  (cd "$HERE" && GRADER=official $PY grade.py "${GRADE_ARGS[@]}")
fi
echo "[$(date)] done; results in $OUT"
