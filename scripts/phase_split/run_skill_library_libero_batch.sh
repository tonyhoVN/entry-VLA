#!/usr/bin/env bash
# Unattended skill-library batch for LIBERO demonstrations (server, from the entry-VLA root, inside tmux):
#   1. optionally wait until the collection log prints ALL_DONE
#   2. every data/raw/libero/replay/<suite>/<task>_demo.hdf5 of SUITES: replay states + renders (LIBERO env) and the
#      AGENTVIEW | WRIST video (PREP_ONLY=1 run_skill_library.sh libero)
#   3. start Qwen3.8-27B (serve_vlm.sh), 4. Stages 0-3 (JOBS demos at once) + QA packs, 5. stop it, label summary
#   WAIT_LOG=logs/libero/collect_libero.log bash scripts/phase_split/run_skill_library_libero_batch.sh
# Env: WAIT_LOG, WAIT_AFTER (only an ALL_DONE after a line containing this text counts), SUITES ("libero_10 libero_goal"), DEMO (demo_0), GPU (auto = least memory in use), JOBS (4), TAG,
#      LIBERO_PY (python of the LIBERO env), REDO=1, DRY=1 (list what would run and exit).
set -uo pipefail
GPU=${GPU:-auto}; TAG=${TAG:-qwen38_skill_v1}; JOBS=${JOBS:-4}; DEMO=${DEMO:-demo_0}; export TAG
SUITES=${SUITES:-"libero_10 libero_goal"}
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
mkdir -p logs/phase_split
if [ -n "${WAIT_LOG:-}" ] && [ "${DRY:-0}" != 1 ]; then
  echo "waiting for ALL_DONE${WAIT_AFTER:+ after '$WAIT_AFTER'} in $WAIT_LOG ($(date))"
  until awk -v a="${WAIT_AFTER:-}" 'a == "" || index($0, a) {s = 1} s && /ALL_DONE/ {f = 1} END {exit !f}' \
      "$WAIT_LOG" 2>/dev/null; do sleep 60; done
  echo "collection finished ($(date))"
fi
[ "$GPU" = auto ] && GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n \
    | head -1 | cut -d, -f1)
export GPU
TASKS=(); KEYS=()
for s in $SUITES; do
  for f in data/raw/libero/replay/$s/*_demo.hdf5; do
    [ -f "$f" ] || continue
    task=$(basename "$f" _demo.hdf5)
    [ "${REDO:-0}" != 1 ] && [ -f data/entry_process/skill_library/${s}__$task/$DEMO/$TAG/skill_library.json ] && continue
    TASKS+=("$s/$task"); KEYS+=("${s}__$task")
  done
done
echo "GPU $GPU, ${#TASKS[@]} demos to do"
[ "${DRY:-0}" = 1 ] && { printf '  %s\n' "${TASKS[@]}"; exit 0; }
[ ${#TASKS[@]} -gt 0 ] || { echo BATCH_DONE "$(date)"; exit 0; }
EP=$DEMO PREP_ONLY=1 bash scripts/phase_split/run_skill_library.sh libero "${TASKS[@]}"
GPU=$GPU bash scripts/phase_split/serve_vlm.sh serve qwen38_27b > logs/phase_split/serve_qwen38_libero.log 2>&1 &
SERVER=$!
for i in $(seq 1 120); do
  curl -s localhost:8000/v1/models | grep -q Qwen && break
  kill -0 $SERVER 2>/dev/null || { echo "server exited; see logs/phase_split/serve_qwen38_libero.log"; exit 1; }
  sleep 10
done
curl -s localhost:8000/v1/models | grep -q Qwen || { echo "server not ready"; kill $SERVER; exit 1; }
one() {   # Stages 0-3 + QA pack for one "<suite>/<task>"
  local key=${1%%/*}__${1#*/}
  EP=$DEMO bash scripts/phase_split/run_skill_library.sh libero "$1"
  local L=data/entry_process/skill_library/$key/$DEMO/$TAG/skill_library.json
  [ -f "$L" ] && $PY scripts/phase_split/skill_qa_pack.py --library "$L" --out data/entry_process/skill_qa/$key/$DEMO \
      > /dev/null 2>&1
}
export -f one; export PY DEMO
printf '%s\n' "${TASKS[@]}" | xargs -P "$JOBS" -I{} bash -c 'one "$@"' _ {}
pkill -INT -P $SERVER 2>/dev/null; kill -INT $SERVER 2>/dev/null; sleep 15; pkill -f "vllm serve Qwen/Qwen3.8-27B" 2>/dev/null
$PY scripts/phase_split/skill_library_summary.py --tag "$TAG" --tasks "${KEYS[@]}" \
    | tee logs/phase_split/skill_library_summary_libero_${TAG}.txt
echo BATCH_DONE "$(date)"
