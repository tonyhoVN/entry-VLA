#!/usr/bin/env bash
# Unattended skill-library batch for RoboTwin tasks (server, from the entry-VLA root, inside tmux):
#   1. optionally wait until a collection log prints ALL_DONE (scripts/robotwin/collect_robodojo_fr3duo.sh)
#   2. replay + tinted videos for every task and episode (GPU, no model server: PREP_ONLY=1 run_skill_library.sh)
#   3. start Qwen3.8-27B (serve_vlm.sh, GPU), wait until it answers
#   4. Stages 0-3 (run_skill_library.sh, JOBS episodes at once) and QA packs (skill_qa_pack.py) per episode
#   5. stop the server, print the label summary (skill_library_summary.py)
#   WAIT_LOG=logs/robotwin/collect_single_fr3duo.log bash scripts/phase_split/run_skill_library_batch.sh task1 task2 ...
# Env: WAIT_LOG (none = no wait), GPU (1; auto = the GPU with the least memory in use when the server starts),
#      TAG (qwen38_skill_v1), EPS (all = every episode in the task's data folder, or a list "0 1 2"),
#      JOBS (4, episodes sent to the server at once), REDO=1 (also redo episodes that have a skill_library.json),
#      DRY=1 (list the episodes to do and exit; no waiting, GPU or model).
set -uo pipefail
GPU=${GPU:-1}; TAG=${TAG:-qwen38_skill_v1}; EPS=${EPS:-0}; JOBS=${JOBS:-4}; export TAG
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
TASKS=("$@")
mkdir -p logs/phase_split
if [ -n "${WAIT_LOG:-}" ] && [ "${DRY:-0}" != 1 ]; then
  echo "waiting for ALL_DONE in $WAIT_LOG ($(date))"
  until grep -q ALL_DONE "$WAIT_LOG" 2>/dev/null; do sleep 60; done
  echo "collection finished ($(date))"
fi
if [ "$GPU" = auto ]; then
  GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
fi
export GPU
echo "GPU $GPU"
PAIRS=()   # "task episode_index" still to do
for t in "${TASKS[@]}"; do
  D=$(ls -d data/raw/robotwin/{demo_robodojo_fr3duo,demo_single_fr3duo}/$t/fr3_duo/data 2>/dev/null | head -1)
  [ -n "$D" ] || { echo "$t: no data folder"; continue; }
  if [ "$EPS" = all ]; then
    IDX=$(ls "$D" | sed -n 's/^episode_0*\([0-9][0-9]*\)\.hdf5$/\1/p' | sort -n)
  else IDX=$EPS; fi
  for i in $IDX; do
    E=$(printf "episode_%07d" "$i")
    [ "${REDO:-0}" != 1 ] && [ -f data/entry_process/skill_library/$t/$E/$TAG/skill_library.json ] && continue
    PAIRS+=("$t $i")
  done
done
echo "${#PAIRS[@]} episodes to do"
[ "${DRY:-0}" = 1 ] && { printf '  %s\n' "${PAIRS[@]}"; exit 0; }
[ ${#PAIRS[@]} -gt 0 ] || { echo BATCH_DONE "$(date)"; exit 0; }
for p in "${PAIRS[@]}"; do   # replay + videos one at a time (GPU simulator)
  read -r t i <<< "$p"; EP=$i PREP_ONLY=1 bash scripts/phase_split/run_skill_library.sh robotwin "$t"
done
GPU=$GPU bash scripts/phase_split/serve_vlm.sh serve qwen38_27b > logs/phase_split/serve_qwen38_batch.log 2>&1 &
SERVER=$!
for i in $(seq 1 120); do
  curl -s localhost:8000/v1/models | grep -q Qwen && break
  kill -0 $SERVER 2>/dev/null || { echo "server exited; see logs/phase_split/serve_qwen38_batch.log"; exit 1; }
  sleep 10
done
curl -s localhost:8000/v1/models | grep -q Qwen || { echo "server not ready"; kill $SERVER; exit 1; }
one() {   # Stages 0-3 + QA pack for one "task episode_index"
  set -- $1; local E; E=$(printf "episode_%07d" "$2")
  EP=$2 bash scripts/phase_split/run_skill_library.sh robotwin "$1"
  local L=data/entry_process/skill_library/$1/$E/$TAG/skill_library.json
  [ -f "$L" ] && $PY scripts/phase_split/skill_qa_pack.py --library "$L" --out data/entry_process/skill_qa/$1/$E \
      > /dev/null 2>&1
}
export -f one; export PY
printf '%s\n' "${PAIRS[@]}" | xargs -P "$JOBS" -I{} bash -c 'one "$@"' _ {}
pkill -INT -P $SERVER 2>/dev/null; kill -INT $SERVER 2>/dev/null; sleep 15; pkill -f "vllm serve Qwen/Qwen3.8-27B" 2>/dev/null
$PY scripts/phase_split/skill_library_summary.py --tag "$TAG" --tasks "${TASKS[@]}" \
    | tee logs/phase_split/skill_library_summary_${TAG}.txt
echo BATCH_DONE "$(date)"
