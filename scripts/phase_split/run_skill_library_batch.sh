#!/usr/bin/env bash
# Unattended skill-library batch for RoboTwin tasks (server, from the entry-VLA root, inside tmux):
#   1. optionally wait until a collection log prints ALL_DONE (scripts/robotwin/collect_robodojo_fr3duo.sh)
#   2. replay + tinted videos for every task (GPU, no model server: PREP_ONLY=1 run_skill_library.sh)
#   3. start Qwen3.8-27B (serve_vlm.sh, GPU), wait until it answers
#   4. Stages 0-3 (run_skill_library.sh) and QA packs (skill_qa_pack.py) per task
#   5. stop the server
#   WAIT_LOG=logs/robotwin/collect_single_fr3duo.log bash scripts/phase_split/run_skill_library_batch.sh task1 task2 ...
# Env: WAIT_LOG (none = no wait), GPU (1), TAG (qwen38_skill_v1).
set -uo pipefail
GPU=${GPU:-1}; TAG=${TAG:-qwen38_skill_v1}; export GPU TAG
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
mkdir -p logs/phase_split
if [ -n "${WAIT_LOG:-}" ]; then
  echo "waiting for ALL_DONE in $WAIT_LOG ($(date))"
  until grep -q ALL_DONE "$WAIT_LOG" 2>/dev/null; do sleep 60; done
  echo "collection finished ($(date))"
fi
PREP_ONLY=1 bash scripts/phase_split/run_skill_library.sh robotwin "$@"
GPU=$GPU bash scripts/phase_split/serve_vlm.sh serve qwen38_27b > logs/phase_split/serve_qwen38_batch.log 2>&1 &
SERVER=$!
for i in $(seq 1 120); do
  curl -s localhost:8000/v1/models | grep -q Qwen && break
  kill -0 $SERVER 2>/dev/null || { echo "server exited; see logs/phase_split/serve_qwen38_batch.log"; exit 1; }
  sleep 10
done
curl -s localhost:8000/v1/models | grep -q Qwen || { echo "server not ready"; kill $SERVER; exit 1; }
bash scripts/phase_split/run_skill_library.sh robotwin "$@"
for t in "$@"; do
  L=$(ls data/entry_process/skill_library/$t/*/$TAG/skill_library.json 2>/dev/null | head -1)
  [ -n "$L" ] && $PY scripts/phase_split/skill_qa_pack.py --library "$L" --out data/entry_process/skill_qa/$t > /dev/null 2>&1
done
pkill -INT -P $SERVER 2>/dev/null; kill -INT $SERVER 2>/dev/null; sleep 15; pkill -f "vllm serve Qwen/Qwen3.8-27B" 2>/dev/null
echo BATCH_DONE "$(date)"
