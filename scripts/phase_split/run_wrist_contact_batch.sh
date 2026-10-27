#!/usr/bin/env bash
# Observation-only contact (wrist depth ROI + gripper state) vs simulator contacts, on RoboTwin episodes that already
# have Stage 1 output (server, from the entry-VLA root, inside tmux; no VLM calls):
#   1. replay with wrist depth (replay_object_states.py --wrist-depth) -> data/entry_process/robotwin_wrist/<task>/<ep>
#   2. estimated signals (wrist_contact_signals.py)                     -> data/entry_process/wrist_signals/<task>/<ep>
#   3. Stage 2 twice from the same Stage 1 output, current code, no Stage 3, no media:
#      simulator contacts -> data/entry_process/skill_library_s2gt, estimate -> data/entry_process/skill_library_wrist
#   4. compare_contact_estimate.py -> logs/phase_split/wrist_contact_compare.{txt,json}
#   bash scripts/phase_split/run_wrist_contact_batch.sh
# Env: TASKS (default: every task with Stage 1 output), EPS ("0 1 ... 19"), JOBS (4), GPU (1), STRIDE (2), TAG, REDO=1,
#      DRY=1 (list what would run and exit).
set -uo pipefail
TAG=${TAG:-qwen38_skill_v1}; JOBS=${JOBS:-4}; GPU=${GPU:-1}; STRIDE=${STRIDE:-2}; EPS=${EPS:-$(seq 0 19)}
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
CFG=demo_robodojo_fr3duo
TASKS=${TASKS:-$(ls data/entry_process/skill_coarse | while read t; do [ -d data/raw/robotwin/$CFG/$t ] && echo $t; done)}
mkdir -p logs/phase_split/wrist
JOBLIST=()
for t in $TASKS; do
  for i in $EPS; do
    E=$(printf episode_%07d "$i")
    [ -f data/entry_process/skill_coarse/$t/$E/$TAG.json ] || continue
    [ "${REDO:-0}" != 1 ] && [ -f data/entry_process/skill_library_wrist/$t/$E/$TAG/skill_library.json ] && continue
    JOBLIST+=("$t $i")
  done
done
echo "${#JOBLIST[@]} episodes to do ($(date))"
[ "${DRY:-0}" = 1 ] && { printf '  %s\n' "${JOBLIST[@]}" | head -30; exit 0; }
one() {
  local t=$1 i=$2 E; E=$(printf episode_%07d "$i")
  local R=data/entry_process/robotwin_wrist/$t/$E W=data/entry_process/wrist_signals/$t/$E
  local C=data/entry_process/skill_coarse/$t/$E/$TAG.json L=logs/phase_split/wrist/${t}_$E.log
  if [ ! -f "$R/wrist_depth.npz" ] || [ "${REDO:-0}" = 1 ]; then
    CUDA_VISIBLE_DEVICES=$GPU $PY scripts/robotwin/replay_object_states.py --robotwin-root ext/RoboTwin --task "$t" \
        --config $CFG --episode "$i" --out "$R" --wrist-depth "$STRIDE" > "$L" 2>&1 || { echo "$t $E replay failed"; return; }
  fi
  $PY scripts/phase_split/wrist_contact_signals.py --replay "$R" --out "$W" >> "$L" 2>&1 || { echo "$t $E signals failed"; return; }
  $PY scripts/phase_split/skill_refine.py --coarse "$C" --states data/entry_process/robotwin_states/$t/$E \
      --out data/entry_process/skill_library_s2gt/$t/$E/$TAG --no-media >> "$L" 2>&1 || { echo "$t $E gt stage 2 failed"; return; }
  $PY scripts/phase_split/skill_refine.py --coarse "$C" --signals "$W" \
      --out data/entry_process/skill_library_wrist/$t/$E/$TAG --no-media >> "$L" 2>&1 || { echo "$t $E est stage 2 failed"; return; }
  echo "=== $t $E done $(date +%T)"
}
export -f one; export PY TAG GPU STRIDE CFG REDO
printf '%s\n' "${JOBLIST[@]}" | xargs -P "$JOBS" -I{} bash -c 'one $@' _ {}
$PY scripts/phase_split/compare_contact_estimate.py --tag "$TAG" --out logs/phase_split/wrist_contact_compare
echo WRIST_DONE "$(date)"
