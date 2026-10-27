#!/usr/bin/env bash
# Timeline, contact sheet and per-skill clips for the simulator-contact Stage 2 libraries of run_wrist_contact_batch.sh
# (made there with --no-media), for checking by eye. Re-runs skill_refine.py on the same Stage 1 output without
# --no-media: deterministic, no VLM calls, skill_library.json comes out unchanged (server, entry-VLA root, tmux):
#   bash scripts/phase_split/run_s2gt_media.sh
# Env: TASKS (default: every task in skill_library_s2gt), EPS ("0 1 ... 19"), JOBS (4), TAG, REDO=1, DRY=1.
set -uo pipefail
TAG=${TAG:-qwen38_skill_v1}; JOBS=${JOBS:-4}; EPS=${EPS:-$(seq 0 19)}
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
LIB=data/entry_process/skill_library_s2gt
TASKS=${TASKS:-$(ls $LIB)}
mkdir -p logs/phase_split/s2gt_media
JOBLIST=()
for t in $TASKS; do
  for i in $EPS; do
    E=$(printf episode_%07d "$i")
    [ -f $LIB/$t/$E/$TAG/skill_library.json ] || continue
    [ "${REDO:-0}" != 1 ] && [ -f $LIB/$t/$E/$TAG/timeline.png ] && continue
    JOBLIST+=("$t $E")
  done
done
echo "${#JOBLIST[@]} libraries to do ($(date))"
[ "${DRY:-0}" = 1 ] && { printf '  %s\n' "${JOBLIST[@]}" | head -30; exit 0; }
one() {
  local t=$1 E=$2
  $PY scripts/phase_split/skill_refine.py --coarse data/entry_process/skill_coarse/$t/$E/$TAG.json \
      --states data/entry_process/robotwin_states/$t/$E --out $LIB/$t/$E/$TAG \
      > logs/phase_split/s2gt_media/${t}_$E.log 2>&1 && echo "=== $t $E done $(date +%T)" || echo "$t $E failed"
}
export -f one; export PY TAG LIB
printf '%s\n' "${JOBLIST[@]}" | xargs -P "$JOBS" -I{} bash -c 'one $@' _ {}
echo S2GT_MEDIA_DONE "$(date)"
