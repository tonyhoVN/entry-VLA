#!/usr/bin/env bash
# Timeline, contact sheet and per-skill clips for the two Stage 2 libraries of run_wrist_contact_batch.sh (made there
# with --no-media), to compare by eye: s2gt = simulator contacts, wrist = wrist depth ROI + gripper state.
# Re-runs skill_refine.py on the same Stage 1 output and signals without --no-media: deterministic, no VLM calls,
# skill_library.json comes out unchanged (server, entry-VLA root, tmux):
#   WHICH=s2gt bash scripts/phase_split/run_compare_media.sh
#   WHICH=wrist bash scripts/phase_split/run_compare_media.sh
# Env: WHICH (s2gt | wrist), TASKS (default: every task in the library), EPS ("0 1 ... 19"), JOBS (4), TAG, REDO=1,
#      TITLES=1 (only redraw timeline.png via --replot, e.g. after a title change), DRY=1.
set -uo pipefail
TAG=${TAG:-qwen38_skill_v1}; JOBS=${JOBS:-4}; EPS=${EPS:-$(seq 0 19)}
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
WHICH=${WHICH:?set WHICH=s2gt or WHICH=wrist}
case $WHICH in
  s2gt) SIG=data/entry_process/robotwin_states; SIGFLAG=--states ;;
  wrist) SIG=data/entry_process/wrist_signals; SIGFLAG=--signals ;;
  *) echo "WHICH must be s2gt or wrist"; exit 2 ;;
esac
LIB=data/entry_process/skill_library_$WHICH
TASKS=${TASKS:-$(ls $LIB)}
LOGD=logs/phase_split/${WHICH}_media; mkdir -p $LOGD
JOBLIST=()
for t in $TASKS; do
  for i in $EPS; do
    E=$(printf episode_%07d "$i")
    [ -f $LIB/$t/$E/$TAG/skill_library.json ] || continue
    [ "${REDO:-0}" != 1 ] && [ "${TITLES:-0}" != 1 ] && [ -f $LIB/$t/$E/$TAG/timeline.png ] && continue
    JOBLIST+=("$t $E")
  done
done
echo "${#JOBLIST[@]} libraries to do ($(date))"
[ "${DRY:-0}" = 1 ] && { printf '  %s\n' "${JOBLIST[@]}" | head -30; exit 0; }
one() {
  local t=$1 E=$2
  local A=(--coarse data/entry_process/skill_coarse/$t/$E/$TAG.json $SIGFLAG $SIG/$t/$E)
  [ "${TITLES:-0}" = 1 ] && A=(--replot)
  $PY scripts/phase_split/skill_refine.py "${A[@]}" --out $LIB/$t/$E/$TAG > $LOGD/${t}_$E.log 2>&1 && echo "=== $t $E done $(date +%T)" || echo "$t $E failed"
}
export -f one; export PY TAG LIB SIG SIGFLAG LOGD TITLES
printf '%s\n' "${JOBLIST[@]}" | xargs -P "$JOBS" -I{} bash -c 'one $@' _ {}
echo MEDIA_DONE "$WHICH" "$(date)"
