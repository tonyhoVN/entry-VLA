#!/usr/bin/env bash
# Ground-truth skill decomposition of a RoboTwin demo set (server, from the entry-VLA root, inside tmux), e.g. the
# soft-finger fr3-duo-soft demos. Per finished episode:
#   1. replay with simulator state + contacts (replay_object_states.py)  -> <ROOT>/robotwin_states/<task>/<ep>
#   2. tinted per-arm videos (make_multiview_video.py --arm-masks)       -> <ROOT>/robotwin_views_masked/<task>/<ep>
#   3. Stage 0 + 1 coarse skills (skill_segment.py, model BACKEND)        -> <ROOT>/skill_coarse/<task>/<ep>/<TAG>.json
#   4. Stage 2 on simulator contacts (skill_refine.py --states)           -> <ROOT>/skill_library_s2gt/<task>/<ep>/<TAG>
# With WRIST=1 the replay also saves wrist depth, and from the SAME Stage 1 output:
#   5. observation-only contact signals (wrist_contact_signals.py)          -> <ROOT>/wrist_signals/<task>/<ep>
#   6. Stage 2 on the estimate (skill_refine.py --signals)                  -> <ROOT>/skill_library_wrist/<task>/<ep>/<TAG>
#   7. contact + gripper figure (plot_wrist_contact.py)                     -> <ROOT>/wrist_signals/<task>/<ep>/contact_gripper.png
#   and at the end compare_contact_estimate.py                              -> logs/phase_split/wrist_contact_compare_<NS>.{txt,json}
# No Stage 3 (labels are 'grounded' / 'no_physical_event'), as for the rigid fr3-duo skill_library_s2gt.
# ROOT = data/entry_process/<NS>, separate from the rigid fr3-duo outputs. Steps whose output exists are skipped.
# Episodes still being collected are skipped (no HDF5 / instruction yet, or the HDF5 changed in the last 2 minutes).
#
#   bash scripts/phase_split/run_skill_library_gt.sh                       # all soft tasks, episodes 0-19, Qwen3.8
#   TASKS=hanging_mug EPS=0 BACKEND=deepseek bash scripts/phase_split/run_skill_library_gt.sh
#   DATASET=demo_custom_fr3duo_soft TASKS=place_mug_cardbox WRIST=1 bash scripts/phase_split/run_skill_library_gt.sh
# Env: CONFIG (demo_robodojo_fr3duo_soft), DATASET (data/raw/robotwin folder holding the demos, default CONFIG; e.g.
#      demo_custom_fr3duo_soft after collect_robodojo_fr3duo.sh DATASET=...), NS (fr3duo_soft),
#      TASKS (default: every task folder of DATASET; if set, the comparison covers only these tasks and its output
#      name ends in _<tasks>),
#      EPS ("0 1 ... 19"), BACKEND (qwen38: needs serve_vlm.sh serve qwen38_27b; deepseek: needs $DEEPSEEK_API_KEY),
#      TAG (<BACKEND>_skill_v1), BASE_URL (qwen38 server, http://localhost:8000/v1), GPU (replay, 1), JOBS (2),
#      MEDIA (1: timeline, contact sheet, skill clips), REDO=1 (redo every step), DRY=1 (list episodes and exit),
#      WRIST (0; 1 = steps 5-7), STRIDE (wrist depth pixel stride, 2), WRIST_OVERRIDES (key=value overrides of
#      configs/event_segment.yaml for wrist_contact_signals.py, e.g. "wrist_depth.tip_m=0.03"),
#      LIB_TAG (Stage 2 library folder name, default TAG; Stage 1 output keeps TAG), REFINE_OVERRIDES (key=value
#      overrides of configs/skill_library.yaml for Stage 2, e.g. the fixed 10 cm entry (2026-12-09):
#      LIB_TAG=qwen38_contact_radius_10cm REFINE_OVERRIDES="refine.entry_mode=contact_radius refine.contact_radius_m=0.10").
set -uo pipefail
CONFIG=${CONFIG:-demo_robodojo_fr3duo_soft}; NS=${NS:-fr3duo_soft}; BACKEND=${BACKEND:-qwen38}
TAG=${TAG:-${BACKEND}_skill_v1}; BASE_URL=${BASE_URL:-http://localhost:8000/v1}; GPU=${GPU:-1}; JOBS=${JOBS:-2}
MEDIA=${MEDIA:-1}; EPS=${EPS:-$(seq 0 19)}; WRIST=${WRIST:-0}; STRIDE=${STRIDE:-2}; WRIST_OVERRIDES=${WRIST_OVERRIDES:-}
LIB_TAG=${LIB_TAG:-$TAG}; REFINE_OVERRIDES=${REFINE_OVERRIDES:-}
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
export PATH=$(dirname "$PY"):$PATH
DATASET=${DATASET:-$CONFIG}; ROOT=data/entry_process/$NS; RAWC=data/raw/robotwin/$DATASET
[ -d "$RAWC" ] || { echo "no $RAWC"; exit 1; }
CMP_OUT=logs/phase_split/wrist_contact_compare_$NS; CMP_TASKS=()
if [ -n "${TASKS:-}" ]; then read -ra CMP_TASKS <<< "$TASKS"; CMP_OUT=${CMP_OUT}_$(IFS=+; echo "${CMP_TASKS[*]}"); fi
TASKS=${TASKS:-$(ls "$RAWC")}
mkdir -p logs/phase_split/gt_$NS
JOBLIST=()
for t in $TASKS; do
  D=$(ls -d "$RAWC/$t"/*/data 2>/dev/null | head -1); [ -n "$D" ] || continue
  RAW=$(dirname "$D")
  for i in $EPS; do
    E=$(printf episode_%07d "$i")
    [ -f "$RAW/data/$E.hdf5" ] && [ -f "$RAW/instruction/$E.json" ] || continue
    [ -n "$(find "$RAW/data/$E.hdf5" -mmin -2)" ] && continue          # still being written
    LIB=skill_library_s2gt; [ "$WRIST" = 1 ] && LIB=skill_library_wrist
    [ "${REDO:-0}" != 1 ] && [ -f "$ROOT/$LIB/$t/$E/$LIB_TAG/skill_library.json" ] && continue
    JOBLIST+=("$t $i $RAW")
  done
done
echo "${#JOBLIST[@]} episodes to do: $RAWC (config $CONFIG) -> $ROOT, Stage 1 $BACKEND ($TAG), $(date)"
[ "${DRY:-0}" = 1 ] && { printf '  %s\n' "${JOBLIST[@]}" | head -40; [ "$WRIST" = 1 ] && echo "compare -> $CMP_OUT"; exit 0; }
[ "$BACKEND" = deepseek ] && [ -z "${DEEPSEEK_API_KEY:-}" ] && { echo "set DEEPSEEK_API_KEY"; exit 1; }
one() {
  local t=$1 i=$2 RAW=$3 E; E=$(printf episode_%07d "$i")
  local ST=$ROOT/robotwin_states/$t/$E V=$ROOT/robotwin_views_masked/$t/$E
  local C=$ROOT/skill_coarse/$t/$E/$TAG.json F=$ROOT/skill_library_s2gt/$t/$E/$LIB_TAG L=logs/phase_split/gt_$NS/${t}_$E.log
  local new=${REDO:-0}
  local wd=(); [ "$WRIST" = 1 ] && wd=(--wrist-depth "$STRIDE")
  if [ ! -f "$ST/states.npz" ] || { [ "$WRIST" = 1 ] && [ ! -f "$ST/wrist_depth.npz" ]; } || [ "$new" = 1 ]; then
    CUDA_VISIBLE_DEVICES=$GPU $PY scripts/robotwin/replay_object_states.py --robotwin-root ext/RoboTwin --task "$t" \
        --config "$CONFIG" --save-path "$RAW" --episode "$i" --out "$ST" "${wd[@]}" > "$L" 2>&1 || { echo "$t $E replay failed ($L)"; return; }
  fi
  for arm in left right; do
    if [ ! -f "$V/arm_$arm.mp4" ] || [ "$new" = 1 ]; then
      $PY scripts/robotwin/make_multiview_video.py --hdf5 "$RAW/data/$E.hdf5" --arm $arm --arm-masks \
          --out "$V/arm_$arm.mp4" >> "$L" 2>&1 || { echo "$t $E video failed ($L)"; return; }
    fi
  done
  if [ ! -f "$C" ] || [ "$new" = 1 ]; then
    $PY scripts/phase_split/skill_segment.py --arm-video "left=$V/arm_left.mp4" --arm-video "right=$V/arm_right.mp4" \
        --instruction-json "$RAW/instruction/$E.json" --backend "$BACKEND" --base-url "$BS_URL" --output "$C" \
        >> "$L" 2>&1 || { echo "$t $E stage 0/1 failed ($L)"; return; }
  fi
  local media=(); [ "$MEDIA" = 1 ] || media=(--no-media)
  $PY scripts/phase_split/skill_refine.py --coarse "$C" --states "$ST" --out "$F" "${media[@]}" $REFINE_OVERRIDES \
      >> "$L" 2>&1 || { echo "$t $E stage 2 failed ($L)"; return; }
  if [ "$WRIST" = 1 ]; then
    local W=$ROOT/wrist_signals/$t/$E
    $PY scripts/phase_split/wrist_contact_signals.py --replay "$ST" --out "$W" $WRIST_OVERRIDES \
        >> "$L" 2>&1 || { echo "$t $E wrist signals failed ($L)"; return; }
    $PY scripts/phase_split/skill_refine.py --coarse "$C" --signals "$W" --out "$ROOT/skill_library_wrist/$t/$E/$TAG" \
        "${media[@]}" >> "$L" 2>&1 || { echo "$t $E estimate stage 2 failed ($L)"; return; }
    $PY scripts/phase_split/plot_wrist_contact.py --signals "$W" --states "$ST" --gt-lib "$F" \
        --est-lib "$ROOT/skill_library_wrist/$t/$E/$TAG" --out "$W/contact_gripper.png" \
        >> "$L" 2>&1 || echo "$t $E figure failed ($L)"
  fi
  echo "=== $t $E done $(date +%T)"
}
# deepseek is hosted: its base_url comes from configs/video_segment.yaml, not the local server's
BS_URL=$BASE_URL; [ "$BACKEND" = deepseek ] && BS_URL=https://api.deepseek.com/v1
export -f one; export PY TAG LIB_TAG REFINE_OVERRIDES GPU CONFIG NS ROOT BACKEND BS_URL MEDIA REDO WRIST STRIDE WRIST_OVERRIDES
printf '%s\n' "${JOBLIST[@]}" | xargs -P "$JOBS" -I{} bash -c 'one $@' _ {}
[ "$WRIST" = 1 ] && $PY scripts/phase_split/compare_contact_estimate.py --tag "$TAG" --gt-lib $ROOT/skill_library_s2gt \
    --est-lib $ROOT/skill_library_wrist --states $ROOT/robotwin_states --signals $ROOT/wrist_signals \
    ${CMP_TASKS[@]:+--tasks "${CMP_TASKS[@]}"} --out "$CMP_OUT"
echo GT_DONE "$(date)"
