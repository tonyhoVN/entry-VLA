#!/usr/bin/env bash
# Convert + segment every real dual-Franka teleop rosbag in one folder, one bag at a time (a bag is loaded into RAM).
# Per bag: rosbag_real_episode.py (signals, episode, videos; system python + ROS 2) -> skill_plan_manual.py (hand-written
# plan, no VLM) -> skill_refine.py Stage 2 (entry = contact-radius rule). Bags with existing results are skipped
# unless FORCE=1. Run from the repo root:
#   bash scripts/phase_split/real_rosbag_batch.sh data/raw/real_dual_arm/place_mug_cardbox \
#       data/entry_process/real_dual_arm/place_mug_cardbox "Put mug inside cardbox"
# Env: RADIUS (m, default 0.10), RELEASE_STILL (s, default 1.0), PY (conda python for Stage 2), FORCE, DRY_RUN=1.
set -uo pipefail
RAW=${1:?raw folder with one rosbag per subfolder}
OUT=${2:?output root}
INSTR=${3:?task instruction}
RADIUS=${RADIUS:-0.10}
RELEASE_STILL=${RELEASE_STILL:-1.0}
PY=${PY:-$HOME/anaconda3/envs/entryvla/bin/python}
LIB=manual_plan_contact_radius_$(python3 -c "print(round($RADIUS * 100))")cm   # e.g. ..._10cm
mkdir -p "$OUT"
LOG="$OUT/batch_$(date +%Y%m%d_%H%M%S).log"
echo "raw=$RAW out=$OUT instruction='$INSTR' radius=$RADIUS release_still=$RELEASE_STILL lib=$LIB" | tee "$LOG"
for BAG in "$RAW"/*/; do
  BAG=${BAG%/}; NAME=$(basename "$BAG"); E="$OUT/$NAME"
  [ -f "$BAG/metadata.yaml" ] || { echo "skip $NAME: no metadata.yaml" | tee -a "$LOG"; continue; }
  if [ -z "${FORCE:-}" ] && [ -f "$E/skill_library/$LIB/skill_library.json" ]; then
    echo "skip $NAME: done" | tee -a "$LOG"; continue
  fi
  echo "== $NAME $(date +%T)" | tee -a "$LOG"
  if [ -n "${DRY_RUN:-}" ]; then echo "  (dry run)"; continue; fi
  # 1) bag -> signal cache, episode.npz, per-arm videos (needs ROS 2 for rosbag2_py)
  if [ -n "${FORCE:-}" ] || [ ! -f "$E/signals/signals.npz" ]; then
    ( set +u; source /opt/ros/humble/setup.bash && python3 scripts/phase_split/rosbag_real_episode.py --bag "$BAG" --out "$E" \
        --arm-masks ) >> "$LOG" 2>&1 || { echo "  FAILED conversion (see $LOG)" | tee -a "$LOG"; continue; }
  fi
  # 2) hand-written plan (Stage 0/1 stand-in): pick up the mug, then put it inside the cardbox; arm chosen by physics
  "$PY" scripts/phase_split/skill_plan_manual.py --instruction "$INSTR" \
      --skill pick_up:any:mug --skill place:any:mug:cardbox \
      --vla-instruction "pick up the mug" --vla-instruction "put the mug inside the cardbox" \
      --arm-video left="$E/views/arm_left.mp4" --arm-video right="$E/views/arm_right.mp4" \
      --output "$E/skill_coarse/manual.json" >> "$LOG" 2>&1 || { echo "  FAILED plan" | tee -a "$LOG"; continue; }
  # 3) Stage 2: physical grounding + phases, entry = TCP within RADIUS of its contact / release position
  "$PY" scripts/phase_split/skill_refine.py --coarse "$E/skill_coarse/manual.json" --signals "$E/signals" \
      --out "$E/skill_library/$LIB" refine.release_still_max_s="$RELEASE_STILL" \
      refine.entry_mode=contact_radius refine.contact_radius_m="$RADIUS" 2>&1 | tee -a "$LOG" | grep -E "^S[0-9]" \
      || echo "  FAILED Stage 2 (see $LOG)" | tee -a "$LOG"
done
echo "done $(date +%T); log $LOG" | tee -a "$LOG"
