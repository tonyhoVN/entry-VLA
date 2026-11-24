#!/usr/bin/env bash
# Qwen3.8 Stages 0-3 on every processed real teleop bag (after real_rosbag_batch.sh), one bag at a time, local machine.
# Needs the Qwen3.8-27B vLLM server reachable at $URL (server: GPU=0 bash scripts/phase_split/serve_vlm.sh serve
# qwen38_27b; here: ssh -N -L 8000:localhost:8000 hierlab@<server>). Per bag:
#   1) skill_segment.py  Stages 0+1 (task plan + per-arm segmentation)   -> <bag>/skill_coarse/qwen38.json
#   2) skill_refine.py   Stage 2 (physical grounding, contact-radius entry) + Stage 3 (--verify, VLM check)
#                        -> <bag>/skill_library/qwen38_contact_radius_<R>cm/skill_library.json
# Same settings as the 2026-11-19 run of the first 10 bags (radius 0.10 m, release cap 1 s). Bags with a finished
# library are skipped unless FORCE=1. Run from the repo root:
#   bash scripts/phase_split/real_vlm_batch.sh data/entry_process/real_dual_arm/place_mug_cardbox "Put mug inside cardbox"
# Env: URL (default http://localhost:8000/v1), RADIUS, RELEASE_STILL, PY, FORCE, DRY_RUN=1.
set -uo pipefail
OUT=${1:?processed episodes root}
INSTR=${2:?task instruction}
URL=${URL:-http://localhost:8000/v1}
RADIUS=${RADIUS:-0.10}
RELEASE_STILL=${RELEASE_STILL:-1.0}
PY=${PY:-$HOME/anaconda3/envs/entryvla/bin/python}
LIB=qwen38_contact_radius_$(python3 -c "print(round($RADIUS * 100))")cm
for E in "$OUT"/rosbag2_*/; do
  E=${E%/}; NAME=$(basename "$E"); LOG=$E/vlm_qwen38.log
  [ -f "$E/signals/signals.npz" ] || { echo "skip $NAME: not converted"; continue; }
  if [ -z "${FORCE:-}" ] && [ -f "$E/skill_library/$LIB/skill_library.json" ]; then echo "skip $NAME: done"; continue; fi
  echo "== $NAME $(date +%T)"
  [ -n "${DRY_RUN:-}" ] && continue
  # Stages 0+1: the VLM writes the plan and segments each arm's video
  if [ -n "${FORCE:-}" ] || [ ! -f "$E/skill_coarse/qwen38.json" ]; then
    "$PY" scripts/phase_split/skill_segment.py --arm-video left="$E/views/arm_left.mp4" \
      --arm-video right="$E/views/arm_right.mp4" --instruction "$INSTR" --backend qwen38 --base-url "$URL" \
      --output "$E/skill_coarse/qwen38.json" > "$LOG" 2>&1 || { echo "  FAILED stage 0/1 (see $LOG)"; continue; }
  fi
  # Stages 2+3: ground each skill on the measured signals, entry = TCP within RADIUS of contact / release; VLM check
  "$PY" scripts/phase_split/skill_refine.py --coarse "$E/skill_coarse/qwen38.json" --signals "$E/signals" \
    --out "$E/skill_library/$LIB" --verify --base-url "$URL" refine.release_still_max_s="$RELEASE_STILL" \
    refine.entry_mode=contact_radius refine.contact_radius_m="$RADIUS" >> "$LOG" 2>&1 \
    || { echo "  FAILED stage 2/3 (see $LOG)"; continue; }
  grep -E "^S[0-9]+ +[a-z_]+ +mug" "$LOG" | tail -3 | cut -c1-160
done
echo "done $(date +%T)"
