#!/usr/bin/env bash
# Skill-library decomposition (server, from the entry-VLA root): Stage 0 plan + Stage 1 per-arm skill segmentation
# (skill_segment.py, tinted fixed view + wrist per arm) -> Stage 2 phases + Stage 3 check (skill_refine.py --verify).
# Reuses the tinted videos and signals of run_decomposition*.sh with MASKS=1 (made here when missing).
# The VLM server must already run (GPU=1 scripts/phase_split/serve_vlm.sh serve qwen38_27b).
#
#   bash scripts/phase_split/run_skill_library.sh robotwin hanging_mug blocks_ranking_rgb place_dual_shoes
#   bash scripts/phase_split/run_skill_library.sh rlbench right_open_box right_pick_up_cup ...
# Env: TAG (qwen38_skill_v1), BASE_URL, EP (robotwin index 0 / rlbench episode0), CONFIG (RoboTwin config).
set -uo pipefail
DS=$1; shift
TAG=${TAG:-qwen38_skill_v1}; BASE_URL=${BASE_URL:-http://localhost:8000/v1}
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
export PATH=$(dirname "$PY"):$PATH
mkdir -p logs/phase_split
for t in "$@"; do
  if [ "$DS" = robotwin ]; then
    E=$(printf "episode_%07d" "${EP:-0}"); CONFIG=${CONFIG:-demo_robodojo_fr3duo}
    RAW=data/raw/robotwin/$CONFIG/$t/fr3_duo; V=data/entry_process/robotwin_views_masked/$t/$E
    SIG=(--states data/entry_process/robotwin_states/$t/$E); INSTR=(--instruction-json "$RAW/instruction/$E.json")
    for arm in left right; do
      [ -f "$V/arm_$arm.mp4" ] || $PY scripts/robotwin/make_multiview_video.py --hdf5 "$RAW/data/$E.hdf5" --arm $arm \
          --arm-masks --out "$V/arm_$arm.mp4" > /dev/null || { echo "$t video failed"; continue 2; }
    done
  else
    E=${EP:-episode0}; V=data/entry_process/rlbench_views_masked/$t/$E; S=data/entry_process/rlbench_signals/$t/$E
    [ -f "$V/arm_right.mp4" ] || { echo "$t: run MASKS=1 run_decomposition_rlbench.sh first (videos)"; continue; }
    SIG=(--signals "$S")
    INSTR=(--instruction "$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['instructions'][0])" "$S/signals.json")")
  fi
  C=data/entry_process/skill_coarse/$t/$E/$TAG.json; F=data/entry_process/skill_library/$t/$E/$TAG
  LOG=logs/phase_split/skill_library_${t}_${E}_${TAG}.log
  echo "=== $t $E $(date)" | tee "$LOG"
  $PY scripts/phase_split/skill_segment.py --arm-video "left=$V/arm_left.mp4" --arm-video "right=$V/arm_right.mp4" \
      "${INSTR[@]}" --base-url "$BASE_URL" --output "$C" >> "$LOG" 2>&1 || { echo "$t stage 0/1 failed"; continue; }
  $PY scripts/phase_split/skill_refine.py --coarse "$C" "${SIG[@]}" --out "$F" --verify --base-url "$BASE_URL" \
      >> "$LOG" 2>&1 || { echo "$t stage 2/3 failed"; continue; }
  echo "=== $t done $(date)" | tee -a "$LOG"
done
