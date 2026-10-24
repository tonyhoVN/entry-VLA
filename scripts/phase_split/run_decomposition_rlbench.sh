#!/usr/bin/env bash
# Three-stage decomposition for bimanual RLBench / DualRLBench episodes (server, from the entry-VLA root):
#   signals (peract2 env: RGB-D + masks + low-dim) -> per-arm videos -> Stage 1 VLM (coarse_v2_arm) ->
#   Stage 2 event split (--signals) -> Stage 3 VLM check on wrist-only clips.
# The VLM server must already run (scripts/phase_split/serve_vlm.sh serve qwen38_27b, tmux).
#
#   bash scripts/phase_split/run_decomposition_rlbench.sh right_pick_up_cup right_close_box ...
# Env: ROOT (episodes, data/raw/dual_rlbench_eval), EP (episode0), ROBOT_IDS (scene robot-id JSON), BACKEND (qwen38),
#      TAG (qwen38_27b_v2arm), BASE_URL, FPS (Stage 1 sampling rate, 3),
#      MASKS=1: videos with per-arm URDF tints (configs/arm_masks.yaml) in rlbench_views_masked/, TAG suffix _masked.
set -uo pipefail
ROOT=${ROOT:-data/raw/dual_rlbench_eval}; EP=${EP:-episode0}; BACKEND=${BACKEND:-qwen38}; MASKS=${MASKS:-0}
VIEWS=rlbench_views; VOPT=(); SUF=""
[ "$MASKS" = 1 ] && { VIEWS=rlbench_views_masked; SUF=_masked; }
TAG=${TAG:-qwen38_27b_v2arm$SUF}
ROBOT_IDS=${ROBOT_IDS:-data/entry_process/rlbench_signals/robot_ids_dual_rlbench_fr3duo_v2.json}
BASE_URL=${BASE_URL:-http://localhost:8000/v1}; FPS=${FPS:-3}
PYR=${PYR:-$HOME/miniconda3/envs/peract2/bin/python}; PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
mkdir -p logs/phase_split
for t in "$@"; do
  E=$ROOT/$t/all_variations/episodes/$EP
  S=data/entry_process/rlbench_signals/$t/$EP; V=data/entry_process/$VIEWS/$t/$EP
  C=data/entry_process/rlbench_coarse/$t/$EP; F=data/entry_process/rlbench_fine/$t/$EP/$TAG
  LOG=logs/phase_split/decomposition_rlbench_${t}_${EP}_${TAG}.log
  echo "=== $t $EP $(date)" | tee "$LOG"
  RI=(); [ -f "$ROBOT_IDS" ] && RI=(--robot-ids "$ROBOT_IDS")
  [ -f "$S/signals.npz" ] || $PYR scripts/phase_split/extract_rlbench_signals.py --episode "$E" --out "$S" "${RI[@]}" \
      >> "$LOG" 2>&1 || { echo "signals failed"; continue; }
  if [ "$MASKS" = 1 ]; then
    [ -f "$V/kinematics.npz" ] || $PYR scripts/phase_split/export_rlbench_kinematics.py --episode "$E" --out "$V" --depth \
        >> "$LOG" 2>&1 || { echo "kinematics failed"; continue; }
    VOPT=(--arm-masks --kinematics "$V")
  fi
  [ -f "$V/wrist_right.mp4" ] || $PY scripts/phase_split/make_rlbench_arm_videos.py --episode "$E" --signals "$S" \
      --out "$V" "${VOPT[@]}" >> "$LOG" 2>&1 || { echo "videos failed"; continue; }
  INSTR=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['instructions'][0])" "$S/signals.json")
  $PY scripts/phase_split/video_language_segment.py --arm-video "left=$V/arm_left.mp4" --arm-video "right=$V/arm_right.mp4" \
      --instruction "$INSTR" --backend "$BACKEND" --base-url "$BASE_URL" --sample-fps "$FPS" \
      --output "$C/$TAG.json" --clips >> "$LOG" 2>&1 || { echo "stage 1 failed"; continue; }
  $PY scripts/phase_split/event_phase_split.py --coarse "$C/$TAG.json" --signals "$S" --out "$F" --clips >> "$LOG" 2>&1 \
      || { echo "stage 2 failed"; continue; }
  $PY scripts/phase_split/verify_segments_vlm.py --event "$F/event_segments.json" --base-url "$BASE_URL" \
      --arm-video "left=$V/wrist_left.mp4" --arm-video "right=$V/wrist_right.mp4" >> "$LOG" 2>&1 \
      || { echo "stage 3 failed"; continue; }
  echo "=== $t done $(date)" | tee -a "$LOG"
done
