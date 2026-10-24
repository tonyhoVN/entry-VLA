#!/usr/bin/env bash
# Three-stage demo decomposition for RoboTwin episodes (server, from the entry-VLA root):
#   videos -> Stage 1 VLM coarse actions -> replay signals -> Stage 2 event split -> Stage 3 VLM check.
# MODE=per_arm (default): one video per arm (fixed view + that arm's wrist camera), Stage 1 coarse_v2_arm and Stage 3
#   questions per arm, so the VLM never has to name left / right; MODE=multiview: one 3-panel video, coarse_v2.
# The VLM server must already run (scripts/phase_split/serve_vlm.sh serve qwen38_27b, tmux).
#
#   bash scripts/phase_split/run_decomposition.sh hanging_mug blocks_ranking_rgb place_dual_shoes
# Env: EP (episode index, default 0), CONFIG (RoboTwin config, demo_robodojo_fr3duo), BACKEND (qwen38), TAG (run name),
#      BASE_URL (http://localhost:8000/v1), FPS (Stage 1 sampling rate, 3), GPU (replay, 1),
#      MASKS=1: videos with per-arm URDF tints (configs/arm_masks.yaml) in robotwin_views_masked/, TAG suffix _masked.
set -uo pipefail
EP=${EP:-0}; CONFIG=${CONFIG:-demo_robodojo_fr3duo}; BACKEND=${BACKEND:-qwen38}; MODE=${MODE:-per_arm}; MASKS=${MASKS:-0}
VIEWS=robotwin_views; MV=(); SUF=""
[ "$MASKS" = 1 ] && { VIEWS=robotwin_views_masked; MV=(--arm-masks); SUF=_masked; }
[ "$MODE" = per_arm ] && TAG=${TAG:-qwen38_27b_v2arm$SUF} || TAG=${TAG:-qwen38_27b_v2$SUF}
BASE_URL=${BASE_URL:-http://localhost:8000/v1}; FPS=${FPS:-3}; GPU=${GPU:-1}
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
E=$(printf "episode_%07d" "$EP")
mkdir -p logs/phase_split
for t in "$@"; do
  RAW=data/raw/robotwin/$CONFIG/$t/fr3_duo
  V=data/entry_process/$VIEWS/$t/$E; ST=data/entry_process/robotwin_states/$t/$E
  C=data/entry_process/robotwin_coarse/$t/$E; F=data/entry_process/robotwin_fine/$t/$E/$TAG
  LOG=logs/phase_split/decomposition_${t}_${E}_${TAG}.log
  echo "=== $t $E $(date)" | tee "$LOG"
  [ -f "$V/multiview.mp4" ] || $PY scripts/robotwin/make_multiview_video.py --hdf5 "$RAW/data/$E.hdf5" "${MV[@]}" \
      --out "$V/multiview.mp4" >> "$LOG" 2>&1 || { echo "multiview failed"; continue; }
  for arm in left right; do
    [ -f "$V/arm_$arm.mp4" ] || $PY scripts/robotwin/make_multiview_video.py --hdf5 "$RAW/data/$E.hdf5" --arm $arm \
        "${MV[@]}" --out "$V/arm_$arm.mp4" >> "$LOG" 2>&1 || { echo "arm video failed"; continue 2; }
  done
  [ -f "$ST/states.npz" ] || CUDA_VISIBLE_DEVICES=$GPU PATH=$(dirname "$PY"):$PATH $PY scripts/robotwin/replay_object_states.py \
      --robotwin-root ext/RoboTwin --task "$t" --config "$CONFIG" --episode "$EP" --out "$ST" >> "$LOG" 2>&1 \
      || { echo "replay failed"; continue; }
  if [ "$MODE" = per_arm ]; then
    IN=(--arm-video "left=$V/arm_left.mp4" --arm-video "right=$V/arm_right.mp4")
  else
    IN=(--video "$V/multiview.mp4" --prompt-version coarse_v2 --context-file "$V/multiview.json")
  fi
  $PY scripts/phase_split/video_language_segment.py "${IN[@]}" \
      --instruction-json "$RAW/instruction/$E.json" --backend "$BACKEND" --base-url "$BASE_URL" --sample-fps "$FPS" \
      --output "$C/$TAG.json" --clips sampling.max_side=960 >> "$LOG" 2>&1 || { echo "stage 1 failed"; continue; }
  $PY scripts/phase_split/event_phase_split.py --coarse "$C/$TAG.json" --states "$ST" --out "$F" --clips >> "$LOG" 2>&1 \
      || { echo "stage 2 failed"; continue; }
  for arm in left right; do  # Stage 3 on wrist-only clips (fewer arm / object confusions than HEAD + WRIST)
    [ -f "$V/wrist_$arm.mp4" ] || $PY scripts/robotwin/make_multiview_video.py --hdf5 "$RAW/data/$E.hdf5" --arm $arm \
        "${MV[@]}" --wrist-only --out "$V/wrist_$arm.mp4" >> "$LOG" 2>&1
  done
  VER=(); [ "$MODE" = per_arm ] && VER=(--arm-video "left=$V/wrist_left.mp4" --arm-video "right=$V/wrist_right.mp4")
  $PY scripts/phase_split/verify_segments_vlm.py --event "$F/event_segments.json" --base-url "$BASE_URL" "${VER[@]}" \
      >> "$LOG" 2>&1 || { echo "stage 3 failed"; continue; }
  echo "=== $t done $(date)" | tee -a "$LOG"
done
