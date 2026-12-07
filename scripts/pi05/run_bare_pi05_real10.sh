#!/usr/bin/env bash
# Bare pi0.5 (LoRA) on the FIRST 10 real teleop demos (user, 2026-12-05). Same split as the 10-demo skill models
# (place_mug_cardbox_real_q38r10_*): train = episodes 0-7, val = episode 8, test = episode 9, so bare and
# decomposition can be compared on the same held-out demos. Same export recipe as bare_vla_real24
# (scripts/smolvla/run_bare_real.sh): whole demos (--full-episode), world frame, wrist + head, continuous gripper,
# 15 Hz, soft-pad max opening; then scripts/pi05/run_bare_pi05.sh (10k LoRA steps, offline eval on val / test).
#
# Server, entry-VLA root, inside tmux:
#   GPU=1 bash scripts/pi05/run_bare_pi05_real10.sh            # STAGES="export train eval" (default)
#   DRY=1 GPU=1 bash scripts/pi05/run_bare_pi05_real10.sh      # export + training config check only (no weights)
#   STEPS=20000 ...                                            # other step count (default 10000)
set -uo pipefail
STAGES=${STAGES:-export train eval}; STEPS=${STEPS:-10000}
LAYOUT=data/entry_process/real_dual_arm/robotwin_layout; TASK=place_mug_cardbox_real; TAG=qwen38_contact_radius_10cm
OPENPI=~/ws_tony/openpi/.venv/bin/python
BASE=bare_vla_real10                              # LeRobot repos local/${BASE}_{train,val,test}
EXP=real10_s${STEPS}_lora; OUT=runs/pi05/bare_vla; LOG=$OUT/logs/$EXP
mkdir -p "$LOG"
fail() { echo "FAILED: $* $(date)" | tee -a "$LOG/failed"; exit 1; }
echo "$(date) STAGES=$STAGES STEPS=$STEPS GPU=${GPU:-0}"

if [[ " $STAGES " == *" export "* ]]; then
  # 1) three exports: the split is by episode (val 8, test 9); --max-train-eps 8 keeps train episodes 0-7
  #    (numeric order); --max-frames 0 = no length cap (real demos are 300-610 frames)
  for sp in train val test; do
    HF_LEROBOT_HOME=data/smolvla $OPENPI scripts/pi05/export_pi05_skill_lerobot.py --libraries $LAYOUT/libraries \
      --tag $TAG --states $LAYOUT/states --tasks $TASK --val-eps 8 --test-eps 9 --max-train-eps 8 \
      --cameras wrist,head --frame world --full-episode --max-frames 0 --finger-max-opening 0.0387 \
      --gripper-cmd continuous --step-s 0.0667 --fps 15 \
      --split $sp --repo-id "local/${BASE}_$sp" > "$LOG/export_$sp.log" 2>&1 || fail "export $sp"
    echo "$(date +%T) export $sp: $(tail -1 "$LOG/export_$sp.log" | cut -c1-200)"
  done
fi

# 2) training + offline eval: the generic bare pi0.5 runner (norm stats from the train export only)
ST=""; for s in train eval; do [[ " $STAGES " == *" $s "* ]] && ST="$ST $s"; done
[ -z "$ST" ] && exit 0
STAGES="$ST" REPO=local/${BASE}_train CFG=pi05_bare_real EXP=$EXP STEPS=$STEPS LORA=1 OUT=$OUT \
  EVAL_SPLITS="val=local/${BASE}_val test=local/${BASE}_test" MEM=${MEM:-0.85} \
  bash scripts/pi05/run_bare_pi05.sh || fail "run_bare_pi05"
