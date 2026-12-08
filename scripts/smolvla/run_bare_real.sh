#!/usr/bin/env bash
# Bare SmolVLA on all real teleop demos (configs/train/bare_vla/real24_s10000_gscont.yaml). Server, entry-VLA root,
# inside tmux, after the layout data/entry_process/real_dual_arm/robotwin_layout is rsync'd:
#
#   bash scripts/smolvla/run_bare_real.sh          # STAGES="export train" (default); DRY=1: dry-run only
#
#   export  data/smolvla/local/bare_vla_real24_train: whole demos (--full-episode), world frame, continuous gripper
#           command, 15 Hz real timing, soft-gripper max opening; --val-eps 999 = nothing held out
#   train   dry-run -> train -> offline eval on the train split (fit check only); runs/smolvla/bare_vla/$NAME/
# Env: NAME (config basename), GPU (overrides the config's cuda:N), RESUME (checkpoint dir to continue from). Writes <R>/logs/done or <R>/logs/failed.
set -uo pipefail
STAGES=${STAGES:-export train}; DRY=${DRY:-0}
LAYOUT=data/entry_process/real_dual_arm/robotwin_layout; TASK=place_mug_cardbox_real; TAG=qwen38_contact_radius_10cm
OPENPI=~/ws_tony/openpi/.venv/bin/python; PY=~/miniconda3/envs/smolvla/bin/python
NAME=${NAME:-real24_s10000_gscont}; CFG=configs/train/bare_vla/$NAME.yaml; R=runs/smolvla/bare_vla/$NAME; LOG=$R/logs
REPO=${REPO:-bare_vla_real24}
DEV=(); [ -n "${GPU:-}" ] && DEV=(--device "cuda:$GPU")
# RESUME=<run>/checkpoint_NNNNNN: continue an interrupted training from that checkpoint (weights + step)
[ -n "${RESUME:-}" ] && DEV+=(--resume-from "$RESUME")
[ -f "$CFG" ] || { echo "no config $CFG"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOG"; rm -f "$LOG/done" "$LOG/failed"
fail() { echo "FAILED: $* $(date)" | tee -a "$LOG/failed"; exit 1; }
STEPS=$($PY -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['train']['steps'])" "$CFG")
echo "$(date) STAGES=$STAGES NAME=$NAME GPU=${GPU:-config}"

for st in $STAGES; do
  case $st in
    export)
      # the library only names the acting arm and the task instruction here (--full-episode ignores its phases);
      # --max-frames 0: no length cap (default 300 drops every real demo: 20-41 s = 300-610 frames at 15 Hz)
      HF_LEROBOT_HOME=data/smolvla $OPENPI scripts/pi05/export_pi05_skill_lerobot.py --libraries $LAYOUT/libraries \
        --tag $TAG --states $LAYOUT/states --tasks $TASK --val-eps 999 --cameras wrist,head --frame world \
        --full-episode --max-frames 0 --finger-max-opening 0.0387 --gripper-cmd continuous --step-s 0.0667 --fps 15 \
        --split train --repo-id "local/${REPO}_train" > "$LOG/export_train.log" 2>&1 || fail export
      echo "$(date +%T) export: $(tail -1 "$LOG/export_train.log" | cut -c1-200)" ;;
    train)
      $PY scripts/smolvla/train_smolvla_skill.py --config $CFG "${DEV[@]}" --dry-run > "$LOG/train_dryrun.log" 2>&1 \
        || fail dry-run
      tail -3 "$LOG/train_dryrun.log"
      [ "$DRY" = 1 ] && exit 0
      $PY scripts/smolvla/train_smolvla_skill.py --config $CFG "${DEV[@]}" > "$LOG/train.log" 2>&1 || fail train
      echo "$(date +%T) train: $(tail -1 "$LOG/train.log" | cut -c1-200)"
      $PY scripts/smolvla/eval_smolvla_skill_offline.py --config $CFG \
        --checkpoint "$R/checkpoint_$(printf %06d "$STEPS")" > "$LOG/eval.log" 2>&1 || fail eval
      echo "$(date +%T) eval: $R/checkpoint_$(printf %06d "$STEPS")/offline_eval.json" ;;
    *) fail "unknown stage $st" ;;
  esac
done
date > "$LOG/done"
