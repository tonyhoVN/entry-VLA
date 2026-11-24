#!/usr/bin/env bash
# Bare SmolVLA with a continuous gripper action, 30 demos x 40k steps (configs/train/bare_vla/mug51_n30_s40000_gcont.yaml).
# Same as the round 12 n30 run except the action gripper slot (the demo's command as closedness, not the binary
# finger-motion direction). Server, entry-VLA root, inside tmux:
#
#   bash scripts/smolvla/run_bare_gcont.sh          # STAGES="export train" (default); DRY=1: dry-run only
#   NAME=mug51_n30_s40000_gscont STAGES=train bash scripts/smolvla/run_bare_gcont.sh   # continuous state too
#     (same export; the config name picks the run: configs/train/bare_vla/$NAME.yaml -> runs/smolvla/bare_vla/$NAME)
#
#   export  data/smolvla/local/bare_vla_mug51c_{val,test,train_n30}: the round 12 export command + --gripper-cmd continuous
#   train   dry-run -> train -> offline val/test eval; everything in runs/smolvla/bare_vla/mug51_n30_s40000_gcont/
# No deploy (run it separately when asked). Writes <R>/logs/done or <R>/logs/failed.
set -uo pipefail
STAGES=${STAGES:-export train}; DRY=${DRY:-0}
NS=fr3duo_soft_n51; ROOT=data/entry_process/$NS; TASK=place_mug_cardbox
OPENPI=~/ws_tony/openpi/.venv/bin/python; PY=~/miniconda3/envs/smolvla/bin/python
NAME=${NAME:-mug51_n30_s40000_gcont}   # config basename = run folder name
CFG=configs/train/bare_vla/$NAME.yaml; R=runs/smolvla/bare_vla/$NAME; LOG=$R/logs
[ -f "$CFG" ] || { echo "no config $CFG"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOG"; rm -f "$LOG/done" "$LOG/failed"
fail() { echo "FAILED: $* $(date)" | tee -a "$LOG/failed"; exit 1; }

export_one() {   # split repo-suffix [extra args]: identical to run_bare_scaling.sh export_one + --gripper-cmd continuous
  local s=$1 name=$2; shift 2
  HF_LEROBOT_HOME=data/smolvla $OPENPI scripts/pi05/export_pi05_skill_lerobot.py --libraries $ROOT/skill_library_s2gt \
    --tag qwen38_skill_v1 --states $ROOT/robotwin_states --tasks $TASK --labels grounded --val-eps 14,16,18 \
    --test-eps 11,13,17 --skill-alias insert=place --cameras wrist,head --frame world --full-episode \
    --gripper-cmd continuous --split "$s" --repo-id "local/bare_vla_mug51c_$name" "$@" > "$LOG/export_$name.log" 2>&1 \
    || fail "export $name"
  echo "$(date +%T) export $name: $(tail -1 "$LOG/export_$name.log" | cut -c1-200)"
}

for st in $STAGES; do
  case $st in
    export) export_one val val; export_one test test; export_one train train_n30 --max-train-eps 30 ;;
    train)
      $PY scripts/smolvla/train_smolvla_skill.py --config $CFG --dry-run > "$LOG/train_dryrun.log" 2>&1 || fail dry-run
      tail -3 "$LOG/train_dryrun.log"
      [ "$DRY" = 1 ] && exit 0
      $PY scripts/smolvla/train_smolvla_skill.py --config $CFG > "$LOG/train.log" 2>&1 || fail train
      $PY scripts/smolvla/eval_smolvla_skill_offline.py --config $CFG --checkpoint "$R/checkpoint_040000" \
        > "$LOG/eval.log" 2>&1 || fail eval ;;
    *) fail "unknown stage $st" ;;
  esac
done
date > "$LOG/done"
