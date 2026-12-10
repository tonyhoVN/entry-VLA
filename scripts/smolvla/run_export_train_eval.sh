#!/usr/bin/env bash
# SmolVLA skill pipeline on the server (entry-VLA root, inside tmux): export train/val/test LeRobot splits from a
# Stage 2 skill library, trainer --dry-run, train, offline eval of the last checkpoint. Wraps
# scripts/pi05/export_pi05_skill_lerobot.py, scripts/smolvla/train_smolvla_skill.py and eval_smolvla_skill_offline.py.
#
#   CFG=configs/train/smolvla_place_mug_cardbox_d1104_bingrip.yaml NAME=place_mug_cardbox_d1104_skill_wristhead \
#     bash scripts/smolvla/run_export_train_eval.sh
#
# Env: CFG (train config; run_dir and step count read from it), NAME (repo-id prefix; splits go to
#      data/smolvla/local/<NAME>_<split>, which must match the config's train_root / val_root / eval splits),
#      TASK (place_mug_cardbox), LIB (data/entry_process/fr3duo_soft/skill_library_s2gt), STATES
#      (data/entry_process/fr3duo_soft/robotwin_states), VAL_EPS (14,16,18), TEST_EPS (11,13,17),
#      EXPORT_ARGS ("--frame entry"; e.g. "--frame world --pre-entry-frames 10"), STAGES ("export dry train eval"),
#      LOG (logs/smolvla/<NAME>), SPLITS (train val test; "train val" when there is no test split). Writes $LOG/done or
#      $LOG/failed at the end.
set -eo pipefail
: "${CFG:?set CFG}" "${NAME:?set NAME}"
TASK=${TASK:-place_mug_cardbox}; LIB=${LIB:-data/entry_process/fr3duo_soft/skill_library_s2gt}
STATES=${STATES:-data/entry_process/fr3duo_soft/robotwin_states}; VAL_EPS=${VAL_EPS:-14,16,18}; TEST_EPS=${TEST_EPS-11,13,17}  # TEST_EPS= (empty) = no test split
EXPORT_ARGS=${EXPORT_ARGS:---frame entry}; SPLITS=${SPLITS:-train val test}; STAGES=${STAGES:-export dry train eval}; LOG=${LOG:-logs/smolvla/$NAME}
OPENPI=~/ws_tony/openpi/.venv/bin/python; PY=~/miniconda3/envs/smolvla/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOG"; rm -f "$LOG/done" "$LOG/failed"
trap 'echo "failed at line $LINENO $(date)" >> "$LOG/failed"' ERR
RUN=$($PY -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1]))['train']; print(c['run_dir']); print(c['steps'])" "$CFG")
STEPS=$(echo "$RUN" | tail -1); RUN=$(echo "$RUN" | head -1)
echo "$(date) CFG=$CFG NAME=$NAME RUN=$RUN STAGES=$STAGES"
for st in $STAGES; do
  case $st in
    export)
      for s in $SPLITS; do
        # shellcheck disable=SC2086
        HF_LEROBOT_HOME=data/smolvla $OPENPI scripts/pi05/export_pi05_skill_lerobot.py --libraries "$LIB" \
          --tag qwen38_skill_v1 --states "$STATES" --tasks "$TASK" --labels grounded --val-eps "$VAL_EPS" \
          ${TEST_EPS:+--test-eps "$TEST_EPS"} --skill-alias insert=place --cameras wrist,head $EXPORT_ARGS \
          --split $s --repo-id "local/${NAME}_$s" > "$LOG/export_$s.log" 2>&1
        echo "$(date +%T) export $s: $(tail -1 "$LOG/export_$s.log")"
      done ;;
    dry)   $PY scripts/smolvla/train_smolvla_skill.py --config "$CFG" --dry-run > "$LOG/train_dryrun.log" 2>&1
           echo "$(date +%T) dry-run ok" ;;
    train) $PY scripts/smolvla/train_smolvla_skill.py --config "$CFG" > "$LOG/train.log" 2>&1
           echo "$(date +%T) train: $(tail -1 "$LOG/train.log")" ;;
    eval)  CK=$RUN/checkpoint_$(printf %06d "$STEPS")
           $PY scripts/smolvla/eval_smolvla_skill_offline.py --config "$CFG" --checkpoint "$CK" > "$LOG/eval.log" 2>&1
           echo "$(date +%T) eval -> $CK/offline_eval.json" ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
date > "$LOG/done"
