#!/usr/bin/env bash
# Bare pi0.5 on place_mug_cardbox (user request 2026-11-20): 45 demos, 60k steps, full fine-tune of pi05_base.
# Same data as the SmolVLA bare n45 run (runs/smolvla/bare_vla/mug51_n45_s60000): the LeRobot export
# data/smolvla/local/bare_vla_mug51_train_n45 (whole demos, world-frame absolute TCP [xyz, rot6d, gripper],
# "<arm> arm: <demo instruction>" prompt, wrist + head RGB, one LeRobot episode per acting arm).
# Gripper: pi0.5 reads the export's values as they are (state = continuous closedness, action = binary close
# command), NOT the SmolVLA binary-state / direction-action conversion.
#
# Server, entry-VLA root, inside tmux:   bash scripts/pi05/run_bare_pi05.sh
#   N=15 STEPS=20000 LORA=1 bash scripts/pi05/run_bare_pi05.sh     (LoRA, 15 demos, 20k steps)
#   STAGES="train eval" (default)  DRY=1 only validates the config (no weights, no training)
#   REPO=local/bare_vla_realcam_left50_fixedinstr_train CFG=pi05_bare_realcam EXP=realcam_left50_s10000_fixedinstr \
#     STEPS=10000 EVAL_SPLITS="train=local/bare_vla_realcam_left50_fixedinstr_train" bash scripts/pi05/run_bare_pi05.sh
#            # any other export (2026-11-27): REPO = train export, CFG / EXP = checkpoint folder names, EVAL_SPLITS =
#            # space-separated name=repo pairs for the offline eval (an export with no held-out split: its train set,
#            # a fit check only)
# Everything goes into runs/pi05/bare_vla/: checkpoints/<CFG>/<EXP>/<step>/, assets (norm stats), logs/, eval_*.
set -uo pipefail
STAGES=${STAGES:-train eval}; DRY=${DRY:-0}
# N demos (15 | 30 | 45, the nested train exports), STEPS, LORA=1: LoRA on both Gemmas (SigLIP + projections still train)
N=${N:-45}; STEPS=${STEPS:-60000}; LORA=${LORA:-0}
EXP=${EXP:-mug51_n${N}_s${STEPS}$([ "$LORA" = 1 ] && echo _lora)}; CFG=${CFG:-pi05_bare_mug51}
# train export and offline-eval exports (defaults: the mug51 nested exports + their held-out val / test)
REPO=${REPO:-local/bare_vla_mug51_train_n$N}
EVAL_SPLITS=${EVAL_SPLITS:-val=local/bare_vla_mug51_val test=local/bare_vla_mug51_test}
LORA_ARG=(); [ "$LORA" = 1 ] && LORA_ARG=(--lora)
# OUT: run folder (default bare_vla; e.g. runs/pi05/skill_real for the decomposition skill data, 2026-12-01)
OUT=${OUT:-runs/pi05/bare_vla}; LOG=$OUT/logs/$EXP
OPENPI_PY=~/ws_tony/openpi/.venv/bin/python
export HF_LEROBOT_HOME=data/smolvla HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEM:-0.92}      # full fine-tune: GPU must be otherwise free
mkdir -p "$LOG"; rm -f "$LOG/done" "$LOG/failed"
fail() { echo "FAILED: $* $(date)" | tee -a "$LOG/failed"; exit 1; }

# common training/eval arguments (bs 32, horizon 16 = ~1 s at 0.06 s/step, as the SmolVLA runs)
ARGS=(--config-name $CFG --exp-name $EXP --repo-id $REPO --cameras wrist,head
      --action-horizon 16 --batch-size 32 --steps $STEPS --save-interval 10000 --out $OUT "${LORA_ARG[@]}")

for st in $STAGES; do
  case $st in
    train)
      # 1) config check only; 2) norm stats (train data) + openpi training loop
      $OPENPI_PY scripts/pi05/train_pi05.py "${ARGS[@]}" --dry-run > "$LOG/train_dryrun.log" 2>&1 || fail dry-run
      cat "$LOG/train_dryrun.log"
      [ "$DRY" = 1 ] && exit 0
      $OPENPI_PY scripts/pi05/train_pi05.py "${ARGS[@]}" > "$LOG/train.log" 2>&1 || fail train ;;
    eval)
      # offline H-step chunk error of the final checkpoint on each EVAL_SPLITS export (name=repo)
      for pair in $EVAL_SPLITS; do
        sp=${pair%%=*}
        $OPENPI_PY scripts/pi05/eval_pi05_skill_offline.py --ckpt-root $OUT/checkpoints/$CFG/$EXP \
          --steps $((STEPS - 1)) --config-name $CFG --repo-id $REPO \
          --val-repo-id ${pair#*=} --cameras wrist,head --stride 1 --action-horizon 16 "${LORA_ARG[@]}" \
          --out $OUT/eval_${EXP}_$sp.json >"$LOG/eval_$sp.log" 2>&1 || fail "eval $sp"
      done ;;
    *) fail "unknown stage $st" ;;
  esac
done
date > "$LOG/done"
