#!/usr/bin/env bash
# Real teleop demos -> SmolVLA skill policy + entry-pose model (Method 1), on the server (entry-VLA root, tmux).
# Input: data/entry_process/real_dual_arm/robotwin_layout (built locally: rosbag_real_frames.py + real_to_robotwin_layout.py,
# then rsync'd). Stages (STAGES, default all, in order):
#   export   LeRobot train / val / test splits (openpi venv), continuous gripper command
#   export_aug  the same from the entry-radius variants (AUG_TAGS, default qwen38_cr_aug0..4; repo prefix AUG_NAME)
#   dry      SmolVLA trainer --dry-run
#   train    SmolVLA, steps from the config (20k)
#   eval     offline eval of the last SmolVLA checkpoint on val / test
#   cache    entry cache: Qwen3-VL-4B boxes + SAM 2.1 masks (detector from the config), wrist clouds
#   embed    frozen Qwen3-VL-4B crop / text features
#   etrain   entry diffusion Method 1, steps from the config (10k)
#   geo      Method 2: F2G-Pose head-view object pose + feature on a copy of the Method 1 cache (needs cache)
#   objframe Method 2: object-frame copy of the F2G cache
#   etrain2  entry diffusion Method 2 (object frame, text + PointNet++), steps from M2CFG (10k)
#   bash scripts/smolvla/run_real_entry_train.sh                 # everything
#   STAGES="cache embed etrain" bash scripts/smolvla/run_real_entry_train.sh
#   STAGES="geo objframe etrain2" bash scripts/smolvla/run_real_entry_train.sh     # Method 2 after the Method 1 cache
# Env: SCFG / ECFG / M2CFG (configs), NAME (LeRobot repo prefix), GPU (overrides the configs' cuda:N), LOG.
set -eo pipefail
SCFG=${SCFG:-configs/train/smolvla_place_mug_cardbox_real_q38r10_s20000.yaml}
ECFG=${ECFG:-configs/entry_model/real_place_mug_cardbox_q38r10.yaml}
M2CFG=${M2CFG:-configs/entry_model/real_place_mug_cardbox_q38r10_objf.yaml}
NAME=${NAME:-place_mug_cardbox_real_q38r10_wristhead}
AUG_TAGS=${AUG_TAGS:-qwen38_cr_aug0,qwen38_cr_aug1,qwen38_cr_aug2,qwen38_cr_aug3,qwen38_cr_aug4}
AUG_NAME=${AUG_NAME:-place_mug_cardbox_real_q38craug_wristhead}
STAGES=${STAGES:-export dry cache embed etrain train eval}
LAYOUT=data/entry_process/real_dual_arm/robotwin_layout
LOG=${LOG:-logs/real_q38r10}
OPENPI=~/ws_tony/openpi/.venv/bin/python; SPY=~/miniconda3/envs/smolvla/bin/python; EPY=~/miniconda3/envs/entrytrain/bin/python
DEV=(); [ -n "${GPU:-}" ] && DEV=(--device "cuda:$GPU")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOG"; rm -f "$LOG/done" "$LOG/failed"
trap 'echo "failed at line $LINENO $(date)" | tee -a "$LOG/failed"' ERR
RUN=$($SPY -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1]))['train']; print(c['run_dir']); print(c['steps'])" "$SCFG")
STEPS=$(echo "$RUN" | tail -1); RUN=$(echo "$RUN" | head -1)
echo "$(date) SCFG=$SCFG ECFG=$ECFG RUN=$RUN STAGES=$STAGES GPU=${GPU:-config}" | tee -a "$LOG/stages.log"
for st in $STAGES; do
  case $st in
    export)
      for s in train val test; do
        HF_LEROBOT_HOME=data/smolvla $OPENPI scripts/pi05/export_pi05_skill_lerobot.py --libraries $LAYOUT/libraries \
          --tag qwen38_contact_radius_10cm --states $LAYOUT/states --tasks place_mug_cardbox_real \
          --labels grounded,accepted,needs_review --val-eps 8 --test-eps 9 --skill-alias insert=place \
          --cameras wrist,head --frame entry --finger-max-opening 0.0387 --gripper-cmd continuous --step-s 0.0667 \
          --fps 15 --split $s --repo-id "local/${NAME}_$s" > "$LOG/export_$s.log" 2>&1
        echo "$(date +%T) export $s: $(tail -1 "$LOG/export_$s.log")" | tee -a "$LOG/stages.log"
      done ;;
    export_aug)
      for s in train val test; do
        HF_LEROBOT_HOME=data/smolvla $OPENPI scripts/pi05/export_pi05_skill_lerobot.py --libraries $LAYOUT/libraries \
          --tag "$AUG_TAGS" --states $LAYOUT/states --tasks place_mug_cardbox_real \
          --labels grounded,accepted,needs_review --val-eps 8 --test-eps 9 --skill-alias insert=place \
          --cameras wrist,head --frame entry --finger-max-opening 0.0387 --gripper-cmd continuous --step-s 0.0667 \
          --fps 15 --split $s --repo-id "local/${AUG_NAME}_$s" > "$LOG/export_aug_$s.log" 2>&1
        echo "$(date +%T) export_aug $s: $(tail -1 "$LOG/export_aug_$s.log")" | tee -a "$LOG/stages.log"
      done ;;
    dry)    $SPY scripts/smolvla/train_smolvla_skill.py --config "$SCFG" "${DEV[@]}" --dry-run > "$LOG/smolvla_dryrun.log" 2>&1
            echo "$(date +%T) smolvla dry-run ok" | tee -a "$LOG/stages.log" ;;
    train)  $SPY scripts/smolvla/train_smolvla_skill.py --config "$SCFG" "${DEV[@]}" > "$LOG/smolvla_train.log" 2>&1
            echo "$(date +%T) smolvla train: $(tail -1 "$LOG/smolvla_train.log")" | tee -a "$LOG/stages.log" ;;
    eval)   CK=$RUN/checkpoint_$(printf %06d "$STEPS")
            $SPY scripts/smolvla/eval_smolvla_skill_offline.py --config "$SCFG" --checkpoint "$CK" "${DEV[@]}" \
              > "$LOG/smolvla_eval.log" 2>&1
            echo "$(date +%T) smolvla eval -> $CK/offline_eval.json" | tee -a "$LOG/stages.log" ;;
    cache)  $EPY scripts/entry_model/build_robotwin_entry_cache.py --config "$ECFG" "${DEV[@]}" > "$LOG/entry_cache.log" 2>&1
            echo "$(date +%T) entry cache: $(tail -1 "$LOG/entry_cache.log")" | tee -a "$LOG/stages.log" ;;
    embed)  $EPY scripts/entry_model/embed_vlm_features.py --config "$ECFG" "${DEV[@]}" > "$LOG/entry_embed.log" 2>&1
            echo "$(date +%T) entry embed: $(tail -1 "$LOG/entry_embed.log")" | tee -a "$LOG/stages.log" ;;
    etrain) $EPY scripts/entry_model/train_entry_diffusion.py --config "$ECFG" "${DEV[@]}" > "$LOG/entry_train.log" 2>&1
            echo "$(date +%T) entry train: $(tail -1 "$LOG/entry_train.log")" | tee -a "$LOG/stages.log" ;;
    geo)    $EPY scripts/entry_model/embed_f2g_features.py --config "$M2CFG" "${DEV[@]}" > "$LOG/entry_f2g.log" 2>&1
            echo "$(date +%T) entry f2g: $(tail -1 "$LOG/entry_f2g.log")" | tee -a "$LOG/stages.log" ;;
    objframe) $EPY scripts/entry_model/build_object_frame_cache.py --config "$M2CFG" > "$LOG/entry_objframe.log" 2>&1
            echo "$(date +%T) entry objframe: $(tail -1 "$LOG/entry_objframe.log")" | tee -a "$LOG/stages.log" ;;
    etrain2) $EPY scripts/entry_model/train_entry_diffusion.py --config "$M2CFG" "${DEV[@]}" > "$LOG/entry_train_m2.log" 2>&1
            echo "$(date +%T) entry train m2: $(tail -1 "$LOG/entry_train_m2.log")" | tee -a "$LOG/stages.log" ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
date > "$LOG/done"
