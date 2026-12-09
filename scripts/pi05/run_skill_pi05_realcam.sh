#!/usr/bin/env bash
# pi0.5 LoRA on the decomposition (skill-segment) data of the 50 left-arm realcam demos (2026-12-09, user-requested).
# Same demos as the bare run realcam_left50_s10000_fixedinstr_lora, but cut into skills (pick_up, place) with the
# fixed 10 cm contact-radius entry, exported in the entry frame like the real-demo model real24_q38r10_s10000_lora.
# Server, entry-VLA root, inside tmux:
#
#   bash scripts/pi05/run_skill_pi05_realcam.sh                       # STAGES="qwen seg qstop export train"
#   STAGES="export train" bash scripts/pi05/run_skill_pi05_realcam.sh  # later stages only; DRY=1: train dry-run only
#
# Stages:
#   qwen    start the Qwen3.8-27B vLLM server on GPU $QGPU (tmux window qwen38) and wait until it answers
#   seg     run_skill_library_gt.sh on episodes 0..N-1: per-arm videos, Qwen Stage 0+1 (task plan + skills), Stage 2
#           grounded on simulator contacts with entry = where the TCP last entered a 10 cm sphere around its
#           contact-frame position -> $ROOT/skill_library_s2gt/place_mug_cardbox/<ep>/qwen38_contact_radius_10cm
#           (replays in $ROOT/robotwin_states already exist from run_bare_realcam.sh, so they are reused)
#   qstop   stop the Qwen server (frees the GPU for training)
#   export  all N demos -> data/smolvla/local/$REPO (entry frame, wrist + head, "left arm: <skill>" prompt,
#           continuous gripper; label grounded; insert renamed place; nothing held out, as the bare 50-demo run)
#   train   scripts/pi05/run_bare_pi05.sh with LORA=1 (dry-run, norm stats, training, offline fit check on the train
#           export) -> runs/pi05/skill_realcam/checkpoints/pi05_skill_realcam/$EXP/<step>
# Writes $LOG/done or $LOG/failed.
set -uo pipefail
STAGES=${STAGES:-qwen seg qstop export train}; DRY=${DRY:-0}
N=${N:-50}; STEPS=${STEPS:-10000}; GPU=${GPU:-0}; QGPU=${QGPU:-$GPU}; MEM=${MEM:-0.7}
TASK=place_mug_cardbox; CFG_RT=demo_custom_fr3duo_soft_realcam_left_n$N; NS=fr3duo_soft_realcam_left_n$N
ROOT=data/entry_process/$NS; RAWC=data/raw/robotwin/$CFG_RT
LIB_TAG=qwen38_contact_radius_10cm                    # Stage 2 library name (same name as the real-demo libraries)
REPO=${REPO:-local/place_mug_cardbox_realcam_left${N}_q38r10_wristhead_train}
EXP=${EXP:-realcam_left${N}_q38r10_s${STEPS}_lora}
LOG=logs/skill_pi05_realcam/$EXP; OPENPI=~/ws_tony/openpi/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOG"; rm -f "$LOG/done" "$LOG/failed"
fail() { echo "FAILED: $* $(date)" | tee -a "$LOG/failed"; exit 1; }
qwen_up() { curl -s -m 3 http://localhost:8000/v1/models | grep -q Qwen3.8; }
n_libs() { ls $ROOT/skill_library_s2gt/$TASK/*/$LIB_TAG/skill_library.json 2>/dev/null | wc -l; }
echo "$(date) STAGES=$STAGES N=$N STEPS=$STEPS GPU=$GPU QGPU=$QGPU REPO=$REPO EXP=$EXP" | tee -a "$LOG/stages.log"

for st in $STAGES; do
  case $st in
    qwen)
      # 1) vLLM server in its own tmux window (foreground process there); 2) poll until the model is listed (<= 20 min)
      if ! qwen_up; then
        tmux new-window -d -n qwen38 "HF_HUB_OFFLINE=1 GPU=$QGPU bash scripts/phase_split/serve_vlm.sh serve qwen38_27b 2>&1 | tee $LOG/qwen38.log"
        for _ in $(seq 120); do qwen_up && break; sleep 10; done
      fi
      qwen_up || fail "qwen server did not come up (see $LOG/qwen38.log)"
      echo "$(date +%T) qwen: up" | tee -a "$LOG/stages.log" ;;
    seg)
      # Stage 0+1 (Qwen) + Stage 2 (simulator contacts, fixed 10 cm entry); episodes with a finished library are skipped
      CONFIG=$CFG_RT DATASET=$CFG_RT NS=$NS TASKS=$TASK EPS="$(seq 0 $((N - 1)))" GPU=$GPU JOBS=2 MEDIA=0 \
        LIB_TAG=$LIB_TAG REFINE_OVERRIDES="refine.entry_mode=contact_radius refine.contact_radius_m=0.10" \
        bash scripts/phase_split/run_skill_library_gt.sh > "$LOG/seg.log" 2>&1 || fail seg
      [ "$(n_libs)" -eq "$N" ] || fail "seg: $(n_libs)/$N libraries (see $LOG/seg.log, logs/phase_split/gt_$NS/)"
      echo "$(date +%T) seg: $(n_libs) libraries" | tee -a "$LOG/stages.log" ;;
    qstop)
      # the server is the foreground process of the qwen38 window: kill the window
      tmux kill-window -t qwen38 2>/dev/null; sleep 15
      echo "$(date +%T) qstop: qwen up=$(qwen_up && echo yes || echo no)" | tee -a "$LOG/stages.log" ;;
    export)
      HF_LEROBOT_HOME=data/smolvla $OPENPI scripts/pi05/export_pi05_skill_lerobot.py --libraries $ROOT/skill_library_s2gt \
        --tag $LIB_TAG --states $ROOT/robotwin_states --raw $RAWC --tasks $TASK --labels grounded --val-eps 999 \
        --skill-alias insert=place --cameras wrist,head --frame entry --gripper-cmd continuous --split train \
        --repo-id $REPO > "$LOG/export_train.log" 2>&1 || fail export
      echo "$(date +%T) export: $(tail -1 "$LOG/export_train.log" | cut -c1-200)" | tee -a "$LOG/stages.log" ;;
    train)
      OUT=runs/pi05/skill_realcam CFG=pi05_skill_realcam EXP=$EXP REPO=$REPO STEPS=$STEPS LORA=1 GPU=$GPU MEM=$MEM \
        DRY=$DRY EVAL_SPLITS="train=$REPO" bash scripts/pi05/run_bare_pi05.sh || fail train
      echo "$(date +%T) train: done" | tee -a "$LOG/stages.log" ;;
    *) fail "unknown stage $st" ;;
  esac
done
date > "$LOG/done"
