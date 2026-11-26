#!/usr/bin/env bash
# Bare SmolVLA on the real-hardware-matched RoboTwin scene fr3-duo-soft-realcam (2026-11-24, user-requested):
# collect 50 place_mug_cardbox demos, export them whole (world frame), train 10k steps with continuous gripper state
# and action (configs/train/bare_vla/realcam50_s10000_gscont.yaml). Server, entry-VLA root, inside tmux:
#
#   bash scripts/smolvla/run_bare_realcam.sh            # STAGES="collect states lib export train" (default)
#   STAGES="export train" bash scripts/smolvla/run_bare_realcam.sh     # later stages only; DRY=1: train dry-run only
#   SIDE=left N=30 NAME=realcam_left30_s40000_gscont bash scripts/smolvla/run_bare_realcam.sh
#            # left-arm-only variant (2026-11-25): task-config obj_side left (mug always left of the box, so the expert
#            # always uses the left arm); its own config / raw / process / export names carry "_left"
#   INSTR="Pick up the mug and place inside the cardbox" STAGES="lib export train" SIDE=left N=50 \
#     NAME=realcam_left50_s60000_gscont_fixedinstr bash scripts/smolvla/run_bare_realcam.sh
#            # one fixed instruction for every demo instead of each demo's own caption (2026-11-25): library tag
#            # full_episode_fixed_v1 and export name suffix _fixedinstr; same raw demos and replays
#   INSTR="..." STAGES="export train" SIDE=left SRC_N=30 N=15 NAME=realcam_left15_s20000_gscont_fixedinstr \
#     bash scripts/smolvla/run_bare_realcam.sh
#            # data subset (2026-11-26): train on the first N demos (ascending index) of the SRC_N-demo collection
#            # (export --max-train-eps N, so the N set is nested in the SRC_N set); raw, replays and libraries are the
#            # SRC_N collection's (run its collect / states / lib first), only the export name carries N
#
# Stages (each skips work whose output exists):
#   collect  task config demo_custom_fr3duo_soft_realcam_n50 (= demo_robodojo_fr3duo_soft_realcam.yml with
#            episode_num 50: box_y_shift 0.05, obj_in_head_view true) -> RoboTwin collect_data.sh on GPU $GPU ->
#            data/raw/robotwin/demo_custom_fr3duo_soft_realcam_n50/place_mug_cardbox/fr3_duo_soft_realcam/
#   states   replay_object_states.py per demo (measured TCP, finger opening, gripper command) -> $ROOT/robotwin_states
#   lib      make_full_episode_library.py: acting arm + first seen instruction per demo (no Qwen segmentation; the
#            whole-demo export uses nothing else)                     -> $ROOT/skill_library_full
#   export   all 50 demos -> data/smolvla/local/bare_vla_realcam50_train (--full-episode --frame world, wrist + head,
#            arm prompt, --gripper-cmd continuous; no val / test held out, as requested)
#   train    dry-run -> train -> offline eval on the TRAIN split (fit check only) -> runs/smolvla/bare_vla/$NAME/
# No deploy. Writes $LOG/done or $LOG/failed.
set -uo pipefail
STAGES=${STAGES:-collect states lib export train}; DRY=${DRY:-0}; GPU=${GPU:-1}; N=${N:-50}; SIDE=${SIDE:-}
SRC_N=${SRC_N:-$N}                                  # collection the demos come from (default: N itself)
[ "$N" -le "$SRC_N" ] || { echo "N=$N > SRC_N=$SRC_N"; exit 1; }
case "$SIDE" in ""|left|right) ;; *) echo "SIDE must be empty, left or right"; exit 1 ;; esac
SFX=${SIDE:+_$SIDE}                                # "" (both sides, the original 50-demo run) or _left / _right
TASK=place_mug_cardbox; SRC_CFG=demo_robodojo_fr3duo_soft_realcam; CFG_RT=demo_custom_fr3duo_soft_realcam${SFX}_n$SRC_N
NS=fr3duo_soft_realcam${SFX}_n$SRC_N; ROOT=data/entry_process/$NS; INSTR=${INSTR:-}
# per-demo captions (default) | one fixed instruction (INSTR): separate library tag and export, nothing overwritten
if [ -z "$INSTR" ]; then TAG=full_episode_v1; ISFX=""; else TAG=full_episode_fixed_v1; ISFX=_fixedinstr; fi
REPO=local/bare_vla_realcam${SFX}${N}${ISFX}_train          # local/bare_vla_realcam50_train | local/bare_vla_realcam_left30_train
RAW=data/raw/robotwin/$CFG_RT/$TASK/fr3_duo_soft_realcam
NAME=${NAME:-realcam50_s10000_gscont}; CFG=configs/train/bare_vla/$NAME.yaml; R=runs/smolvla/bare_vla/$NAME; LOG=$R/logs
OPENPI=~/ws_tony/openpi/.venv/bin/python; PY=~/miniconda3/envs/smolvla/bin/python; RTPY=~/miniconda3/envs/robotwin/bin/python
RTC=ext/RoboTwin/env_cfg/task_config
[ -f "$CFG" ] || { echo "no config $CFG"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOG"; rm -f "$LOG/done" "$LOG/failed"
fail() { echo "FAILED: $* $(date)" | tee -a "$LOG/failed"; exit 1; }
n_demos() { ls "$RAW"/data/episode_*.hdf5 2>/dev/null | wc -l; }
echo "$(date) STAGES=$STAGES N=$N SRC_N=$SRC_N"

for st in $STAGES; do
  case $st in
    collect)
      # 1) the collection config: the realcam task config with episode_num N (RoboTwin names the output after it)
      [ -f "$RTC/$SRC_CFG.yml" ] || fail "no $RTC/$SRC_CFG.yml (run scripts/robotwin/make_realcam_embodiment.py)"
      $RTPY - "$RTC/$SRC_CFG.yml" "$RTC/$CFG_RT.yml" "$SRC_N" "$SIDE" <<'EOF' || fail "task config"
import sys, yaml
src, dst, n, side = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
c = yaml.safe_load(open(src))
assert c.get("box_y_shift") == 0.05 and c.get("obj_in_head_view") is True, "realcam config lacks the layout keys"
c["episode_num"] = n
if side:                                   # one-sided scenes: place_cup_cardbox task-config key obj_side
    c["obj_side"] = side
yaml.safe_dump(c, open(dst, "w"), sort_keys=False, default_flow_style=None)
EOF
      # 2) RoboTwin's collector (retries seeds until N demos succeed; resumes from seed.txt / existing HDF5)
      if [ "$(n_demos)" -lt "$SRC_N" ]; then
        CONFIG=$CFG_RT DATASET=$CFG_RT GPU=$GPU LOGS=$PWD/$LOG bash scripts/robotwin/collect_robodojo_fr3duo.sh $TASK \
          > "$LOG/collect.log" 2>&1 || fail collect
      fi
      [ "$(n_demos)" -eq "$SRC_N" ] || fail "collection has $(n_demos)/$SRC_N demos"
      echo "$(date +%T) collect: $(n_demos) demos in $RAW" ;;
    states)
      # 3) simulator replay of each demo -> states.npz (tcp_pose, finger_qpos, gripper_cmd per frame)
      for ((i = 0; i < SRC_N; i++)); do
        E=$(printf episode_%07d $i); ST=$ROOT/robotwin_states/$TASK/$E
        [ -f "$ST/states.npz" ] && continue
        CUDA_VISIBLE_DEVICES=$GPU PATH=$(dirname $RTPY):$PATH $RTPY scripts/robotwin/replay_object_states.py \
          --robotwin-root ext/RoboTwin --task $TASK --config $CFG_RT --save-path "$RAW" --episode $i --out "$ST" \
          > "$LOG/replay_$E.log" 2>&1 || fail "replay $E"
      done
      echo "$(date +%T) states: $(ls $ROOT/robotwin_states/$TASK/*/states.npz | wc -l) replays" ;;
    lib)
      $RTPY scripts/smolvla/make_full_episode_library.py --raw "$RAW" --task $TASK --out $ROOT/skill_library_full \
        --tag $TAG ${INSTR:+--instruction "$INSTR"} || fail lib ;;
    export)
      # 4) whole demos, world frame, continuous gripper command; --val-eps 999 = nothing held out
      HF_LEROBOT_HOME=data/smolvla $OPENPI scripts/pi05/export_pi05_skill_lerobot.py --libraries $ROOT/skill_library_full \
        --tag $TAG --states $ROOT/robotwin_states --raw "data/raw/robotwin/$CFG_RT" --tasks $TASK --labels full_episode \
        --val-eps 999 $([ "$N" -lt "$SRC_N" ] && echo --max-train-eps "$N") --cameras wrist,head --frame world --full-episode --gripper-cmd continuous --split train \
        --repo-id $REPO > "$LOG/export_train.log" 2>&1 || fail export
      echo "$(date +%T) export: $(tail -1 "$LOG/export_train.log" | cut -c1-200)" ;;
    train)
      $PY scripts/smolvla/train_smolvla_skill.py --config $CFG --dry-run > "$LOG/train_dryrun.log" 2>&1 || fail dry-run
      tail -3 "$LOG/train_dryrun.log"
      [ "$DRY" = 1 ] && exit 0
      $PY scripts/smolvla/train_smolvla_skill.py --config $CFG > "$LOG/train.log" 2>&1 || fail train
      # offline fit check on the final checkpoint (train.steps of the config: 10000, or 60000 for NAME=realcam50_s60000_gscont)
      STEPS=$(awk '/^  steps:/ {print $2; exit}' "$CFG")
      $PY scripts/smolvla/eval_smolvla_skill_offline.py --config $CFG --checkpoint "$R/checkpoint_$(printf %06d "$STEPS")" \
        > "$LOG/eval.log" 2>&1 || fail eval ;;
    *) fail "unknown stage $st" ;;
  esac
done
date > "$LOG/done"
