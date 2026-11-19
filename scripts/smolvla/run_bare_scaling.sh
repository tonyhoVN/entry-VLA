#!/usr/bin/env bash
# Bare-VLA (SmolVLA) data-scaling pipeline on place_mug_cardbox (server, entry-VLA root, inside tmux):
# 15 demos x 20k steps, 30 x 40k, 45 x 60k (configs/train/bare_vla/mug51_n*_s*.yaml), each deployed on the round 9/11
# trial sets (ID episodes 11/13/17 x 3, OOD upright and tilt seeds 100-104 x 2 = 29 trials).
#
#   STAGES="seg export train" bash scripts/smolvla/run_bare_scaling.sh
#
# Stages (env STAGES, default "seg export train"; "train" also runs offline eval and the deploy of each model):
#   seg     wait for the n51 collection (logs/robotwin/mug51_launcher.log ALL_DONE), then states replay + Qwen3.8
#           Stage 0/1 + s2gt Stage 2 for episodes 0-50 into data/entry_process/fr3duo_soft_n51 (0-19 are links to the
#           d1104 outputs, so only 20-50 run); needs the Qwen server on :8000. STOP_QWEN=1 (default) closes tmux
#           window qwen38_mug51 afterwards to free GPU 0.
#   export  LeRobot splits data/smolvla/local/bare_vla_mug51_{val,test,train_n15,train_n30,train_n45} (--full-episode
#           --frame world, arm prompt, each demo's own instruction; train subsets nested via --max-train-eps).
#   train   the three runs in parallel (n15, n30 on cuda:1; n45 on cuda:0), each followed by its offline eval and its
#           deploy (3 policy servers on cuda:1 + 3 sim clients on GPU 0, the default instruction of run_robotwin_bare.py).
# Everything of a run (checkpoints, train/eval/deploy-server logs) is in runs/smolvla/bare_vla/<run>/; deploy trials go to
# runs/deploy/mug_cardbox/round12_bare_scaling/<run>/. Writes <LOG>/done or <LOG>/failed (LOG=runs/smolvla/bare_vla/mug51_pipeline_logs).
set -uo pipefail
STAGES=${STAGES:-seg export train}; STOP_QWEN=${STOP_QWEN:-1}
NS=fr3duo_soft_n51; DS=demo_custom_fr3duo_soft_n51; ROOT=data/entry_process/$NS; TASK=place_mug_cardbox
VAL_EPS=14,16,18; TEST_EPS=11,13,17
OPENPI=~/ws_tony/openpi/.venv/bin/python; PY=~/miniconda3/envs/smolvla/bin/python
RTPY=$HOME/miniconda3/envs/robotwin/bin/python
DEP=runs/deploy/mug_cardbox/round12_bare_scaling; LOG=runs/smolvla/bare_vla/mug51_pipeline_logs
RUNS=("15 20000 0" "30 40000 1" "45 60000 2")   # n_demos steps slot (slot -> ports 6150+3*slot..+2)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOG" "$DEP"; rm -f "$LOG/done" "$LOG/failed"
fail() { echo "FAILED: $* $(date)" | tee -a "$LOG/failed"; exit 1; }
echo "$(date) STAGES=$STAGES"

seg() {
  # the collection must be finished: the segmentation launcher skips HDF5 files still being written
  until grep -q ALL_DONE logs/robotwin/mug51_launcher.log 2>/dev/null; do sleep 60; done
  # run_skill_library_gt.sh skips HDF5 files modified in the last 2 min (still being written): let the last ones age
  while [ -n "$(find data/raw/robotwin/$DS/$TASK/fr3_duo_soft/data -name '*.hdf5' -mmin -3)" ]; do sleep 30; done
  n=$(ls data/raw/robotwin/$DS/$TASK/fr3_duo_soft/data/*.hdf5 | wc -l); [ "$n" = 51 ] || fail "collection has $n/51 demos"
  CONFIG=$DS DATASET=$DS NS=$NS TASKS=$TASK EPS="$(seq 0 50)" GPU=1 JOBS=2 \
    bash scripts/phase_split/run_skill_library_gt.sh > "$LOG/seg.log" 2>&1
  n=$(ls $ROOT/skill_library_s2gt/$TASK/*/qwen38_skill_v1/skill_library.json | wc -l)
  [ "$n" = 51 ] || fail "segmentation: $n/51 libraries ($LOG/seg.log)"
  echo "$(date +%T) seg: 51/51 libraries"
  [ "$STOP_QWEN" = 1 ] && tmux kill-window -t train_VLA_tony:qwen38_mug51 2>/dev/null
}

export_one() {   # split repo-suffix [extra args]
  local s=$1 name=$2; shift 2
  HF_LEROBOT_HOME=data/smolvla $OPENPI scripts/pi05/export_pi05_skill_lerobot.py --libraries $ROOT/skill_library_s2gt \
    --tag qwen38_skill_v1 --states $ROOT/robotwin_states --tasks $TASK --labels grounded --val-eps $VAL_EPS \
    --test-eps $TEST_EPS --skill-alias insert=place --cameras wrist,head --frame world --full-episode \
    --split "$s" --repo-id "local/bare_vla_mug51_$name" "$@" > "$LOG/export_$name.log" 2>&1 || fail "export $name"
  echo "$(date +%T) export $name: $(tail -1 "$LOG/export_$name.log" | cut -c1-200)"
}

deploy() {   # run_dir slot: 3 policy servers (cuda:1) + the 3 trial sets (sims on GPU 0), as round 9/11
  local R=$1 slot=$2 name; name=$(basename "$1")
  local CK=$R/checkpoint_$(printf %06d "$3") out=$DEP/$name pids=() p sets
  mkdir -p "$out" "$R/logs"
  for k in 0 1 2; do
    p=$((6150 + 3 * slot + k))
    $PY scripts/smolvla/smolvla_policy_server.py --checkpoint "$CK" --device cuda:1 --port $p --frame world \
      --gripper-state binary > "$R/logs/deploy_server_$p.log" 2>&1 & pids+=($!)
  done
  for k in 0 1 2; do   # wait until each server listens (model load ~1 min)
    p=$((6150 + 3 * slot + k)); for _ in $(seq 120); do grep -q "listening on $p" "$R/logs/deploy_server_$p.log" && break; sleep 5; done
  done
  POL="robotwin.policy.checkpoint=$CK robotwin.policy.frame=world robotwin.policy.gripper_state=binary"
  sets=("id --episodes 11,13,17 --trials 3" "ood_upright --seeds 100-104 --trials 2"
        "ood_tilt --seeds 100-104 --trials 2 robotwin.task=place_mug_cardbox_tilt45")
  local cpids=()
  for k in 0 1 2; do
    read -r nm args <<< "${sets[$k]}"; p=$((6150 + 3 * slot + k))
    # shellcheck disable=SC2086
    env CUDA_VISIBLE_DEVICES=0 PATH=$HOME/miniconda3/envs/robotwin/bin:$PATH $RTPY scripts/deploy/run_robotwin_bare.py \
      --out "$out/bare_$nm" $args $POL robotwin.policy.port=$p > "$out/bare_$nm.log" 2>&1 & cpids+=($!)
  done
  wait "${cpids[@]}"
  kill "${pids[@]}" 2>/dev/null
  echo "$(date +%T) deploy $name: $(cat $out/bare_*/summary.json 2>/dev/null | grep -o '"successes": [0-9]*' | tr '\n' ' ')"
}

run_one() {   # n steps slot: train -> offline eval -> deploy, everything logged into the run folder
  local n=$1 s=$2 slot=$3 cfg=configs/train/bare_vla/mug51_n$1_s$2.yaml R=runs/smolvla/bare_vla/mug51_n$1_s$2
  mkdir -p "$R/logs"
  $PY scripts/smolvla/train_smolvla_skill.py --config $cfg --dry-run > "$R/logs/train_dryrun.log" 2>&1 || fail "dry-run n$n"
  $PY scripts/smolvla/train_smolvla_skill.py --config $cfg > "$R/logs/train.log" 2>&1 || fail "train n$n"
  echo "$(date +%T) train n$n done: $(tail -1 "$R/logs/train.log" | cut -c1-160)"
  $PY scripts/smolvla/eval_smolvla_skill_offline.py --config $cfg --checkpoint "$R/checkpoint_$(printf %06d "$s")" \
    > "$R/logs/eval.log" 2>&1 || fail "eval n$n"
  deploy "$R" "$slot" "$s"
}

for st in $STAGES; do
  case $st in
    seg) seg ;;
    export) export_one val val; export_one test test
            for n in 15 30 45; do export_one train train_n$n --max-train-eps $n; done ;;
    train) for r in "${RUNS[@]}"; do run_one $r & sleep 30; done; wait ;;
    *) fail "unknown stage $st" ;;
  esac
done
date > "$LOG/done"
