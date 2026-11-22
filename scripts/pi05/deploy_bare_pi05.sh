#!/usr/bin/env bash
# Deploy a bare pi0.5 checkpoint (scripts/pi05/run_bare_pi05.sh) on the round 12 trial sets, exactly as the SmolVLA bare
# runs (scripts/smolvla/run_bare_scaling.sh deploy()): ID episodes 11/13/17 x 3, OOD upright seeds 100-104 x 2, OOD tilt
# seeds 100-104 x 2 (29 trials), 600 control steps, 8 of 16 steps executed per query, default instruction of
# run_robotwin_bare.py, LABELLED ORACLE arm (mug side), success = simulator predicate at the end.
#
# Server, entry-VLA root, inside tmux:
#   N=15 STEPS=20000 LORA=1 bash scripts/pi05/deploy_bare_pi05.sh
# 3 pi0.5 servers on cuda:1 (one per trial set, ports PORT0..PORT0+2) + 3 sim clients on GPU 0.
# Trials: runs/deploy/mug_cardbox/round12_bare_scaling/pi05_<EXP>/bare_{id,ood_upright,ood_tilt}/; server logs in
# runs/pi05/bare_vla/logs/<EXP>/deploy_server_<port>.log.
set -uo pipefail
N=${N:-15}; STEPS=${STEPS:-20000}; LORA=${LORA:-1}; PORT0=${PORT0:-6170}
EXP=mug51_n${N}_s${STEPS}$([ "$LORA" = 1 ] && echo _lora); CFG=pi05_bare_mug51
OUT=runs/pi05/bare_vla; LOG=$OUT/logs/$EXP
CK=$OUT/checkpoints/$CFG/$EXP/$((STEPS - 1))                     # openpi saves the last step as STEPS-1
DEP=runs/deploy/mug_cardbox/round12_bare_scaling/pi05_$EXP
OPENPI_PY=~/ws_tony/openpi/.venv/bin/python; RTPY=$HOME/miniconda3/envs/robotwin/bin/python
KEY=entry-vla-pi05-bare
LORA_ARG=(); [ "$LORA" = 1 ] && LORA_ARG=(--lora)
export HF_LEROBOT_HOME=data/smolvla HF_HUB_OFFLINE=1
[ -d "$CK/params" ] || { echo "no checkpoint $CK"; exit 1; }
mkdir -p "$LOG" "$DEP"

# 1) policy servers: world frame (no --entry-relative), wrist + head at the export's 240 x 320, horizon 16
pids=()
for k in 0 1 2; do
  p=$((PORT0 + k))
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.15 $OPENPI_PY scripts/pi05/pi05_policy_server.py \
    --ckpt "$CK" --port $p --authkey $KEY "${LORA_ARG[@]}" --action-horizon 16 --cameras wrist,head \
    --image-hw 240 320 --config-name $CFG --repo-id local/bare_vla_mug51_train_n$N \
    > "$LOG/deploy_server_$p.log" 2>&1 & pids+=($!)
done
for k in 0 1 2; do   # wait until each server listens (checkpoint load ~1-2 min)
  p=$((PORT0 + k))
  for _ in $(seq 120); do grep -q "server ready on localhost:$p" "$LOG/deploy_server_$p.log" && break; sleep 5; done
  grep -q "server ready on localhost:$p" "$LOG/deploy_server_$p.log" || { echo "server $p not ready"; kill "${pids[@]}"; exit 1; }
done

# 2) the three trial sets in parallel, one server each
POL="robotwin.policy.kind=pi05 robotwin.policy.checkpoint=$CK robotwin.policy.frame=world robotwin.policy.authkey=$KEY"
sets=("id --episodes 11,13,17 --trials 3" "ood_upright --seeds 100-104 --trials 2"
      "ood_tilt --seeds 100-104 --trials 2 robotwin.task=place_mug_cardbox_tilt45")
cpids=()
for k in 0 1 2; do
  read -r nm args <<< "${sets[$k]}"; p=$((PORT0 + k))
  # shellcheck disable=SC2086
  env CUDA_VISIBLE_DEVICES=0 PATH=$HOME/miniconda3/envs/robotwin/bin:$PATH $RTPY scripts/deploy/run_robotwin_bare.py \
    --out "$DEP/bare_$nm" $args $POL robotwin.policy.port=$p > "$DEP/bare_$nm.log" 2>&1 & cpids+=($!)
done
wait "${cpids[@]}"
kill "${pids[@]}" 2>/dev/null
echo "$(date +%T) deploy pi05_$EXP: $(cat $DEP/bare_*/summary.json 2>/dev/null | grep -o '"successes": [0-9]*' | tr '\n' ' ')"
date > "$DEP/done"
