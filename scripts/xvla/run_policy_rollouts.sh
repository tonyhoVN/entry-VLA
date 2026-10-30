#!/usr/bin/env bash
# Paired policy rollouts over the seeds of an existing rollout batch (default runs/multitask_rollouts: 15 tasks
# x 5 seeds). Same recorded scenes and contact splits; only the policy and the entry source vary:
#   POLICY=xvla | pi05        phase-2 policy (one server for the whole batch)
#   ENTRY=oracle | predicted  oracle = demo TCP pose at the contact split frame (planner chain incl. the
#                             demo-path fallback); predicted = the batch's entry_prediction.json (identical
#                             candidates for every policy); none = no planner, the policy runs the whole
#                             episode from the initial state (full-trajectory VLA baseline)
# Executor settings match the reference batch: synchronous, EXEC_STEPS waypoints per chunk, MAX_QUERIES.
# Run from the repo root (server):  POLICY=pi05 ENTRY=oracle CKPT=... bash scripts/xvla/run_policy_rollouts.sh
# Env: CKPT (default per policy), SRC (runs/multitask_rollouts), OUT (runs/rollouts_<policy>_<entry>), PORT,
#   CONTACT_ROOT (data/entry_process/xvla_rollout), GPU (1), EXEC_STEPS (10), MAX_QUERIES (60), BLEND_N (0 = synchronous), VIDEO_RES, MAX_SIM_STEPS (episode sim-step budget incl. planner), PI05_LORA (1 = LoRA ckpt), PI05_DEPTH (1 = wrist-depth pi0.5 ckpt; rollout sends wrist depth), PI05_HIST (1 = state-history ckpt; rollout sends the TCP history), PI05_ARGS (extra server args, e.g. --depth-adapter), PI05_REPO (training dataset id for the norm stats).
set -uo pipefail
POLICY=${POLICY:?xvla or pi05}; ENTRY=${ENTRY:?oracle, predicted or none}
SRC=${SRC:-runs/multitask_rollouts}; OUT=${OUT:-runs/rollouts_${POLICY}_${ENTRY}}
GPU=${GPU:-1}; EXEC_STEPS=${EXEC_STEPS:-10}; MAX_QUERIES=${MAX_QUERIES:-60}; BLEND_N=${BLEND_N:-0}
SIM_PY=${SIM_PY:-$HOME/miniconda3/envs/peract2/bin/python}
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
export COPPELIASIM_ROOT=${COPPELIASIM_ROOT:-$HOME/ws_tony/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04}
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:$COPPELIASIM_ROOT QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export PATH=$HOME/miniconda3/envs/entryproc/bin:$PATH        # ffmpeg
mkdir -p "$OUT"; LOG=$OUT/progress.log; : > "$LOG"

case $POLICY in
  xvla) CKPT=${CKPT:-runs/xvla_all/ckpt-15000}; PORT=${PORT:-6013}; NAME="X-VLA $CKPT"
        CUDA_VISIBLE_DEVICES=$GPU $HOME/miniconda3/envs/xvla/bin/python scripts/xvla/xvla_policy_server.py \
          --xvla-root ../X-VLA --ckpt "$CKPT" --port "$PORT" > "$OUT/server.log" 2>&1 & ;;
  pi05) CKPT=${CKPT:-runs/pi05/checkpoints/pi05_rlbench_manip/rlbench_manip_all/19999}; PORT=${PORT:-6014}; NAME="pi0.5 $CKPT"
        CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_MEM:-0.3} $HOME/ws_tony/openpi/.venv/bin/python \
          scripts/pi05/pi05_policy_server.py --ckpt "$CKPT" --port "$PORT" ${PI05_LORA:+--lora} ${PI05_DEPTH:+--depth} ${PI05_ARGS:-} ${PI05_REPO:+--repo-id "$PI05_REPO"} > "$OUT/server.log" 2>&1 & ;;
  *) echo "POLICY must be xvla or pi05"; exit 1 ;;
esac
SPID=$!; trap 'kill $SPID 2>/dev/null' EXIT
for _ in $(seq 1 300); do grep -q "server ready" "$OUT/server.log" && break; kill -0 $SPID 2>/dev/null || break; sleep 2; done
grep -q "server ready" "$OUT/server.log" || { echo "server did not start"; tail "$OUT/server.log"; exit 1; }

for d in "$SRC"/*/seed*_predicted_entry; do
  [ -f "$d/rollout.json" ] || continue
  TASK=$(basename "$(dirname "$d")"); SEED=$(basename "$d" | sed 's/^seed\([0-9]*\)_.*/\1/')
  EP=$(python3 -c "import json;print(json.load(open('$d/rollout.json'))['episode'])") || continue
  VAR=$(basename "$(dirname "$(dirname "$(dirname "$EP")")")")
  CONTACT=${CONTACT_ROOT:-data/entry_process/xvla_rollout}/$TASK/$VAR/seed$SEED/episode0/contact/contact.json
  O=$OUT/$TASK/seed${SEED}_${ENTRY}_entry; mkdir -p "$O"
  ENTRY_ARGS=()
  if [ "$ENTRY" = predicted ]; then
    [ -f "$d/entry_prediction.json" ] || continue
    cp "$d/entry_prediction.json" "$O/"; ENTRY_ARGS=(--entry-json "$O/entry_prediction.json")
  fi
  [ "$ENTRY" = none ] && ENTRY_ARGS=(--skip-phase1)
  BLEND_ARGS=(); [ "$BLEND_N" != 0 ] && BLEND_ARGS=(--blend-n "$BLEND_N")
  "$SIM_PY" scripts/xvla/rollout_xvla_rlbench.py --task "$TASK" --episode "$EP" --contact "$CONTACT" "${ENTRY_ARGS[@]}" \
    --port "$PORT" --exec-steps "$EXEC_STEPS" --max-queries "$MAX_QUERIES" ${MAX_SIM_STEPS:+--max-sim-steps "$MAX_SIM_STEPS"} "${BLEND_ARGS[@]}" --policy-name "$NAME" \
    ${VIDEO_RES:+--video-res "$VIDEO_RES"} ${PI05_DEPTH:+--send-wrist-depth} ${PI05_HIST:+--send-tcp-history} --out "$O" > "$O/rollout.log" 2>&1
  echo "$TASK $SEED $(grep -o '"success": [a-z]*' "$O/rollout.json" 2>/dev/null | tail -1)" >> "$LOG"
done
echo ROLLOUTS_DONE >> "$LOG"
