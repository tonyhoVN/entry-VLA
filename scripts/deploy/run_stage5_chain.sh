#!/usr/bin/env bash
# Run several Stage 5 place_mug_cardbox deploy runs one after another against one SmolVLA server (server, entry-VLA root,
# tmux train_VLA_tony). Start the server first: GPU=0 SMOLVLA_PORT=<port> bash scripts/deploy/run_robotwin_deploy.sh smolvla
#   bash scripts/deploy/run_stage5_chain.sh <port> "<out> [run_robotwin_deploy.py options and overrides]" ...
# e.g.
#   bash scripts/deploy/run_stage5_chain.sh 6030 "mug_pred_test robotwin.trials_per_scene=3" "mug_pred_fresh --seeds 100-119"
# Each run writes $OUT_ROOT/<out> and $OUT_ROOT/logs/<out>.log, then its summary (summarize_deploy.py). The policy port
# goes last, so a run's own options (--seeds) come before all dotted overrides (argparse takes them as one group).
# Env: GPU (default 0), GRAPH, CONFIG, OUT_ROOT (default runs/deploy/mug_cardbox; use e.g. .../round3 for a new round).
set -u
PORT=${1:?usage: run_stage5_chain.sh <smolvla port> "<out> [args]" ...}; shift
OUT_ROOT=${OUT_ROOT:-runs/deploy/mug_cardbox}
GRAPH=${GRAPH:-runs/deploy/mug_cardbox/0_plan/task_graph.json}
CONFIG=${CONFIG:-configs/deploy_place_mug_cardbox.yaml}
mkdir -p "$OUT_ROOT/logs"
for spec in "$@"; do
  out=${spec%% *}; args=${spec#* }; [ "$args" = "$out" ] && args=""
  echo "=== START $out $(date +%T)"
  # shellcheck disable=SC2086  # $args is a list of options and overrides
  CUDA_VISIBLE_DEVICES=${GPU:-0} PATH=$HOME/miniconda3/envs/robotwin/bin:$PATH $HOME/miniconda3/envs/robotwin/bin/python \
    scripts/deploy/run_robotwin_deploy.py --graph "$GRAPH" --config "$CONFIG" --out "$OUT_ROOT/$out" $args \
    robotwin.policy.port="$PORT" > "$OUT_ROOT/logs/$out.log" 2>&1
  echo "=== END $out rc=$? $(date +%T)"
  python3 scripts/deploy/summarize_deploy.py "$OUT_ROOT/$out" > /dev/null 2>&1
done
echo CHAIN_DONE
