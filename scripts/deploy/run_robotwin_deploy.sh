#!/usr/bin/env bash
# RoboTwin deployment of a task graph (server, entry-VLA root, tmux train_VLA_tony). Three processes on one GPU:
#   bash scripts/deploy/run_robotwin_deploy.sh policy    # pi0.5 skill server (openpi venv), foreground
#   bash scripts/deploy/run_robotwin_deploy.sh smolvla   # SmolVLA skill server (smolvla env), foreground; SMOLVLA_CKPT,
#                                                        # SMOLVLA_PORT (default 6030), SEED (default 0)
#   bash scripts/deploy/run_robotwin_deploy.sh vlm       # Qwen3.8-27B for the monitor (cosmos3 env), foreground
#   bash scripts/deploy/run_robotwin_deploy.sh run       # deployment episodes (robotwin env), then the summary
# Env: GPU (default 0), CKPT (pi0.5 checkpoint step dir), PORT (pi0.5, default 6020), GRAPH, OUT, EPISODES (default
#      from configs/deploy.yaml), PI05_MEM (XLA memory fraction, default 0.2), VLM_MEM (vLLM share, default 0.65).
set -euo pipefail
CMD=${1:?usage: run_robotwin_deploy.sh policy|smolvla|vlm|run}
GPU=${GPU:-0}
CKPT=${CKPT:-runs/pi05/checkpoints/pi05_robotwin_skill_wristhead/skill_wristhead_lora/9999}
PORT=${PORT:-6020}
GRAPH=${GRAPH:-runs/deploy/hanging_mug_ep0/task_graph.json}
OUT=${OUT:-runs/deploy/hanging_mug_robotwin}
mkdir -p logs/deploy
case "$CMD" in
  policy)
    CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_MEM_FRACTION=${PI05_MEM:-0.2} exec ~/ws_tony/openpi/.venv/bin/python \
      scripts/pi05/pi05_policy_server.py --ckpt "$CKPT" --port "$PORT" --lora --entry-relative --action-horizon 16 \
      --cameras wrist,head --image-hw 240 320 --config-name pi05_robotwin_skill_wristhead \
      --repo-id local/robotwin_skill_wristhead_train ;;
  smolvla)
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 exec ~/miniconda3/envs/smolvla/bin/python scripts/smolvla/smolvla_policy_server.py \
      --checkpoint "${SMOLVLA_CKPT:-runs/smolvla/place_mug_cardbox_wristhead_h16_s1000_seed0/checkpoint_001000}" \
      --device "cuda:$GPU" --port "${SMOLVLA_PORT:-6030}" --seed "${SEED:-0}" ;;
  vlm)
    GPU=$GPU GPU_MEM_UTIL=${VLM_MEM:-0.65} MAX_MODEL_LEN=16384 exec bash scripts/phase_split/serve_vlm.sh serve qwen38_27b ;;
  run)
    CUDA_VISIBLE_DEVICES=$GPU PATH=~/miniconda3/envs/robotwin/bin:$PATH ~/miniconda3/envs/robotwin/bin/python \
      scripts/deploy/run_robotwin_deploy.py --graph "$GRAPH" --out "$OUT" ${EPISODES:+--episodes "$EPISODES"} \
      robotwin.policy.port="$PORT" robotwin.policy.checkpoint="$CKPT" "${@:2}"
    python3 scripts/deploy/summarize_deploy.py "$OUT" ;;
  *) echo "unknown: $CMD" >&2; exit 2 ;;
esac
