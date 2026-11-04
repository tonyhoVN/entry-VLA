#!/usr/bin/env bash
# SmolVLA training env + weights on the lab server (hierlab@10.154.19.84, ~/ws_tony/entry-VLA).
# Same pins as envs/train/environment.yml (lerobot 0.6.1, torch cu128 for the Blackwell GPUs), but a separate env
# name (`smolvla`) so no existing server env is touched. Run from the repo root, inside tmux (the HF link is slow).
#   bash envs/train/setup_smolvla_server.sh env        # create the conda env
#   bash envs/train/setup_smolvla_server.sh weights    # lerobot/smolvla_base + its SmolVLM2 backbone into ~/.cache/huggingface
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
case "${1:-}" in
  env)
    conda create -y -n smolvla -c conda-forge python=3.12 pip ffmpeg
    conda run -n smolvla --no-capture-output pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
        "torch>=2.7,<2.12" torchvision "lerobot[smolvla,dataset]==0.6.1" pytest pyyaml
    conda run -n smolvla --no-capture-output pip install --no-deps -e .
    conda run -n smolvla --no-capture-output python -c "import torch, lerobot, transformers; \
from lerobot.policies.smolvla import SmolVLAPolicy; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
    ;;
  weights)
    HF=~/miniconda3/envs/entrytrain/bin/hf
    $HF download lerobot/smolvla_base
    $HF download HuggingFaceTB/SmolVLM2-500M-Video-Instruct
    ;;
  *) echo "usage: $0 env|weights"; exit 2 ;;
esac
