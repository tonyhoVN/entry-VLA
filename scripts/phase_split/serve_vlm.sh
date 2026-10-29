#!/usr/bin/env bash
# Download or serve the video-language models used by video_language_segment.py (server, conda env cosmos3:
# vllm 0.21.0 + vllm-cosmos3 plugin). Serving uses one GPU and an OpenAI-compatible API on 127.0.0.1:$PORT.
#
#   bash scripts/phase_split/serve_vlm.sh download qwen38_27b      # HF cache (~56 GB)
#   bash scripts/phase_split/serve_vlm.sh serve cosmos3            # foreground; run inside tmux
#   bash scripts/phase_split/serve_vlm.sh serve qwen38_27b
# Env: GPU (default 1), PORT (default 8000), MAX_IMAGES (default 64, frames mode sends one image per frame),
#      COSMOS_CKPT (default ~/ws_tony/cosmos3/checkpoints/Cosmos3-Nano),
#      qwen38_27b only: GPU_MEM_UTIL (default 0.9, vLLM's share of the GPU; lower it to share the GPU) and
#      MAX_MODEL_LEN (default 65536).
set -euo pipefail
CMD=${1:?usage: serve_vlm.sh download|serve cosmos3|qwen38_27b}
MODEL=${2:?model: cosmos3 | qwen38_27b}
GPU=${GPU:-1}
PORT=${PORT:-8000}
MAX_IMAGES=${MAX_IMAGES:-64}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.9}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
COSMOS_CKPT=${COSMOS_CKPT:-$HOME/ws_tony/cosmos3/checkpoints/Cosmos3-Nano}
ENV_BIN=${ENV_BIN:-$HOME/miniconda3/envs/cosmos3/bin}
export PATH="$ENV_BIN:$PATH"
LIMITS="{\"image\": $MAX_IMAGES, \"video\": 1}"

case "$CMD:$MODEL" in
  download:qwen38_27b)
    exec hf download Qwen/Qwen3.8-27B ;;
  download:cosmos3)
    echo "Cosmos3-Nano is expected at $COSMOS_CKPT"; ls "$COSMOS_CKPT" >/dev/null ;;
  serve:cosmos3)  # the user's serve command (VLLM_USE_FLASHINFER_SAMPLER=0) plus an image limit for frames mode
    VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=$GPU exec vllm serve "$COSMOS_CKPT" \
      --served-model-name nvidia/Cosmos3-Nano \
      --hf-overrides '{"architectures": ["Cosmos3ReasonerForConditionalGeneration"]}' \
      --tensor-parallel-size 1 --mm-encoder-tp-mode data --async-scheduling \
      --allowed-local-media-path / --media-io-kwargs '{"video": {"num_frames": -1}}' \
      --limit-mm-per-prompt "$LIMITS" --host 127.0.0.1 --port "$PORT" ;;
  serve:qwen38_27b)  # bf16 dense 27B on one 96 GB GPU; no reasoning parser (the client strips <think>);
    # FlashInfer top-k sampler JIT-compiles (no nvcc in the env) -> PyTorch sampler; hybrid (Mamba-cache) model:
    # the default max_num_seqs 1024 exceeds the cache blocks, one client needs few
    VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=$GPU exec vllm serve Qwen/Qwen3.8-27B \
      --tensor-parallel-size 1 --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 16 --mm-encoder-tp-mode data \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --media-io-kwargs '{"video": {"num_frames": -1}}' \
      --limit-mm-per-prompt "$LIMITS" --host 127.0.0.1 --port "$PORT" ;;
  *) echo "unknown: $CMD $MODEL" >&2; exit 2 ;;
esac
