#!/usr/bin/env bash
# Fine-tune Qwen3.5-35B-A3B on a single DGX Spark via docker run.
#
# Usage:
#   ./run_train.sh                                    # defaults
#   ./run_train.sh --max_steps 5 --batch_size 1        # quick smoke test
#
# Environment variables:
#   IMAGE          Docker image name (default: dgx-spark-qwen3.5:latest)
#   MODEL_PATH     Host path to model directory (default: /home/spark/models/Qwen3.5-35B-A3B)
#   WANDB_API_KEY  Weights & Biases API key (optional)
#   HF_TOKEN       HuggingFace token for gated models (optional)
set -euo pipefail

IMAGE="${IMAGE:-dgx-spark-qwen3.5:latest}"
MODEL_PATH="${MODEL_PATH:-/home/spark/models/Qwen3.5-35B-A3B}"

# Flush page cache to reclaim unified memory held by stale buffer cache.
# On DGX Spark, CUDA and system RAM share the same 128 GB pool, so stale
# page cache directly reduces memory available for model loading.
if [ -w /proc/sys/vm/drop_caches ]; then
  sync && echo 3 > /proc/sys/vm/drop_caches
  echo "Page cache flushed."
fi

# Remove stale container with the same name (if any)
docker rm -f qwen-sft-training 2>/dev/null || true

docker run --rm \
  --name qwen-sft-training \
  --gpus all \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --shm-size=1g \
  -v "$(pwd)/train.py:/workspace/train.py" \
  -v "$(pwd)/data:/workspace/data" \
  -v "$(pwd)/outputs:/workspace/outputs" \
  -v "$MODEL_PATH:/workspace/model" \
  -e "WANDB_API_KEY=${WANDB_API_KEY:-}" \
  -e "HF_TOKEN=${HF_TOKEN:-}" \
  -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
  "$IMAGE" \
  python train.py \
    --model_name /workspace/model \
    --dataset /workspace/data/sft_train.json \
    --eval_dataset /workspace/data/sft_val.json \
    --num_train_epochs 3 \
    "$@"
