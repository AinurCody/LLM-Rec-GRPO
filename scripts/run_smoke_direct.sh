#!/bin/bash
# Direct smoke test - run inside Singularity container on an interactive GPU node
# Usage: bash scripts/run_smoke_direct.sh

set -e

export HF_HOME=/scratch/e1538840/huggingface_cache
export XDG_CACHE_HOME=/scratch/e1538840/huggingface_cache
export TRANSFORMERS_CACHE=/scratch/e1538840/huggingface_cache/hub
export NCCL_IB_DISABLE=1
export WANDB_MODE=disabled

source /scratch/e1538840/virtualenvs/minionerec/bin/activate
cd /scratch/e1538840/MiniOneRec

# Resolve model path
MODEL_PATH=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-1.5B', cache_dir='/scratch/e1538840/huggingface_cache/hub'))")
echo "Using model: $MODEL_PATH"

CATEGORY="Industrial_and_Scientific"
train_file=$(ls -f ./data/Amazon/train/${CATEGORY}*11.csv)
eval_file=$(ls -f ./data/Amazon/valid/${CATEGORY}*11.csv)

echo "=== Smoke Test: SFT 1 GPU, 2 epochs ==="
echo "Train file: $train_file"
echo "Eval file: $eval_file"
echo "Start time: $(date)"

python sft.py \
    --base_model "$MODEL_PATH" \
    --batch_size 64 \
    --micro_batch_size 4 \
    --num_epochs 2 \
    --learning_rate 3e-4 \
    --train_file "$train_file" \
    --eval_file "$eval_file" \
    --output_dir ./output/smoke_test \
    --category "$CATEGORY" \
    --train_from_scratch False \
    --seed 42 \
    --sid_index_path ./data/Amazon/index/Industrial_and_Scientific.index.json \
    --item_meta_path ./data/Amazon/index/Industrial_and_Scientific.item.json \
    --freeze_LLM False

echo "=== Smoke Test Complete ==="
echo "End time: $(date)"
