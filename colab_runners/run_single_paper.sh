#!/usr/bin/env bash
set -euo pipefail

PAPER_ID="${1:-}"
if [ -z "$PAPER_ID" ]; then
    echo "Usage: bash run_single_paper.sh <p4|p5|p6|p7|p8|p9>"
    exit 1
fi

WORK_DIR="/content/Edge_Sec"
DATA_ROOT="/content/data"
OUT_BASE="/content/colab_outputs"
LOG_DIR="/content/logs"
mkdir -p "$OUT_BASE" "$LOG_DIR"

export PYTHONPATH="$WORK_DIR"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

cd "$WORK_DIR"
START_TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
echo "[$START_TS] Starting $PAPER_ID on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"

case "$PAPER_ID" in
    p4)
        OUT_DIR="$OUT_BASE/p4"
        python3 paper_4_clip_siglip_paradox/run_all_experiments.py \
            --dataset-type coco \
            --data-root "$DATA_ROOT" \
            --output-dir "$OUT_DIR" \
            --cohort-size 200 \
            --calibration-size 100 \
            --pgd-steps 10 \
            --device cuda
        ;;
    p5)
        OUT_DIR="$OUT_BASE/p5"
        python3 paper_5_grounding_dino_security/run_all_experiments.py \
            --dataset-type coco \
            --data-root "$DATA_ROOT" \
            --output-dir "$OUT_DIR" \
            --cohort-size 150 \
            --calibration-size 60 \
            --pgd-steps 10 \
            --device cuda
        ;;
    p6)
        OUT_DIR="$OUT_BASE/p6"
        python3 paper_6_qformer_mechanism/run_all_experiments.py \
            --dataset-type coco \
            --data-root "$DATA_ROOT" \
            --output-dir "$OUT_DIR" \
            --cohort-size 150 \
            --calibration-size 50 \
            --pgd-steps 10 \
            --device cuda
        ;;
    p7)
        OUT_DIR="$OUT_BASE/p7"
        python3 paper_7_qformer_phantom_slots/run_all_experiments.py \
            --dataset-type coco \
            --data-root "$DATA_ROOT" \
            --output-dir "$OUT_DIR" \
            --cohort-size 150 \
            --calibration-size 50 \
            --device cuda
        ;;
    p8)
        OUT_DIR="$OUT_BASE/p8"
        python3 paper_8_token_pruning_mechanism/run_all_experiments.py \
            --dataset-type coco \
            --data-root "$DATA_ROOT" \
            --output-dir "$OUT_DIR" \
            --cohort-size 100 \
            --device cuda
        ;;
    p9)
        OUT_DIR="$OUT_BASE/p9"
        python3 paper_9_token_pruning_tradeoff/run_all_experiments.py \
            --dataset-type coco \
            --data-root "$DATA_ROOT" \
            --output-dir "$OUT_DIR" \
            --cohort-size 100 \
            --pgd-steps 6 \
            --device cuda
        ;;
    *)
        echo "Unknown PAPER_ID: $PAPER_ID"
        exit 1
        ;;
esac

tar -czf "/content/artifacts_${PAPER_ID}.tar.gz" -C "$OUT_BASE" "$PAPER_ID"
END_TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
echo "[$END_TS] DONE $PAPER_ID -> /content/artifacts_${PAPER_ID}.tar.gz ($(du -h /content/artifacts_${PAPER_ID}.tar.gz | cut -f1))"
touch "/content/DONE_${PAPER_ID}"
