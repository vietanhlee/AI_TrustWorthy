#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/vietanhlee/AI_TrustWorthy.git}"
WORK_DIR="/content/Edge_Sec"
DATA_ROOT="/content/data"

echo "=== [1/4] GPU & System Info ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
df -h /content

echo "=== [2/4] Clone / Pull Repository (master) ==="
if [ -d "$WORK_DIR/.git" ]; then
    git -C "$WORK_DIR" fetch origin master
    git -C "$WORK_DIR" reset --hard origin/master
else
    git clone --depth 1 -b master "$REPO_URL" "$WORK_DIR"
fi

echo "=== [3/4] Download COCO val2017 ==="
mkdir -p "$DATA_ROOT/coco5k"
if [ ! -d "$DATA_ROOT/coco5k/val2017" ] || [ ! -f "$DATA_ROOT/coco5k/annotations/instances_val2017.json" ]; then
    cd "$DATA_ROOT/coco5k"
    if [ ! -d "val2017" ]; then
        wget -q -c http://images.cocodataset.org/zips/val2017.zip
        unzip -q -o val2017.zip && rm -f val2017.zip
    fi
    if [ ! -f "annotations/instances_val2017.json" ]; then
        wget -q -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip
        unzip -q -o annotations_trainval2017.zip annotations/instances_val2017.json && rm -f annotations_trainval2017.zip
    fi
fi
echo "COCO val2017 images: $(ls -1 $DATA_ROOT/coco5k/val2017 | wc -l)"

echo "=== [4/4] Install Missing Dependencies ==="
pip install -q --upgrade "transformers>=4.45.0" accelerate timm pyyaml scipy scikit-learn matplotlib sentencepiece protobuf

echo "=== Bootstrap Complete ==="
