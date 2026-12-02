#!/usr/bin/env bash
# ==============================================================================
# Master Execution Script for Paper 2: Phantom Queries Fabrication (v3.0)
# Aligned 100% with Paper 1 Template (Tasks 0..9, Multi-Model, Strict Provenance)
# ==============================================================================

set -e

FOLDER_IMAGE=""
ANNOTATIONS=""
MODEL="r18"
YOLO_MODEL=""
YOLO_NMS_FREE_MODEL=""
NUM_BENCHMARK=0
NUM_ABLATION=0
NUM_IMAGES=0
SEEDS="42,123,456"
DEVICE="auto"
BATCH_SIZE=0
STAGE="all"
TASKS="0,1,2,3,4,5,6,7,8,9"
OUTPUT_DIR="outputs"
CACHE_DIR="cache/adv_cache_640"
FIG_DIR="fig"
SKIP_CACHE_GEN=""
FORCE_RECOMPUTE=""
SYNC_ONLY=""
SKIP_PAPER_COMPILE=""
RANDOM_START=""
QUICK_MODE=""

print_usage() {
    echo "======================================================================"
    echo "  PAPER 2: PHANTOM QUERIES FABRICATION - EMPIRICAL SUITE (v3.0)"
    echo "======================================================================"
    echo "Usage:"
    echo "  bash run_all.sh --folder_image <path_to_coco_val2017> [OPTIONS]"
    echo "  bash run_all.sh --sync_only"
    echo ""
    echo "Options:"
    echo "  --folder_image PATH          Đường dẫn thư mục ảnh COCO (e.g. val2017)"
    echo "  --annotations PATH           Đường dẫn file instances_val2017.json"
    echo "  --model NAME                 Kiến trúc RT-DETR (r18, r50, r101, rtdetrv2_r18, ...)"
    echo "  --yolo_model PATH            Checkpoint YOLOv8 tùy chỉnh"
    echo "  --yolo_nms_free_model PATH   Checkpoint YOLOv10 (NMS-free CNN) tùy chọn"
    echo "  --tasks LIST                 Danh sách tasks (0..9 hoặc all)"
    echo "  --stage STAGE                all | benchmark | ablations | causal | latency | figures | sync"
    echo "  --sync_only                  Chỉ chạy hậu xử lý (Tasks 7, 8, 9)"
    echo "  --quick_mode                 Smoke test nhanh (N=10 ảnh, 2 seeds)"
    echo "  --skip_paper_compile         Bỏ qua pdflatex (dùng trên Kaggle/Cloud)"
    echo "  --num_images / --max_samples Số ảnh đánh giá (mặc định 300)"
    echo "  --seeds LIST                 Danh sách seeds (mặc định '42,123,456')"
    echo "  --random_start               Bật khởi tạo nhiễu ngẫu nhiên đều U(-eps, +eps)"
    echo "  --device DEV                 auto | cuda | cpu"
    echo "  --batch_size INT             Batch size (0 = auto)"
    echo "  --output_dir PATH            Thư mục lưu outputs (mặc định: outputs)"
    echo "  --cache_dir PATH             Thư mục cache đối kháng"
    echo "  --fig_dir PATH               Thư mục xuất biểu đồ (mặc định: fig)"
    echo "  --skip_cache_gen             On-The-Fly VRAM streaming (0 GB đĩa)"
    echo "  --force_recompute            Tính toán lại và ghi đè cache"
    echo "======================================================================"
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --folder_image) FOLDER_IMAGE="$2"; shift ;;
        --annotations) ANNOTATIONS="$2"; shift ;;
        --model) MODEL="$2"; shift ;;
        --yolo_model) YOLO_MODEL="$2"; shift ;;
        --yolo_nms_free_model) YOLO_NMS_FREE_MODEL="$2"; shift ;;
        --tasks) TASKS="$2"; shift ;;
        --stage) STAGE="$2"; shift ;;
        --sync_only|--sync-only) SYNC_ONLY="--sync_only" ;;
        --quick_mode|--quick-mode) QUICK_MODE="--quick_mode" ;;
        --skip_paper_compile|--skip-paper-compile) SKIP_PAPER_COMPILE="--skip_paper_compile" ;;
        --random_start|--random-start) RANDOM_START="--random_start" ;;
        --num_images|--max_samples) NUM_IMAGES="$2"; shift ;;
        --num_benchmark) NUM_BENCHMARK="$2"; shift ;;
        --num_ablation) NUM_ABLATION="$2"; shift ;;
        --seeds) SEEDS="$2"; shift ;;
        --device) DEVICE="$2"; shift ;;
        --batch_size) BATCH_SIZE="$2"; shift ;;
        --output_dir) OUTPUT_DIR="$2"; shift ;;
        --cache_dir) CACHE_DIR="$2"; shift ;;
        --fig_dir) FIG_DIR="$2"; shift ;;
        --skip_cache_gen) SKIP_CACHE_GEN="--skip_cache_gen" ;;
        --force_recompute) FORCE_RECOMPUTE="--force_recompute" ;;
        -h|--help) print_usage; exit 0 ;;
        *) echo "Tham số không nhận dạng: $1"; print_usage; exit 1 ;;
    esac
    shift
done

if [ -n "$SYNC_ONLY" ] || [ "$STAGE" == "figures" ] || [ "$STAGE" == "sync" ]; then
    TASKS="7,8,9"
    SYNC_ONLY="--sync_only"
elif [ "$STAGE" == "benchmark" ]; then
    TASKS="0,1,4,7,8,9"
elif [ "$STAGE" == "ablations" ]; then
    TASKS="2,3,7,8,9"
elif [ "$STAGE" == "causal" ]; then
    TASKS="5,7,8,9"
elif [ "$STAGE" == "latency" ]; then
    TASKS="6,8,9"
fi

if [ -z "$FOLDER_IMAGE" ] && [ -z "$SYNC_ONLY" ]; then
    if [ -d "../data/coco5k/val2017" ]; then
        FOLDER_IMAGE="../data/coco5k/val2017"
    elif [ -d "data/coco5k/val2017" ]; then
        FOLDER_IMAGE="data/coco5k/val2017"
    elif [ -d "../coco5k/val2017" ]; then
        FOLDER_IMAGE="../coco5k/val2017"
    else
        echo "LỖI: Thiếu tham số bắt buộc --folder_image (trừ khi dùng --sync_only)!"
        print_usage
        exit 1
    fi
fi

if [ "$NUM_IMAGES" -le 0 ]; then
    if [ "$NUM_BENCHMARK" -gt 0 ]; then
        NUM_IMAGES=$NUM_BENCHMARK
    elif [ "$NUM_ABLATION" -gt 0 ]; then
        NUM_IMAGES=$NUM_ABLATION
    fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_CMD="python"
if [ -f "../.venv/Scripts/python.exe" ]; then
    PYTHON_CMD="../.venv/Scripts/python.exe"
elif [ -f ".venv/Scripts/python.exe" ]; then
    PYTHON_CMD=".venv/Scripts/python.exe"
elif [ -f "../.venv/bin/python" ]; then
    PYTHON_CMD="../.venv/bin/python"
elif [ -f ".venv/bin/python" ]; then
    PYTHON_CMD=".venv/bin/python"
elif command -v python3 &>/dev/null && python3 --version &>/dev/null; then
    PYTHON_CMD="python3"
fi

echo "======================================================================"
echo " KHỞI ĐỘNG HỆ THỐNG THỰC NGHIỆM PAPER 2 (10-TASK PAPER 1 STANDARD)"
echo "----------------------------------------------------------------------"
echo " Mô hình RT-DETR  : $MODEL"
echo " Thư mục ảnh COCO : ${FOLDER_IMAGE:-(sync_only)}"
echo " Danh sách Tasks  : $TASKS (Stage: $STAGE)"
echo " Thiết bị         : $DEVICE | Batch: $BATCH_SIZE | N: $NUM_IMAGES"
echo " Thư mục Output   : $OUTPUT_DIR"
echo "======================================================================"

$PYTHON_CMD run_all_experiments.py \
    --model "$MODEL" \
    ${FOLDER_IMAGE:+--folder_image "$FOLDER_IMAGE"} \
    ${ANNOTATIONS:+--annotations "$ANNOTATIONS"} \
    ${YOLO_MODEL:+--yolo_model "$YOLO_MODEL"} \
    ${YOLO_NMS_FREE_MODEL:+--yolo_nms_free_model "$YOLO_NMS_FREE_MODEL"} \
    --tasks "$TASKS" \
    --num_images "$NUM_IMAGES" \
    --seeds "$SEEDS" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --cache_dir "$CACHE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --fig_dir "$FIG_DIR" \
    $SKIP_CACHE_GEN \
    $FORCE_RECOMPUTE \
    $SYNC_ONLY \
    $SKIP_PAPER_COMPILE \
    $RANDOM_START \
    $QUICK_MODE

echo ""
echo "======================================================================"
echo " HOÀN TẤT TOÀN BỘ CHUỖI THỰC NGHIỆM & KIỂM TOÁN PAPER 2!"
echo " - Telemetry hợp nhất : $OUTPUT_DIR/paper2_complete_telemetry.json"
echo " - Provenance Manifest: $OUTPUT_DIR/data_provenance_manifest.json"
echo " - Bảng xuất bản      : $OUTPUT_DIR/tables/all_tables.tex (.md/.csv)"
echo " - Biểu đồ vector     : $FIG_DIR/fig*.pdf"
echo "======================================================================"
