# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.config
Mục đích: Quản lý cấu hình tập trung (Single Source of Truth), siêu tham số thực nghiệm,
và đường dẫn thư mục chuẩn hóa cho Paper 2:
  "Adversarial Object Fabrication in Real-Time Detection Transformers:
   Multi-Scale Query Geometry and Spatial Mitigation Limits"

Chuẩn mực kiến trúc (đồng bộ 100% với template Paper 1):
  - Hỗ trợ đa mô hình RT-DETR ('r18', 'r50', 'r101', 'rtdetrv2_r18', 'rtdetrv2_r50')
    và mô hình CNN đối chứng (YOLOv8 NMS-based, YOLOv10 NMS-free).
  - Cung cấp dynamic path getters (tránh đóng băng biến toàn cục tại thời điểm import).
  - Tự động khởi tạo hệ thống đầu ra chuẩn kiểm toán:
      outputs/summary_json/, outputs/raw_csv/, outputs/tables/,
      outputs/audit_streams/, outputs/logs/.
  - Chuẩn hóa lịch bước lặp PGD (resolve_pgd_schedule) không trộn lẫn ngân sách nhiễu và bước lặp.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Ngăn ngừa xung đột OpenMP trên Windows/Anaconda
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

# -----------------------------------------------------------------------------
# 1. ĐƯỜNG DẪN HỆ THỐNG VÀ THƯ MỤC LÀM VIỆC MẶC ĐỊNH
# -----------------------------------------------------------------------------
EXPERIMENTS_DIR: Path = Path(__file__).resolve().parent
PAPER2_DIR: Path = EXPERIMENTS_DIR.parent
PACKAGE_DIR: Path = PAPER2_DIR
WORKSPACE_DIR: Path = PAPER2_DIR.parent


def _resolve_default_coco_dir() -> Tuple[Path, Path]:
    """Dò tìm tự động thư mục ảnh COCO val2017 và file annotation mặc định trong workspace."""
    env_data = os.environ.get("EDGE_SEC_DATA_DIR")
    candidates = []
    if env_data:
        candidates.append(Path(env_data) / "coco5k")
        candidates.append(Path(env_data))
    candidates.extend([
        WORKSPACE_DIR / "coco5k",
        PAPER2_DIR / "data" / "coco5k",
        WORKSPACE_DIR / "edge_sec_pro" / "data" / "coco5k",
    ])
    for cand in candidates:
        val_dir = cand / "val2017"
        ann_file = cand / "annotations" / "instances_val2017.json"
        if val_dir.exists():
            return val_dir, ann_file
    default_base = WORKSPACE_DIR / "coco5k"
    return default_base / "val2017", default_base / "annotations" / "instances_val2017.json"


COCO_VAL_DIR, COCO_ANN_FILE = _resolve_default_coco_dir()
DATA_DIR: Path = COCO_VAL_DIR.parent
SPLIT_FILE: Path = DATA_DIR / "split.json"

# Thư mục lưu trữ kết quả chuẩn hóa theo template Paper 1
OUTPUTS_DIR: Path = Path(os.environ.get("EDGE_SEC_P2_OUTPUTS_DIR", str(PAPER2_DIR / "outputs")))
RESULTS_DIR: Path = PAPER2_DIR / "results"
CHECKPOINTS_DIR: Path = RESULTS_DIR / "checkpoints"

LOGS_DIR: Path = OUTPUTS_DIR / "logs"
RAW_CSV_DIR: Path = OUTPUTS_DIR / "raw_csv"
SUMMARY_JSON_DIR: Path = OUTPUTS_DIR / "summary_json"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"
AUDIT_STREAMS_DIR: Path = OUTPUTS_DIR / "audit_streams"

FIG_DIR: Path = Path(os.environ.get("EDGE_SEC_P2_FIG_DIR", str(PAPER2_DIR / "fig")))
ADV_CACHE_DIR: Path = Path(
    os.environ.get("EDGE_SEC_ADV_CACHE_DIR", str(PAPER2_DIR / "cache" / "adv_cache_640"))
)

for _d in (
    OUTPUTS_DIR,
    LOGS_DIR,
    RAW_CSV_DIR,
    SUMMARY_JSON_DIR,
    TABLES_DIR,
    AUDIT_STREAMS_DIR,
    FIG_DIR,
    ADV_CACHE_DIR,
    RESULTS_DIR,
    CHECKPOINTS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# 2. ĐA KIẾN TRÚC MÔ HÌNH (MULTI-MODEL RESOLUTION)
# -----------------------------------------------------------------------------
MODEL_ALIAS_MAP: Dict[str, str] = {
    "r18": "PekingU/rtdetr_r18vd",
    "rtdetr_r18": "PekingU/rtdetr_r18vd",
    "rtdetr_r18vd": "PekingU/rtdetr_r18vd",
    "r50": "PekingU/rtdetr_r50vd",
    "rtdetr_r50": "PekingU/rtdetr_r50vd",
    "rtdetr_r50vd": "PekingU/rtdetr_r50vd",
    "r101": "PekingU/rtdetr_r101vd",
    "rtdetr_r101": "PekingU/rtdetr_r101vd",
    "rtdetr_r101vd": "PekingU/rtdetr_r101vd",
    "rtdetrv2_r18": "PekingU/rtdetr_v2_r18vd",
    "rtdetrv2_r50": "PekingU/rtdetr_v2_r50vd",
    "dfine_s": "ustc-community/dfine-small-coco",
    "dfine_m": "ustc-community/dfine-medium-coco",
    "deformable_detr": "SenseTime/deformable-detr",
}


def resolve_model_name(name: Optional[str] = None) -> str:
    """Chuẩn hóa tên checkpoint RT-DETR hoặc alias ('r18', 'r50', 'r101', 'rtdetrv2_r18', ...)."""
    if not name:
        return os.environ.get("EDGE_SEC_MODEL", "PekingU/rtdetr_r18vd")
    clean = str(name).strip()
    return MODEL_ALIAS_MAP.get(clean.lower(), clean)


def infer_num_decoder_layers(model_name: Optional[str] = None) -> int:
    """Suy luận số tầng Deformable Decoder theo kiến trúc mô hình (R18=3, R50/R101=6)."""
    resolved = resolve_model_name(model_name).lower()
    if any(tok in resolved for tok in ("r50", "r101", "deformable")):
        return 6
    return 3


def infer_num_queries(model_name: Optional[str] = None) -> int:
    """Suy luận số lượng object queries mặc định (RT-DETR = 300)."""
    resolved = resolve_model_name(model_name).lower()
    if "detr-resnet" in resolved and "rtdetr" not in resolved:
        return 100
    return 300


def get_model_tag(name: Optional[str] = None) -> str:
    """Trả về mã nhận dạng ngắn gọn của mô hình phục vụ đặt tên cache/output (vd: rtdetr_r18vd)."""
    m = resolve_model_name(name)
    return m.split("/")[-1].lower().replace("-", "_")


# -----------------------------------------------------------------------------
# 3. THAM SỐ KIẾN TRÚC & GIAO THỨC THỰC NGHIỆM PAPER 2 (ZERO HARDCODE)
# -----------------------------------------------------------------------------
MODEL_NAME: str = resolve_model_name(os.environ.get("EDGE_SEC_MODEL", "PekingU/rtdetr_r18vd"))
IMG_SIZE: int = int(os.environ.get("EDGE_SEC_IMG_SIZE", "640"))
NUM_CANDIDATES: int = 8400  # 80x80 (S3) + 40x40 (S4) + 20x20 (S5) ở 640x640
NUM_QUERIES: int = infer_num_queries(MODEL_NAME)
NUM_DECODER_LAYERS: int = infer_num_decoder_layers(MODEL_NAME)
HIDDEN_DIM: int = 256

# Tham số tập mẫu & hạt giống ngẫu nhiên (5 seeds chuẩn Paper 1 -> df=4)
COHORT_SIZE: int = int(os.environ.get("EDGE_SEC_COHORT_SIZE", "300"))
N_CALIBRATION_SAMPLES: int = COHORT_SIZE
N_TEST_CLEAN_SAMPLES: int = COHORT_SIZE
DEFAULT_MULTI_SEEDS: Tuple[int, ...] = (42, 100, 2024, 777, 9999)
SAMPLING_MODE: str = os.environ.get("EDGE_SEC_SAMPLING_MODE", "random")
DATASET_SEED: int = int(os.environ.get("EDGE_SEC_DATASET_SEED", "42"))

# Tham số tấn công PGD chế tạo đối tượng ma (Phantom Fabrication)
EPSILON_L_INF: float = float(os.environ.get("EDGE_SEC_EPS", str(16.0 / 255.0)))
PGD_STEP_SIZE: float = float(os.environ.get("EDGE_SEC_ALPHA", str(2.0 / 255.0)))
PGD_NUM_STEPS: int = int(os.environ.get("EDGE_SEC_STEPS", "8"))
PGD_RESTARTS: int = int(os.environ.get("EDGE_SEC_PGD_RESTARTS", "1"))
PGD_RANDOM_START: bool = os.environ.get("EDGE_SEC_PGD_RANDOM_START", "0") == "1"

# Tham số cốt lõi bài toán Fabrication
DEFAULT_TARGET_CLASS: int = 1  # COCO 'bicycle'
EQF_FAKE_QUERIES: int = 50
DQF_FAKE_QUERIES: int = 15
YOLO_MATCHED_FAKE_ANCHORS: int = 50  # Matched-protocol với EQF để so sánh công bằng
YOLO_LEGACY_LOCALIZED_ANCHORS: int = 30
FG_PRESERVATION_WEIGHT: float = 2.0
ADAPTIVE_DISPERSION_WEIGHT: float = 0.50

# Ngưỡng đánh giá vận hành & khớp Phantom nghiêm ngặt
OPERATIONAL_SCORE_THRESHOLD: float = 0.35
BENCHMARK_SCORE_THRESHOLD: float = 0.001
DETECTION_CONF_THRESHOLD: float = OPERATIONAL_SCORE_THRESHOLD
IOU_MATCH_THRESHOLD: float = 0.50
PHANTOM_IOU_MAX: float = 0.30
MAX_DETECTIONS: int = 300

# Tham số phòng thủ & quét Pareto (Table 4)
DEFAULT_SQD_DIST_THRESH: float = 0.15
DEFAULT_CONTAINMENT_IOMIN_THRESH: float = 0.50
SQD_PARETO_RADII: Tuple[float, ...] = (0.05, 0.08, 0.10, 0.15, 0.20)
CONTAINMENT_PARETO_THRESHOLDS: Tuple[float, ...] = (0.30, 0.50, 0.70)

# Tham số quét độ nhạy (Table 2) & tổng quát hóa liên lớp (Table 3)
BUDGET_SWEEP_EPSILONS: Tuple[int, ...] = (2, 4, 8, 12, 16)
ITERATION_SWEEP_STEPS: Tuple[int, ...] = (2, 4, 8, 15, 30)
DOSE_RESPONSE_K_BG: Tuple[int, ...] = (5, 10, 25, 50, 100, 200)
CROSS_CLASS_TARGETS: Dict[int, str] = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
}

# Tham số Phẫu thuật Nhân quả 2x2 (Causal Surgery - Task 5)
CAUSAL_CHECKPOINT_ID: str = MODEL_NAME
DEFAULT_CAUSAL_ATTACKS: Tuple[str, ...] = ("EQF", "EQF_Preserve", "DQF")
CAUSAL_DEFAULT_COHORT_SIZE: int = COHORT_SIZE
CAUSAL_DEFAULT_COHORT_SEED: int = 42
CAUSAL_DEFAULT_TARGET_CLASS: int = DEFAULT_TARGET_CLASS
CAUSAL_DEFAULT_IMAGE_SIZE: int = IMG_SIZE
CAUSAL_DEFAULT_EPSILON: float = EPSILON_L_INF
CAUSAL_DEFAULT_ALPHA: float = PGD_STEP_SIZE
CAUSAL_DEFAULT_PGD_STEPS: int = PGD_NUM_STEPS
CAUSAL_EQF_FAKE_QUERIES: int = EQF_FAKE_QUERIES
CAUSAL_DQF_FAKE_QUERIES: int = DQF_FAKE_QUERIES
CAUSAL_FG_PRESERVATION_WEIGHT: float = FG_PRESERVATION_WEIGHT
CAUSAL_SCORE_THRESHOLD: float = OPERATIONAL_SCORE_THRESHOLD
CAUSAL_MAX_DETECTIONS: int = MAX_DETECTIONS
CAUSAL_IOU_MATCH_THRESHOLD: float = IOU_MATCH_THRESHOLD
CAUSAL_PHANTOM_IOU_MAX: float = PHANTOM_IOU_MAX
CAUSAL_BOOTSTRAP_REPLICATES: int = 10_000
CAUSAL_BOOTSTRAP_SEED: int = 42

# Phiên bản schema & cấu hình kiểm định thống kê
TELEMETRY_SCHEMA_VERSION: str = "3.0"
DEFAULT_BOOTSTRAP_REPLICATES: int = 10_000
TARGET_FPR: float = 0.05


# -----------------------------------------------------------------------------
# 4. CẬP NHẬT ĐỘNG CẤU HÌNH & GETTERS (DYNAMIC PATH & PARAMETER GETTERS)
# -----------------------------------------------------------------------------
def update_experiment_paths(
    folder_image: Optional[Union[str, Path]] = None,
    annotations: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    fig_dir: Optional[Union[str, Path]] = None,
    model: Optional[str] = None,
    pgd_steps: Optional[int] = None,
    eps_l_inf: Optional[float] = None,
    pgd_step_size: Optional[float] = None,
    img_size: Optional[int] = None,
    sampling_mode: Optional[str] = None,
    dataset_seed: Optional[int] = None,
    pgd_restarts: Optional[int] = None,
    pgd_random_start: Optional[bool] = None,
) -> None:
    """
    Cập nhật động toàn bộ đường dẫn và siêu tham số từ CLI / Orchestrator
    theo đúng chuẩn template Paper 1.
    """
    global COCO_VAL_DIR, COCO_ANN_FILE, OUTPUTS_DIR, LOGS_DIR, RAW_CSV_DIR
    global SUMMARY_JSON_DIR, TABLES_DIR, AUDIT_STREAMS_DIR, ADV_CACHE_DIR, FIG_DIR
    global MODEL_NAME, CAUSAL_CHECKPOINT_ID, NUM_DECODER_LAYERS, NUM_QUERIES
    global PGD_NUM_STEPS, EPSILON_L_INF, PGD_STEP_SIZE, IMG_SIZE
    global SAMPLING_MODE, DATASET_SEED, PGD_RESTARTS, PGD_RANDOM_START

    if model is not None and str(model).strip():
        MODEL_NAME = resolve_model_name(model)
        CAUSAL_CHECKPOINT_ID = MODEL_NAME
        NUM_DECODER_LAYERS = infer_num_decoder_layers(MODEL_NAME)
        NUM_QUERIES = infer_num_queries(MODEL_NAME)

    if pgd_steps is not None and int(pgd_steps) > 0:
        PGD_NUM_STEPS = int(pgd_steps)

    if eps_l_inf is not None and float(eps_l_inf) > 0:
        EPSILON_L_INF = float(eps_l_inf)

    if pgd_step_size is not None and float(pgd_step_size) > 0:
        PGD_STEP_SIZE = float(pgd_step_size)

    if img_size is not None and int(img_size) > 0:
        IMG_SIZE = int(img_size)

    if sampling_mode is not None and str(sampling_mode).strip():
        SAMPLING_MODE = str(sampling_mode).strip().lower()

    if dataset_seed is not None:
        DATASET_SEED = int(dataset_seed)

    if pgd_restarts is not None and int(pgd_restarts) >= 1:
        PGD_RESTARTS = int(pgd_restarts)

    if pgd_random_start is not None:
        PGD_RANDOM_START = bool(pgd_random_start)

    if folder_image is not None and str(folder_image).strip():
        COCO_VAL_DIR = Path(folder_image).resolve()

    if annotations is not None and str(annotations).strip():
        COCO_ANN_FILE = Path(annotations).resolve()

    if output_dir is not None and str(output_dir).strip():
        OUTPUTS_DIR = Path(output_dir).resolve()
        LOGS_DIR = OUTPUTS_DIR / "logs"
        RAW_CSV_DIR = OUTPUTS_DIR / "raw_csv"
        SUMMARY_JSON_DIR = OUTPUTS_DIR / "summary_json"
        TABLES_DIR = OUTPUTS_DIR / "tables"
        AUDIT_STREAMS_DIR = OUTPUTS_DIR / "audit_streams"
        for sub in (OUTPUTS_DIR, LOGS_DIR, RAW_CSV_DIR, SUMMARY_JSON_DIR, TABLES_DIR, AUDIT_STREAMS_DIR):
            sub.mkdir(parents=True, exist_ok=True)

    if cache_dir is not None and str(cache_dir).strip():
        ADV_CACHE_DIR = Path(cache_dir).resolve()
        ADV_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if fig_dir is not None and str(fig_dir).strip():
        FIG_DIR = Path(fig_dir).resolve()
        FIG_DIR.mkdir(parents=True, exist_ok=True)


def resolve_pgd_schedule(
    eps_val: float,
    base_steps: Optional[int] = None,
) -> Tuple[int, float]:
    """
    Chuẩn hóa cặp (steps, alpha) theo ngân sách nhiễu L_inf:
      - Giữ cố định số bước lặp T = base_steps để không trộn lẫn hiệu ứng ngân sách và số bước.
      - Điều chỉnh kích thước bước alpha tỉ lệ trơn: min(PGD_STEP_SIZE, max(eps/4, 0.25/255)).
    """
    eff_steps = int(base_steps) if (base_steps is not None and int(base_steps) > 0) else int(PGD_NUM_STEPS)
    eps_f = float(eps_val)
    alpha = min(float(PGD_STEP_SIZE), max(eps_f / 4.0, 0.25 / 255.0))
    return eff_steps, float(alpha)


def get_outputs_dir() -> Path:
    return OUTPUTS_DIR


get_output_dir = get_outputs_dir


def get_logs_dir() -> Path:
    return LOGS_DIR


def get_raw_csv_dir() -> Path:
    return RAW_CSV_DIR


def get_summary_json_dir() -> Path:
    return SUMMARY_JSON_DIR


def get_tables_dir() -> Path:
    return TABLES_DIR


def get_audit_streams_dir() -> Path:
    return AUDIT_STREAMS_DIR


def get_adv_cache_dir() -> Path:
    return ADV_CACHE_DIR


def set_adv_cache_dir(new_dir: Union[str, Path]) -> None:
    """Cập nhật động đường dẫn thư mục cache đối kháng (tương thích ngược)."""
    update_experiment_paths(cache_dir=new_dir)


def get_fig_dir() -> Path:
    return FIG_DIR


def get_coco_val_dir() -> Path:
    return COCO_VAL_DIR


def get_coco_ann_file() -> Path:
    return COCO_ANN_FILE


def get_model_name() -> str:
    return MODEL_NAME


def get_num_queries() -> int:
    return NUM_QUERIES


def get_num_decoder_layers() -> int:
    return NUM_DECODER_LAYERS


def get_pgd_num_steps() -> int:
    return PGD_NUM_STEPS


def get_epsilon_l_inf() -> float:
    return EPSILON_L_INF


def get_pgd_step_size() -> float:
    return PGD_STEP_SIZE


def get_img_size() -> int:
    return IMG_SIZE


def get_sampling_mode() -> str:
    return SAMPLING_MODE


def get_dataset_seed() -> int:
    return DATASET_SEED


def get_pgd_restarts() -> int:
    return PGD_RESTARTS


def get_pgd_random_start() -> bool:
    return PGD_RANDOM_START


def get_device(preferred: Optional[str] = None) -> torch.device:
    """Xác định thiết bị tính toán PyTorch tối ưu (CUDA GPU hoặc Edge CPU)."""
    if preferred is not None and str(preferred).lower() != "auto":
        req = str(preferred).lower()
        if req in ("cuda", "gpu") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(req)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_runtime_threads(num_threads: int = 4) -> None:
    """Cấu hình số luồng CPU cho PyTorch trên phần cứng biên."""
    torch.set_num_threads(max(1, int(num_threads)))
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(max(1, int(num_threads)))
        except RuntimeError:
            pass
