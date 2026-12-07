# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.core.config
Mục đích: Quản lý cấu hình tập trung bất biến theo phiên chạy (Zero-Hardcode Single Source of Truth)
nạp từ YAML + ghi đè theo chuỗi ưu tiên: YAML default < custom --config < ENV < CLI.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import yaml

# Ngăn xung đột OpenMP trên Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PACKAGE_DIR: Path = Path(__file__).resolve().parent.parent
WORKSPACE_DIR: Path = PACKAGE_DIR.parent
DEFAULT_CONFIG_PATH: Path = PACKAGE_DIR / "configs" / "default.yaml"


@dataclass
class PathsConfig:
    """Quản lý đường dẫn động cho dữ liệu, cache, bảng biểu và đồ thị."""

    data_root: Path
    coco_val_dir: Path
    coco_ann_file: Path
    vocab_file: Optional[Path]
    output_dir: Path
    cache_dir: Path
    fig_dir: Path

    @property
    def logs_dir(self) -> Path:
        return self.output_dir / "logs"

    @property
    def raw_csv_dir(self) -> Path:
        return self.output_dir / "raw_csv"

    @property
    def summary_json_dir(self) -> Path:
        return self.output_dir / "summary_json"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def audit_dir(self) -> Path:
        return self.output_dir / "audit"

    def ensure_dirs(self) -> None:
        """Tạo sẵn toàn bộ thư mục đầu ra khi khởi chạy."""
        for directory in (
            self.output_dir,
            self.cache_dir,
            self.fig_dir,
            self.logs_dir,
            self.raw_csv_dir,
            self.summary_json_dir,
            self.tables_dir,
            self.audit_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass
class DatasetConfig:
    """Cấu hình tập dữ liệu và tập khái niệm zero-shot / open-set."""

    dataset_type: str = "coco"
    cohort_size: int = 500
    calibration_size: int = 200
    sampling_mode: str = "sequential"
    dataset_seed: int = 42
    prompt_template: str = "a photo of a {label}"
    max_concepts_per_image: int = 80
    safety_negative_concepts: List[str] = field(default_factory=list)


@dataclass
class ModelsConfig:
    """Cấu hình danh sách checkpoint đối chứng và bảng ánh xạ alias."""

    primary_models: List[str] = field(default_factory=lambda: ["clip_b16", "siglip_b16"])
    cross_arch_models: List[str] = field(
        default_factory=lambda: [
            "clip_b16",
            "clip_l14",
            "siglip_b16",
            "siglip2_b16",
            "align_base",
            "blip_itm_coco",
        ]
    )
    aliases: Dict[str, str] = field(default_factory=dict)
    tiny_offline_image_size: int = 32

    def resolve_model_id(self, name_or_alias: str) -> str:
        """Ánh xạ alias ngắn gọn sang HuggingFace checkpoint ID đầy đủ."""
        key = str(name_or_alias).strip()
        return self.aliases.get(key.lower(), self.aliases.get(key, key))

    def get_model_tag(self, name_or_alias: str) -> str:
        """Tạo định danh an toàn cho tên file cache/JSON từ checkpoint ID."""
        resolved = self.resolve_model_id(name_or_alias)
        return resolved.split("/")[-1].lower().replace("-", "_").replace(".", "_")


@dataclass
class AttackConfig:
    """Siêu tham số tấn công PGD, dải quét ngân sách và trọng số kiểm soát."""

    epsilon: float = 16.0 / 255.0
    alpha: float = 2.0 / 255.0
    pgd_steps: int = 15
    pgd_restarts: int = 1
    random_start: bool = True
    seeds: List[int] = field(default_factory=lambda: [42, 100, 2024])
    stability_seeds: List[int] = field(default_factory=lambda: [42, 100, 2024, 777, 9999])
    budget_sweep_eps_255: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    dose_response_k_concepts: List[int] = field(default_factory=lambda: [1, 5, 10, 20, 40])
    default_k_flood: int = 15
    fg_preserve_weight: float = 2.0
    mem_damp_weights: List[float] = field(default_factory=lambda: [1.0, 5.0, 20.0, 50.0])
    adaptive_hhg_weight: float = 1.5
    adaptive_ortho_weight: float = 0.5
    convergence_steps: List[int] = field(default_factory=lambda: [10, 20, 40])
    convergence_restarts: List[int] = field(default_factory=lambda: [1, 2, 3])


@dataclass
class DefenseConfig:
    """Tham số phòng thủ HHG và các baseline hậu kiểm / tiền xử lý."""

    activation_threshold: float = 0.50
    target_fpr: float = 0.05
    temperature_grid: List[float] = field(default_factory=lambda: [0.5, 1.0, 1.5, 2.0, 3.0])
    threshold_grid: List[float] = field(default_factory=lambda: [0.50, 0.65, 0.75, 0.85, 0.92])
    topk_cap_k: int = 5
    jpeg_quality: int = 75
    gaussian_blur_sigma: float = 1.0
    bit_depth: int = 5
    tta_num_crops: int = 4


@dataclass
class EvalConfig:
    """Siêu tham số thống kê, đo độ trễ TOST và hồi quy kiểm chứng."""

    bootstrap_replicates: int = 10000
    bootstrap_seed: int = 42
    tost_delta_ms: float = 1.0
    tost_alpha: float = 0.05
    latency_warmup: int = 10
    latency_runs: int = 100
    inversion_margin_pp: float = 2.0
    cv_folds: int = 5
    rag_top_k: int = 5
    telemetry_schema_version: str = "p4_v1.0"


@dataclass
class ExperimentConfig:
    """Cấu hình gốc hoàn chỉnh cho một phiên thực nghiệm Paper 4."""

    paths: PathsConfig
    dataset: DatasetConfig
    models: ModelsConfig
    attack: AttackConfig
    defense: DefenseConfig
    evaluation: EvalConfig
    tiny_offline: bool = False
    device: Optional[str] = None
    config_source: str = ""

    def to_serializable_dict(self) -> Dict[str, Any]:
        """Chuyển toàn bộ cấu hình sang dict chuẩn JSON để ghi run_manifest."""

        def _convert(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if dataclasses.is_dataclass(obj):
                return {k: _convert(v) for k, v in dataclasses.asdict(obj).items()}
            if isinstance(obj, dict):
                return {str(k): _convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_convert(v) for v in obj]
            return obj

        return _convert(self)


def _resolve_path(raw: Union[str, Path], base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        elif v is not None:
            merged[k] = v
    return merged


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình YAML: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Cấu hình YAML phải là ánh xạ key-value: {path}")
    return data


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
    ensure_dirs: bool = True,
) -> ExperimentConfig:
    """
    Nạp cấu hình theo thứ tự ưu tiên chuẩn:
      1. configs/default.yaml
      2. Tệp --config tùy chọn (nếu cung cấp)
      3. Biến môi trường EDGE_SEC_P4_*
      4. Tham số CLI truyền vào
    """
    raw = _load_yaml(DEFAULT_CONFIG_PATH)
    source_desc = str(DEFAULT_CONFIG_PATH)
    if config_path is not None:
        custom_path = Path(config_path).resolve()
        raw = _deep_merge(raw, _load_yaml(custom_path))
        source_desc = f"{DEFAULT_CONFIG_PATH} + {custom_path}"

    # Ghi đè từ biến môi trường (ưu tiên cao hơn YAML)
    env_map = {
        "EDGE_SEC_P4_DATA_ROOT": ("paths", "data_root"),
        "EDGE_SEC_P4_COCO_VAL_DIR": ("paths", "coco_val_dir"),
        "EDGE_SEC_P4_COCO_ANN_FILE": ("paths", "coco_ann_file"),
        "EDGE_SEC_P4_OUTPUT_DIR": ("paths", "output_dir"),
        "EDGE_SEC_P4_CACHE_DIR": ("paths", "cache_dir"),
        "EDGE_SEC_P4_FIG_DIR": ("paths", "fig_dir"),
        "EDGE_SEC_P4_VOCAB_FILE": ("paths", "vocab_file"),
    }
    for env_key, (section, field_name) in env_map.items():
        val = os.environ.get(env_key)
        if val:
            raw.setdefault(section, {})[field_name] = val

    if cli_overrides:
        raw = _deep_merge(raw, cli_overrides)

    p_raw = raw["paths"]
    data_root = _resolve_path(p_raw["data_root"], PACKAGE_DIR)
    coco_val_dir = _resolve_path(p_raw["coco_val_dir"], data_root)
    coco_ann_file = _resolve_path(p_raw["coco_ann_file"], data_root)
    vocab_file = _resolve_path(p_raw["vocab_file"], PACKAGE_DIR) if p_raw.get("vocab_file") else None
    output_dir = _resolve_path(p_raw["output_dir"], PACKAGE_DIR)
    cache_dir = _resolve_path(p_raw["cache_dir"], PACKAGE_DIR)
    fig_dir = _resolve_path(p_raw["fig_dir"], PACKAGE_DIR)

    paths_cfg = PathsConfig(
        data_root=data_root,
        coco_val_dir=coco_val_dir,
        coco_ann_file=coco_ann_file,
        vocab_file=vocab_file,
        output_dir=output_dir,
        cache_dir=cache_dir,
        fig_dir=fig_dir,
    )
    if ensure_dirs:
        paths_cfg.ensure_dirs()

    d_raw = raw["dataset"]
    m_raw = raw["models"]
    a_raw = raw["attack"]
    def_raw = raw["defense"]
    e_raw = raw["evaluation"]

    cfg = ExperimentConfig(
        paths=paths_cfg,
        dataset=DatasetConfig(
            dataset_type=str(d_raw["dataset_type"]),
            cohort_size=int(d_raw["cohort_size"]),
            calibration_size=int(d_raw["calibration_size"]),
            sampling_mode=str(d_raw["sampling_mode"]),
            dataset_seed=int(d_raw["dataset_seed"]),
            prompt_template=str(d_raw["prompt_template"]),
            max_concepts_per_image=int(d_raw["max_concepts_per_image"]),
            safety_negative_concepts=[str(c) for c in d_raw.get("safety_negative_concepts", [])],
        ),
        models=ModelsConfig(
            primary_models=[str(x) for x in m_raw["primary_models"]],
            cross_arch_models=[str(x) for x in m_raw["cross_arch_models"]],
            aliases={str(k): str(v) for k, v in m_raw.get("aliases", {}).items()},
            tiny_offline_image_size=int(m_raw.get("tiny_offline_image_size", 32)),
        ),
        attack=AttackConfig(
            epsilon=float(a_raw["epsilon"]),
            alpha=float(a_raw["alpha"]),
            pgd_steps=int(a_raw["pgd_steps"]),
            pgd_restarts=int(a_raw["pgd_restarts"]),
            random_start=bool(a_raw["random_start"]),
            seeds=[int(s) for s in a_raw["seeds"]],
            stability_seeds=[int(s) for s in a_raw["stability_seeds"]],
            budget_sweep_eps_255=[float(x) for x in a_raw["budget_sweep_eps_255"]],
            dose_response_k_concepts=[int(x) for x in a_raw["dose_response_k_concepts"]],
            default_k_flood=int(a_raw["default_k_flood"]),
            fg_preserve_weight=float(a_raw["fg_preserve_weight"]),
            mem_damp_weights=[float(x) for x in a_raw["mem_damp_weights"]],
            adaptive_hhg_weight=float(a_raw["adaptive_hhg_weight"]),
            adaptive_ortho_weight=float(a_raw["adaptive_ortho_weight"]),
            convergence_steps=[int(x) for x in a_raw["convergence_steps"]],
            convergence_restarts=[int(x) for x in a_raw["convergence_restarts"]],
        ),
        defense=DefenseConfig(
            activation_threshold=float(def_raw["activation_threshold"]),
            target_fpr=float(def_raw["target_fpr"]),
            temperature_grid=[float(x) for x in def_raw["temperature_grid"]],
            threshold_grid=[float(x) for x in def_raw["threshold_grid"]],
            topk_cap_k=int(def_raw["topk_cap_k"]),
            jpeg_quality=int(def_raw["jpeg_quality"]),
            gaussian_blur_sigma=float(def_raw["gaussian_blur_sigma"]),
            bit_depth=int(def_raw["bit_depth"]),
            tta_num_crops=int(def_raw["tta_num_crops"]),
        ),
        evaluation=EvalConfig(
            bootstrap_replicates=int(e_raw["bootstrap_replicates"]),
            bootstrap_seed=int(e_raw["bootstrap_seed"]),
            tost_delta_ms=float(e_raw["tost_delta_ms"]),
            tost_alpha=float(e_raw["tost_alpha"]),
            latency_warmup=int(e_raw["latency_warmup"]),
            latency_runs=int(e_raw["latency_runs"]),
            inversion_margin_pp=float(e_raw["inversion_margin_pp"]),
            cv_folds=int(e_raw["cv_folds"]),
            rag_top_k=int(e_raw["rag_top_k"]),
            telemetry_schema_version=str(e_raw["telemetry_schema_version"]),
        ),
        tiny_offline=bool(raw.get("tiny_offline", False)),
        device=raw.get("device"),
        config_source=source_desc,
    )
    return cfg


def build_common_argparser(description: str) -> argparse.ArgumentParser:
    """Bộ phân tích CLI chuẩn dùng chung cho mọi Task 0..9 và Master Orchestrator."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn tệp YAML cấu hình tùy chỉnh.")
    parser.add_argument("--data-root", type=str, default=None, help="Thư mục gốc chứa dữ liệu.")
    parser.add_argument("--folder-image", type=str, default=None, help="Thư mục ảnh đánh giá.")
    parser.add_argument("--annotations", type=str, default=None, help="Tệp JSON annotations chuẩn COCO.")
    parser.add_argument("--vocab-file", type=str, default=None, help="Tệp YAML/JSON/TXT chứa từ vựng khái niệm ngoài.")
    parser.add_argument("--dataset-type", type=str, default=None, choices=["coco", "image_folder", "synthetic"])
    parser.add_argument("--output-dir", type=str, default=None, help="Thư mục lưu kết quả JSON/CSV/tables.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Thư mục lưu adversarial cache.")
    parser.add_argument("--fig-dir", type=str, default=None, help="Thư mục lưu đồ thị vector PDF/PNG.")
    parser.add_argument("--models", nargs="+", default=None, help="Danh sách model chính cần chạy.")
    parser.add_argument("--cohort-size", type=int, default=None, help="Số lượng ảnh cohort đánh giá.")
    parser.add_argument("--calibration-size", type=int, default=None, help="Số lượng ảnh cohort hiệu chuẩn.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Danh sách random seeds.")
    parser.add_argument("--eps-255", type=float, default=None, help="Ngân sách nhiễu L_inf (thang /255).")
    parser.add_argument("--pgd-steps", type=int, default=None, help="Số bước lặp PGD.")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị tính toán (cuda/cpu/auto).")
    parser.add_argument(
        "--tiny-offline",
        action="store_true",
        help="Chế độ kiểm thử nhanh offline bằng tiny HuggingFace configs (không tải weights).",
    )
    return parser


def config_from_args(args: argparse.Namespace, ensure_dirs: bool = True) -> ExperimentConfig:
    """Chuyển đổi argparse.Namespace thành ExperimentConfig đã hợp nhất sạch."""
    overrides: Dict[str, Any] = {}
    if args.data_root:
        overrides.setdefault("paths", {})["data_root"] = args.data_root
    if args.folder_image:
        overrides.setdefault("paths", {})["coco_val_dir"] = args.folder_image
    if args.annotations:
        overrides.setdefault("paths", {})["coco_ann_file"] = args.annotations
    if args.vocab_file:
        overrides.setdefault("paths", {})["vocab_file"] = args.vocab_file
    if args.output_dir:
        overrides.setdefault("paths", {})["output_dir"] = args.output_dir
    if args.cache_dir:
        overrides.setdefault("paths", {})["cache_dir"] = args.cache_dir
    if args.fig_dir:
        overrides.setdefault("paths", {})["fig_dir"] = args.fig_dir
    if args.dataset_type:
        overrides.setdefault("dataset", {})["dataset_type"] = args.dataset_type
    if args.cohort_size is not None:
        overrides.setdefault("dataset", {})["cohort_size"] = int(args.cohort_size)
    if args.calibration_size is not None:
        overrides.setdefault("dataset", {})["calibration_size"] = int(args.calibration_size)
    if args.models:
        overrides.setdefault("models", {})["primary_models"] = list(args.models)
    if args.seeds:
        overrides.setdefault("attack", {})["seeds"] = [int(s) for s in args.seeds]
    if args.eps_255 is not None:
        overrides.setdefault("attack", {})["epsilon"] = float(args.eps_255) / 255.0
    if args.pgd_steps is not None:
        overrides.setdefault("attack", {})["pgd_steps"] = int(args.pgd_steps)
    if args.device:
        overrides["device"] = args.device
    if getattr(args, "tiny_offline", False):
        overrides["tiny_offline"] = True
        # Trong chế độ kiểm thử offline, giảm số bootstrap và warmup để chạy nhanh nhưng vẫn giữ nguyên logic
        overrides.setdefault("evaluation", {})["bootstrap_replicates"] = 200
        overrides.setdefault("evaluation", {})["latency_warmup"] = 2
        overrides.setdefault("evaluation", {})["latency_runs"] = 10
    return load_config(config_path=args.config, cli_overrides=overrides, ensure_dirs=ensure_dirs)
