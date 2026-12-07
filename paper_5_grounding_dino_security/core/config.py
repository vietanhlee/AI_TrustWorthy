# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.core.config
Mục đích: Quản lý cấu hình tập trung Zero-Hardcode (YAML + Dataclass + ENV + CLI) cho Paper 5.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PACKAGE_DIR: Path = Path(__file__).resolve().parent.parent
WORKSPACE_DIR: Path = PACKAGE_DIR.parent
DEFAULT_CONFIG_PATH: Path = PACKAGE_DIR / "configs" / "default.yaml"


@dataclass
class PathsConfig:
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
        for d in (
            self.output_dir,
            self.cache_dir,
            self.fig_dir,
            self.logs_dir,
            self.raw_csv_dir,
            self.summary_json_dir,
            self.tables_dir,
            self.audit_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class DatasetConfig:
    dataset_type: str = "coco"
    cohort_size: int = 400
    calibration_size: int = 100
    sampling_mode: str = "sequential"
    dataset_seed: int = 42
    num_negative_phrases: int = 5
    prompt_length_grid: List[int] = field(default_factory=lambda: [1, 5, 10, 20, 40, 80])
    hazard_negative_phrases: List[str] = field(default_factory=list)
    unseen_test_phrases: List[str] = field(default_factory=list)


@dataclass
class ModelsConfig:
    primary_model: str = "grounding_dino_tiny"
    cross_arch_models: List[str] = field(
        default_factory=lambda: ["grounding_dino_tiny", "grounding_dino_base", "owlv2_base", "rtdetr_r18"]
    )
    optional_yolo_world_weights: Optional[str] = None
    aliases: Dict[str, str] = field(default_factory=dict)
    tiny_offline_image_size: int = 128

    def resolve_model_id(self, name_or_alias: str) -> str:
        key = str(name_or_alias).strip()
        return self.aliases.get(key.lower(), self.aliases.get(key, key))

    def get_model_tag(self, name_or_alias: str) -> str:
        resolved = self.resolve_model_id(name_or_alias)
        return resolved.split("/")[-1].lower().replace("-", "_").replace(".", "_")


@dataclass
class AttackConfig:
    epsilon: float = 16.0 / 255.0
    alpha: float = 2.0 / 255.0
    pgd_steps: int = 10
    pgd_restarts: int = 1
    random_start: bool = True
    seeds: List[int] = field(default_factory=lambda: [42, 100, 2024])
    stability_seeds: List[int] = field(default_factory=lambda: [42, 100, 2024, 777, 9999])
    budget_sweep_eps_255: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    k_bg_encoder: int = 40
    k_dec_queries: int = 15
    sem_preserve_weight: float = 2.0
    adaptive_rtc_weight: float = 1.5
    adaptive_disp_weight: float = 0.8
    adaptive_min_dist: float = 0.15
    convergence_steps: List[int] = field(default_factory=lambda: [10, 20, 40])
    convergence_restarts: List[int] = field(default_factory=lambda: [1, 2, 3])


@dataclass
class DefenseConfig:
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    max_detections: int = 100
    iou_match_threshold: float = 0.50
    phantom_iou_max: float = 0.30
    rtc_max_discrepancy: float = 0.20
    rtc_min_raw_score: float = 0.25
    ssqd_center_dist: float = 0.12
    ssqd_iomin_threshold: float = 0.65
    nms_iou_threshold: float = 0.50
    soft_nms_sigma: float = 0.50
    dbscan_eps: float = 0.12
    elevated_box_threshold: float = 0.65
    jpeg_quality: int = 75
    gaussian_blur_sigma: float = 1.0
    bit_depth: int = 5


@dataclass
class EvalConfig:
    bootstrap_replicates: int = 10000
    bootstrap_seed: int = 42
    tost_delta_ms: float = 1.0
    tost_alpha: float = 0.05
    latency_warmup: int = 10
    latency_runs: int = 100
    inversion_margin_pp: float = 2.0
    cv_folds: int = 5
    aeb_corridor_x_bounds: List[float] = field(default_factory=lambda: [0.25, 0.75])
    aeb_corridor_y_min: float = 0.40
    telemetry_schema_version: str = "p5_v1.0"


@dataclass
class ExperimentConfig:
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
        def _conv(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if dataclasses.is_dataclass(obj):
                return {k: _conv(v) for k, v in dataclasses.asdict(obj).items()}
            if isinstance(obj, dict):
                return {str(k): _conv(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_conv(v) for v in obj]
            return obj

        return _conv(self)


def _resolve_path(raw: Union[str, Path], base_dir: Path) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None:
            out[k] = v
    return out


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy cấu hình YAML: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Cấu hình YAML phải là dict: {path}")
    return data


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
    ensure_dirs: bool = True,
) -> ExperimentConfig:
    raw = _load_yaml(DEFAULT_CONFIG_PATH)
    src = str(DEFAULT_CONFIG_PATH)
    if config_path is not None:
        cp = Path(config_path).resolve()
        raw = _deep_merge(raw, _load_yaml(cp))
        src = f"{DEFAULT_CONFIG_PATH} + {cp}"

    env_map = {
        "EDGE_SEC_P5_DATA_ROOT": ("paths", "data_root"),
        "EDGE_SEC_P5_COCO_VAL_DIR": ("paths", "coco_val_dir"),
        "EDGE_SEC_P5_COCO_ANN_FILE": ("paths", "coco_ann_file"),
        "EDGE_SEC_P5_OUTPUT_DIR": ("paths", "output_dir"),
        "EDGE_SEC_P5_CACHE_DIR": ("paths", "cache_dir"),
        "EDGE_SEC_P5_FIG_DIR": ("paths", "fig_dir"),
        "EDGE_SEC_P5_VOCAB_FILE": ("paths", "vocab_file"),
    }
    for env_key, (sec, field_name) in env_map.items():
        val = os.environ.get(env_key)
        if val:
            raw.setdefault(sec, {})[field_name] = val

    if cli_overrides:
        raw = _deep_merge(raw, cli_overrides)

    p_raw = raw["paths"]
    data_root = _resolve_path(p_raw["data_root"], PACKAGE_DIR)
    paths_cfg = PathsConfig(
        data_root=data_root,
        coco_val_dir=_resolve_path(p_raw["coco_val_dir"], data_root),
        coco_ann_file=_resolve_path(p_raw["coco_ann_file"], data_root),
        vocab_file=_resolve_path(p_raw["vocab_file"], PACKAGE_DIR) if p_raw.get("vocab_file") else None,
        output_dir=_resolve_path(p_raw["output_dir"], PACKAGE_DIR),
        cache_dir=_resolve_path(p_raw["cache_dir"], PACKAGE_DIR),
        fig_dir=_resolve_path(p_raw["fig_dir"], PACKAGE_DIR),
    )
    if ensure_dirs:
        paths_cfg.ensure_dirs()

    d_raw, m_raw, a_raw, def_raw, e_raw = (
        raw["dataset"],
        raw["models"],
        raw["attack"],
        raw["defense"],
        raw["evaluation"],
    )
    return ExperimentConfig(
        paths=paths_cfg,
        dataset=DatasetConfig(
            dataset_type=str(d_raw["dataset_type"]),
            cohort_size=int(d_raw["cohort_size"]),
            calibration_size=int(d_raw["calibration_size"]),
            sampling_mode=str(d_raw["sampling_mode"]),
            dataset_seed=int(d_raw["dataset_seed"]),
            num_negative_phrases=int(d_raw["num_negative_phrases"]),
            prompt_length_grid=[int(x) for x in d_raw["prompt_length_grid"]],
            hazard_negative_phrases=[str(x) for x in d_raw.get("hazard_negative_phrases", [])],
            unseen_test_phrases=[str(x) for x in d_raw.get("unseen_test_phrases", [])],
        ),
        models=ModelsConfig(
            primary_model=str(m_raw["primary_model"]),
            cross_arch_models=[str(x) for x in m_raw["cross_arch_models"]],
            optional_yolo_world_weights=m_raw.get("optional_yolo_world_weights"),
            aliases={str(k): str(v) for k, v in m_raw.get("aliases", {}).items()},
            tiny_offline_image_size=int(m_raw.get("tiny_offline_image_size", 128)),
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
            k_bg_encoder=int(a_raw["k_bg_encoder"]),
            k_dec_queries=int(a_raw["k_dec_queries"]),
            sem_preserve_weight=float(a_raw["sem_preserve_weight"]),
            adaptive_rtc_weight=float(a_raw["adaptive_rtc_weight"]),
            adaptive_disp_weight=float(a_raw["adaptive_disp_weight"]),
            adaptive_min_dist=float(a_raw["adaptive_min_dist"]),
            convergence_steps=[int(x) for x in a_raw["convergence_steps"]],
            convergence_restarts=[int(x) for x in a_raw["convergence_restarts"]],
        ),
        defense=DefenseConfig(
            box_threshold=float(def_raw["box_threshold"]),
            text_threshold=float(def_raw["text_threshold"]),
            max_detections=int(def_raw["max_detections"]),
            iou_match_threshold=float(def_raw["iou_match_threshold"]),
            phantom_iou_max=float(def_raw["phantom_iou_max"]),
            rtc_max_discrepancy=float(def_raw["rtc_max_discrepancy"]),
            rtc_min_raw_score=float(def_raw["rtc_min_raw_score"]),
            ssqd_center_dist=float(def_raw["ssqd_center_dist"]),
            ssqd_iomin_threshold=float(def_raw["ssqd_iomin_threshold"]),
            nms_iou_threshold=float(def_raw["nms_iou_threshold"]),
            soft_nms_sigma=float(def_raw["soft_nms_sigma"]),
            dbscan_eps=float(def_raw["dbscan_eps"]),
            elevated_box_threshold=float(def_raw["elevated_box_threshold"]),
            jpeg_quality=int(def_raw["jpeg_quality"]),
            gaussian_blur_sigma=float(def_raw["gaussian_blur_sigma"]),
            bit_depth=int(def_raw["bit_depth"]),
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
            aeb_corridor_x_bounds=[float(x) for x in e_raw["aeb_corridor_x_bounds"]],
            aeb_corridor_y_min=float(e_raw["aeb_corridor_y_min"]),
            telemetry_schema_version=str(e_raw["telemetry_schema_version"]),
        ),
        tiny_offline=bool(raw.get("tiny_offline", False)),
        device=raw.get("device"),
        config_source=src,
    )


def build_common_argparser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--folder-image", type=str, default=None)
    parser.add_argument("--annotations", type=str, default=None)
    parser.add_argument("--vocab-file", type=str, default=None)
    parser.add_argument("--dataset-type", type=str, default=None, choices=["coco", "synthetic"])
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--fig-dir", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--yolo-world-weights", type=str, default=None)
    parser.add_argument("--cohort-size", type=int, default=None)
    parser.add_argument("--calibration-size", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--eps-255", type=float, default=None)
    parser.add_argument("--pgd-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--tiny-offline", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace, ensure_dirs: bool = True) -> ExperimentConfig:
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
    if args.model:
        overrides.setdefault("models", {})["primary_model"] = str(args.model)
    if args.yolo_world_weights:
        overrides.setdefault("models", {})["optional_yolo_world_weights"] = str(args.yolo_world_weights)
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
        overrides.setdefault("evaluation", {})["bootstrap_replicates"] = 200
        overrides.setdefault("evaluation", {})["latency_warmup"] = 2
        overrides.setdefault("evaluation", {})["latency_runs"] = 10
    return load_config(config_path=args.config, cli_overrides=overrides, ensure_dirs=ensure_dirs)
