# -*- coding: utf-8 -*-
"""Quản lý cấu hình Zero-Hardcode (YAML + Dataclass + ENV + CLI) cho Paper 6."""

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
DEFAULT_CONFIG_PATH: Path = PACKAGE_DIR / "configs" / "default.yaml"


@dataclass
class PathsConfig:
    data_root: Path
    coco_val_dir: Path
    coco_ann_file: Path
    output_dir: Path
    cache_dir: Path
    fig_dir: Path

    @property
    def logs_dir(self) -> Path:
        return self.output_dir / "logs"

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
        for d in (self.output_dir, self.cache_dir, self.fig_dir, self.logs_dir, self.summary_json_dir, self.tables_dir, self.audit_dir):
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class DatasetConfig:
    dataset_type: str = "coco"
    cohort_size: int = 400
    calibration_size: int = 100
    sampling_mode: str = "sequential"
    dataset_seed: int = 42
    num_negative_concepts: int = 5
    pope_prompt_template: str = "Question: Is there a {label} in the image? Answer:"


@dataclass
class ModelsConfig:
    primary_retrieval_model: str = "blip2_itm_vit_g"
    generative_models: List[str] = field(default_factory=lambda: ["blip2_opt_2_7b", "instructblip_vicuna_7b"])
    baseline_no_qformer_model: str = "blip1_itm_coco"
    aliases: Dict[str, str] = field(default_factory=dict)
    tiny_offline_image_size: int = 32
    tiny_offline_num_queries: int = 8

    def resolve_model_id(self, alias: str) -> str:
        k = str(alias).strip()
        return self.aliases.get(k.lower(), self.aliases.get(k, k))

    def get_model_tag(self, alias: str) -> str:
        return self.resolve_model_id(alias).split("/")[-1].lower().replace("-", "_").replace(".", "_")


@dataclass
class AttackConfig:
    epsilon: float = 16.0 / 255.0
    alpha: float = 2.0 / 255.0
    pgd_steps: int = 15
    pgd_restarts: int = 1
    random_start: bool = True
    seeds: List[int] = field(default_factory=lambda: [42, 100, 2024])
    budget_sweep_eps_255: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    mem_damp_weight: float = 10.0
    enable_llm_pgd: bool = False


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
    telemetry_schema_version: str = "p6_v1.0"


@dataclass
class ExperimentConfig:
    paths: PathsConfig
    dataset: DatasetConfig
    models: ModelsConfig
    attack: AttackConfig
    evaluation: EvalConfig
    tiny_offline: bool = False
    device: Optional[str] = None
    config_source: str = ""

    def to_serializable_dict(self) -> Dict[str, Any]:
        def _c(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if dataclasses.is_dataclass(obj):
                return {k: _c(v) for k, v in dataclasses.asdict(obj).items()}
            if isinstance(obj, dict):
                return {str(k): _c(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_c(v) for v in obj]
            return obj

        return _c(self)


def _resolve_path(raw: Union[str, Path], base: Path) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def _deep_merge(base: Dict[str, Any], ov: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in ov.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None:
            out[k] = v
    return out


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
    ensure_dirs: bool = True,
) -> ExperimentConfig:
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    src = str(DEFAULT_CONFIG_PATH)
    if config_path is not None:
        cp = Path(config_path).resolve()
        with open(cp, "r", encoding="utf-8") as f:
            raw = _deep_merge(raw, yaml.safe_load(f) or {})
        src = f"{DEFAULT_CONFIG_PATH} + {cp}"
    for env_k, (sec, fld) in {
        "EDGE_SEC_P6_DATA_ROOT": ("paths", "data_root"),
        "EDGE_SEC_P6_OUTPUT_DIR": ("paths", "output_dir"),
        "EDGE_SEC_P6_CACHE_DIR": ("paths", "cache_dir"),
        "EDGE_SEC_P6_FIG_DIR": ("paths", "fig_dir"),
    }.items():
        if os.environ.get(env_k):
            raw.setdefault(sec, {})[fld] = os.environ[env_k]
    if cli_overrides:
        raw = _deep_merge(raw, cli_overrides)

    p = raw["paths"]
    dr = _resolve_path(p["data_root"], PACKAGE_DIR)
    pcfg = PathsConfig(
        data_root=dr,
        coco_val_dir=_resolve_path(p["coco_val_dir"], dr),
        coco_ann_file=_resolve_path(p["coco_ann_file"], dr),
        output_dir=_resolve_path(p["output_dir"], PACKAGE_DIR),
        cache_dir=_resolve_path(p["cache_dir"], PACKAGE_DIR),
        fig_dir=_resolve_path(p["fig_dir"], PACKAGE_DIR),
    )
    if ensure_dirs:
        pcfg.ensure_dirs()
    d, m, a, e = raw["dataset"], raw["models"], raw["attack"], raw["evaluation"]
    return ExperimentConfig(
        paths=pcfg,
        dataset=DatasetConfig(
            dataset_type=str(d["dataset_type"]),
            cohort_size=int(d["cohort_size"]),
            calibration_size=int(d["calibration_size"]),
            sampling_mode=str(d["sampling_mode"]),
            dataset_seed=int(d["dataset_seed"]),
            num_negative_concepts=int(d["num_negative_concepts"]),
            pope_prompt_template=str(d["pope_prompt_template"]),
        ),
        models=ModelsConfig(
            primary_retrieval_model=str(m["primary_retrieval_model"]),
            generative_models=[str(x) for x in m["generative_models"]],
            baseline_no_qformer_model=str(m["baseline_no_qformer_model"]),
            aliases={str(k): str(v) for k, v in m.get("aliases", {}).items()},
            tiny_offline_image_size=int(m.get("tiny_offline_image_size", 32)),
            tiny_offline_num_queries=int(m.get("tiny_offline_num_queries", 8)),
        ),
        attack=AttackConfig(
            epsilon=float(a["epsilon"]),
            alpha=float(a["alpha"]),
            pgd_steps=int(a["pgd_steps"]),
            pgd_restarts=int(a["pgd_restarts"]),
            random_start=bool(a["random_start"]),
            seeds=[int(s) for s in a["seeds"]],
            budget_sweep_eps_255=[float(x) for x in a["budget_sweep_eps_255"]],
            mem_damp_weight=float(a["mem_damp_weight"]),
            enable_llm_pgd=bool(a.get("enable_llm_pgd", False)),
        ),
        evaluation=EvalConfig(
            bootstrap_replicates=int(e["bootstrap_replicates"]),
            bootstrap_seed=int(e["bootstrap_seed"]),
            tost_delta_ms=float(e["tost_delta_ms"]),
            tost_alpha=float(e["tost_alpha"]),
            latency_warmup=int(e["latency_warmup"]),
            latency_runs=int(e["latency_runs"]),
            inversion_margin_pp=float(e["inversion_margin_pp"]),
            cv_folds=int(e["cv_folds"]),
            telemetry_schema_version=str(e["telemetry_schema_version"]),
        ),
        tiny_offline=bool(raw.get("tiny_offline", False)),
        device=raw.get("device"),
        config_source=src,
    )


def build_common_argparser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--fig-dir", type=str, default=None)
    parser.add_argument("--dataset-type", type=str, default=None, choices=["coco", "synthetic"])
    parser.add_argument("--cohort-size", type=int, default=None)
    parser.add_argument("--calibration-size", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--pgd-steps", type=int, default=None)
    parser.add_argument("--enable-llm-pgd", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--tiny-offline", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace, ensure_dirs: bool = True) -> ExperimentConfig:
    ov: Dict[str, Any] = {}
    if args.data_root:
        ov.setdefault("paths", {})["data_root"] = args.data_root
    if args.output_dir:
        ov.setdefault("paths", {})["output_dir"] = args.output_dir
    if args.cache_dir:
        ov.setdefault("paths", {})["cache_dir"] = args.cache_dir
    if args.fig_dir:
        ov.setdefault("paths", {})["fig_dir"] = args.fig_dir
    if args.dataset_type:
        ov.setdefault("dataset", {})["dataset_type"] = args.dataset_type
    if args.cohort_size is not None:
        ov.setdefault("dataset", {})["cohort_size"] = int(args.cohort_size)
    if args.calibration_size is not None:
        ov.setdefault("dataset", {})["calibration_size"] = int(args.calibration_size)
    if args.seeds:
        ov.setdefault("attack", {})["seeds"] = [int(s) for s in args.seeds]
    if args.pgd_steps is not None:
        ov.setdefault("attack", {})["pgd_steps"] = int(args.pgd_steps)
    if getattr(args, "enable_llm_pgd", False):
        ov.setdefault("attack", {})["enable_llm_pgd"] = True
    if args.device:
        ov["device"] = args.device
    if getattr(args, "tiny_offline", False):
        ov["tiny_offline"] = True
        ov.setdefault("evaluation", {})["bootstrap_replicates"] = 200
        ov.setdefault("evaluation", {})["latency_warmup"] = 2
        ov.setdefault("evaluation", {})["latency_runs"] = 6
    return load_config(config_path=args.config, cli_overrides=ov, ensure_dirs=ensure_dirs)
