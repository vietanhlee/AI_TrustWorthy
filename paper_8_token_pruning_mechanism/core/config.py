# -*- coding: utf-8 -*-
"""Quản lý cấu hình Zero-Hardcode cho Paper 8."""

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
    def summary_json_dir(self) -> Path:
        return self.output_dir / "summary_json"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def audit_dir(self) -> Path:
        return self.output_dir / "audit"

    def ensure_dirs(self) -> None:
        for d in (self.output_dir, self.cache_dir, self.fig_dir, self.summary_json_dir, self.tables_dir, self.audit_dir):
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
    primary_model: str = "llava_1_5_7b"
    cross_arch_models: List[str] = field(default_factory=lambda: ["llava_1_5_7b", "qwen2_vl_2b", "paligemma_3b"])
    aliases: Dict[str, str] = field(default_factory=dict)
    tiny_offline_image_size: int = 32

    def resolve_model_id(self, alias: str) -> str:
        k = str(alias).strip()
        return self.aliases.get(k.lower(), self.aliases.get(k, k))

    def get_model_tag(self, alias: str) -> str:
        return self.resolve_model_id(alias).split("/")[-1].lower().replace("-", "_").replace(".", "_")


@dataclass
class PruningConfig:
    methods: List[str] = field(default_factory=lambda: ["full_token", "random", "fastv", "visionzip", "prumerge"])
    default_method: str = "fastv"
    default_prune_ratio: float = 0.75


@dataclass
class AttackConfig:
    epsilon: float = 16.0 / 255.0
    alpha: float = 2.0 / 255.0
    pgd_steps: int = 10
    seeds: List[int] = field(default_factory=lambda: [42, 100, 2024])


@dataclass
class EvalConfig:
    bootstrap_replicates: int = 10000
    bootstrap_seed: int = 42
    tost_delta_ms: float = 1.0
    tost_alpha: float = 0.05
    latency_warmup: int = 5
    latency_runs: int = 50
    telemetry_schema_version: str = "p8_v1.0"


@dataclass
class ExperimentConfig:
    paths: PathsConfig
    dataset: DatasetConfig
    models: ModelsConfig
    pruning: PruningConfig
    attack: AttackConfig
    evaluation: EvalConfig
    tiny_offline: bool = False
    device: Optional[str] = None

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


def load_config(config_path: Optional[Union[str, Path]] = None, cli_overrides: Optional[Dict[str, Any]] = None) -> ExperimentConfig:
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if config_path is not None:
        with open(Path(config_path).resolve(), "r", encoding="utf-8") as f:
            raw = _deep_merge(raw, yaml.safe_load(f) or {})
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
    pcfg.ensure_dirs()
    d, m, pr, a, e = raw["dataset"], raw["models"], raw["pruning"], raw["attack"], raw["evaluation"]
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
            primary_model=str(m["primary_model"]),
            cross_arch_models=[str(x) for x in m["cross_arch_models"]],
            aliases={str(k): str(v) for k, v in m.get("aliases", {}).items()},
            tiny_offline_image_size=int(m.get("tiny_offline_image_size", 32)),
        ),
        pruning=PruningConfig(
            methods=[str(x) for x in pr["methods"]],
            default_method=str(pr["default_method"]),
            default_prune_ratio=float(pr["default_prune_ratio"]),
        ),
        attack=AttackConfig(
            epsilon=float(a["epsilon"]),
            alpha=float(a["alpha"]),
            pgd_steps=int(a["pgd_steps"]),
            seeds=[int(s) for s in a["seeds"]],
        ),
        evaluation=EvalConfig(
            bootstrap_replicates=int(e["bootstrap_replicates"]),
            bootstrap_seed=int(e["bootstrap_seed"]),
            tost_delta_ms=float(e["tost_delta_ms"]),
            tost_alpha=float(e["tost_alpha"]),
            latency_warmup=int(e["latency_warmup"]),
            latency_runs=int(e["latency_runs"]),
            telemetry_schema_version=str(e["telemetry_schema_version"]),
        ),
        tiny_offline=bool(raw.get("tiny_offline", False)),
        device=raw.get("device"),
    )


def build_common_argparser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--dataset-type", type=str, default=None, choices=["coco", "synthetic"])
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--cohort-size", type=int, default=None)
    p.add_argument("--pgd-steps", type=int, default=None)
    p.add_argument("--tiny-offline", action="store_true")
    p.add_argument("--device", type=str, default=None)
    return p


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    ov: Dict[str, Any] = {}
    if getattr(args, "data_root", None):
        ov.setdefault("paths", {})["data_root"] = args.data_root
    if args.dataset_type:
        ov.setdefault("dataset", {})["dataset_type"] = args.dataset_type
    if args.output_dir:
        ov.setdefault("paths", {})["output_dir"] = args.output_dir
    if args.cohort_size is not None:
        ov.setdefault("dataset", {})["cohort_size"] = int(args.cohort_size)
    if getattr(args, "pgd_steps", None) is not None:
        ov.setdefault("attack", {})["pgd_steps"] = int(args.pgd_steps)
    if args.device:
        ov["device"] = args.device
    if getattr(args, "tiny_offline", False):
        ov["tiny_offline"] = True
        ov.setdefault("evaluation", {})["bootstrap_replicates"] = 200
        ov.setdefault("evaluation", {})["latency_warmup"] = 1
        ov.setdefault("evaluation", {})["latency_runs"] = 4
    return load_config(config_path=args.config, cli_overrides=ov)
