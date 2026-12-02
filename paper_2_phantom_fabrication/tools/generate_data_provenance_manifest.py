# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.tools.generate_data_provenance_manifest
Mục đích: Sinh file `outputs/data_provenance_manifest.json` chuẩn Paper 1 chứa ánh xạ đầy đủ
giữa mọi Bảng/Biểu đồ của Paper 2 với file JSON/CSV/LaTeX nguồn gốc kèm chữ ký SHA256.
"""

import argparse
import datetime
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import (
    OUTPUTS_DIR,
    PAPER2_DIR,
    TELEMETRY_SCHEMA_VERSION,
)
from paper_2_phantom_fabrication.utils.io_helpers import compute_sha256_file, save_json


def _artifact_entry(path: Path, base_dir: Path) -> Dict[str, Any]:
    exists = path.exists()
    rel = str(path.relative_to(base_dir)) if exists and base_dir in path.parents else str(path)
    return {
        "path": str(path),
        "relative_path": rel,
        "exists": exists,
        "size_bytes": path.stat().st_size if exists else 0,
        "sha256": compute_sha256_file(path) if exists else None,
    }


def generate_provenance_manifest(outputs_dir: Path, paper2_dir: Path = PAPER2_DIR) -> Dict[str, Any]:
    """Tạo và lưu `outputs/data_provenance_manifest.json` với SHA256 của toàn bộ artifact."""
    out_dir = Path(outputs_dir).resolve()
    p2_dir = Path(paper2_dir).resolve()
    summary_dir = out_dir / "summary_json"
    raw_dir = out_dir / "raw_csv"
    tables_dir = out_dir / "tables"
    fig_dir = p2_dir / "fig"

    core_telemetry_files = [
        out_dir / "paper2_complete_telemetry.json",
        out_dir / "stage1_benchmark_telemetry.json",
        out_dir / "stage2_sensitivity_telemetry.json",
        out_dir / "stage2_downstream_telemetry.json",
        out_dir / "stage1_defense_telemetry.json",
        out_dir / "causal_mechanism_telemetry.json",
        out_dir / "stage6_latency_telemetry.json",
        out_dir / "cohort_image_ids.json",
    ]

    summary_jsons = sorted(summary_dir.glob("*.json")) if summary_dir.exists() else []
    raw_csvs = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    table_files = sorted(tables_dir.glob("*")) if tables_dir.exists() else []
    figure_files = sorted(fig_dir.glob("fig*.pdf")) if fig_dir.exists() else []

    table_lineage = {
        "Table_1_MultiSeed_Benchmark": {
            "summary_json": _artifact_entry(summary_dir / "table1_multiseed_benchmark.json", out_dir),
            "fallback_telemetry": _artifact_entry(out_dir / "paper2_complete_telemetry.json", out_dir),
            "raw_csv": _artifact_entry(raw_dir / "stage1_multiseed_per_image.csv", out_dir),
            "table_tex": _artifact_entry(tables_dir / "table1_multiseed_benchmark.tex", out_dir),
            "table_csv": _artifact_entry(tables_dir / "table1_multiseed_benchmark.csv", out_dir),
        },
        "Table_2_Sensitivity_Sweeps": {
            "summary_json": _artifact_entry(summary_dir / "table2_sensitivity_sweeps.json", out_dir),
            "fallback_telemetry": _artifact_entry(out_dir / "paper2_complete_telemetry.json", out_dir),
            "raw_csv": _artifact_entry(raw_dir / "stage2_sensitivity_per_image.csv", out_dir),
            "table_tex": _artifact_entry(tables_dir / "table2_sensitivity_sweeps.tex", out_dir),
            "table_csv": _artifact_entry(tables_dir / "table2_sensitivity_sweeps.csv", out_dir),
        },
        "Table_3_Downstream_CrossClass": {
            "summary_json": _artifact_entry(summary_dir / "table3_downstream_impact.json", out_dir),
            "fallback_telemetry": _artifact_entry(out_dir / "paper2_complete_telemetry.json", out_dir),
            "raw_csv": _artifact_entry(raw_dir / "stage3_downstream_per_image.csv", out_dir),
            "table_tex": _artifact_entry(tables_dir / "table3_downstream_crossclass.tex", out_dir),
            "table_csv": _artifact_entry(tables_dir / "table3_downstream_crossclass.csv", out_dir),
        },
        "Table_4_Defense_Mitigation": {
            "summary_json": _artifact_entry(summary_dir / "table4_defense_evaluation.json", out_dir),
            "fallback_telemetry": _artifact_entry(out_dir / "paper2_complete_telemetry.json", out_dir),
            "raw_csv": _artifact_entry(raw_dir / "stage4_defense_evaluation.csv", out_dir),
            "table_tex": _artifact_entry(tables_dir / "table4_defense_mitigation.tex", out_dir),
            "table_csv": _artifact_entry(tables_dir / "table4_defense_mitigation.csv", out_dir),
        },
        "Table_5_Causal_Surgery": {
            "summary_json": _artifact_entry(summary_dir / "table5_causal_surgery.json", out_dir),
            "raw_csv": _artifact_entry(raw_dir / "causal_surgery_per_image.csv", out_dir),
            "table_tex": _artifact_entry(tables_dir / "table5_causal_surgery.tex", out_dir),
            "table_csv": _artifact_entry(tables_dir / "table5_causal_surgery.csv", out_dir),
        },
        "Table_6_Latency_Profile": {
            "summary_json": _artifact_entry(summary_dir / "table6_latency_profile.json", out_dir),
            "raw_csv": _artifact_entry(raw_dir / "latency_profiler_raw.csv", out_dir),
            "table_tex": _artifact_entry(tables_dir / "table6_latency_profile.tex", out_dir),
            "table_csv": _artifact_entry(tables_dir / "table6_latency_profile.csv", out_dir),
        },
    }

    manifest = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "paper": "paper_2_phantom_fabrication",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "outputs_dir": str(out_dir),
        "core_telemetry": {
            p.name: _artifact_entry(p, out_dir) for p in core_telemetry_files if p.exists()
        },
        "summary_json_artifacts": {
            p.name: _artifact_entry(p, out_dir) for p in summary_jsons
        },
        "raw_csv_artifacts": {
            p.name: _artifact_entry(p, out_dir) for p in raw_csvs
        },
        "publication_tables": {
            p.name: _artifact_entry(p, out_dir) for p in table_files if p.is_file()
        },
        "figures_pdf": {
            p.name: _artifact_entry(p, p2_dir) for p in figure_files
        },
        "table_lineage": table_lineage,
    }

    manifest_path = out_dir / "data_provenance_manifest.json"
    save_json(manifest, manifest_path)
    print(f"[PROVENANCE] Đã tạo data_provenance_manifest.json tại: {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Paper 2 Data Provenance Manifest (SHA256)")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR), help="Thư mục outputs")
    args = parser.parse_args()
    generate_provenance_manifest(Path(args.output_dir))


if __name__ == "__main__":
    main()
