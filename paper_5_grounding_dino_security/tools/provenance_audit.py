# -*- coding: utf-8 -*-
"""Báo cáo tự động không hardcode và kiểm toán toàn vẹn SHA-256 cho Paper 5."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from paper_5_grounding_dino_security.utils.io_helpers import compute_sha256_file, load_json, save_json


def _req(mapping: Dict[str, Any], key: str, ctx: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise KeyError(f"Thiếu khóa bắt buộc '{key}' khi lập báo cáo ({ctx}).")
    return mapping[key]


def generate_experiment_report(summary_dir: Path, report_path: Path) -> Path:
    t1 = load_json(summary_dir / "task1_fabrication_benchmark.json")
    t2 = load_json(summary_dir / "task2_causal_3way_surgery.json")
    t3 = load_json(summary_dir / "task3_prompt_and_budget_sweeps.json")
    t4 = load_json(summary_dir / "task4_cross_architecture_downstream.json")
    t5 = load_json(summary_dir / "task5_defense_evaluation.json")
    t6 = load_json(summary_dir / "task6_latency_profiler.json")

    lines: List[str] = [
        "# Paper 5 Automated Experiment Results Report (Strict Provenance)",
        "",
        f"- Generated UTC: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Schema Version: `{_req(t1, 'schema_version', 't1')}`",
        "",
        "## 1. Open-Vocabulary Fabrication Benchmark (Task 1)",
    ]
    for r in _req(t1, "benchmark_rows", "t1"):
        lines.append(
            f"- `{_req(r, 'regime', 't1')}` | `{_req(r, 'attack', 't1')}`: "
            f"Phantoms = `{float(_req(r, 'phantom_mean', 't1')):.2f} ± {float(_req(r, 'phantom_sd', 't1')):.2f}`, "
            f"ASR@1 = `{float(_req(r, 'asr_1_pct', 't1')):.2f}%`, "
            f"M_T Drift = `{float(_req(r, 'text_contamination_drift', 't1')):.4f}`"
        )

    lines.extend(["", "## 2. 2x2x2 3-Way Causal Surgery (Task 2)"])
    for code, val in _req(t2, "arm_summary", "t2").items():
        lines.append(
            f"- Arm `{code}` ({_req(val, 'description', f't2.{code}')}): "
            f"Phantoms = `{float(_req(val, 'phantom_mean', f't2.{code}')):.2f}`, "
            f"ASR@1 = `{float(_req(val, 'asr_1_pct', f't2.{code}')):.2f}%`"
        )

    lines.extend(["", "## 3. Cross-Objective Inversion & Unseen Prompt Generalization (Task 3)"])
    for r in _req(t3, "cross_objective_inversions", "t3"):
        lines.append(
            f"- eps=`{_req(r, 'eps_255', 't3')}/255`: Inversion=`{float(_req(r, 'inversion_rate_pct', 't3')):.2f}%`, "
            f"Delta R^2_cv=`{float(_req(r, 'delta_r2_cv_linear', 't3')):.4f}`, VIF=`{float(_req(r, 'vif', 't3')):.2f}`"
        )

    lines.extend(["", "## 4. Cross-Architecture & Downstream Cyber-Physical Impact (Task 4)"])
    for r in _req(t4, "cross_arch_rows", "t4"):
        lines.append(
            f"- `{_req(r, 'model_tag', 't4')}` ({_req(r, 'family', 't4')}): "
            f"Phantoms=`{float(_req(r, 'phantom_mean', 't4')):.2f}`, "
            f"False Hazard=`{float(_req(r, 'false_hazard_rate_pct', 't4')):.2f}%`, "
            f"False AEB=`{float(_req(r, 'false_aeb_rate_pct', 't4')):.2f}%`"
        )

    lines.extend(["", "## 5. 9-Defense Suite & Adaptive Limits (Task 5)"])
    for r in _req(t5, "defense_rows", "t5"):
        lines.append(
            f"- `{_req(r, 'defense_name', 't5')}` vs `{_req(r, 'attack_name', 't5')}`: "
            f"Reduction=`{float(_req(r, 'phantom_reduction_pct', 't5')):.2f}%`, "
            f"Post ASR@1=`{float(_req(r, 'post_asr_1_pct', 't5')):.2f}%`"
        )

    lines.extend(["", "## 6. Edge Latency & Paired TOST (Task 6)"])
    for r in _req(t6, "latency_rows", "t6"):
        lines.append(
            f"- `{_req(r, 'model_tag', 't6')}`: Clean=`{float(_req(r, 'clean_mean_ms', 't6')):.3f} ms`, "
            f"Attack=`{float(_req(r, 'adv_mean_ms', 't6')):.3f} ms`, "
            f"TOST p=`{float(_req(r, 'tost_p_value', 't6')):.4f}`, "
            f"RTC-SSQD=`{float(_req(r, 'rtc_ssqd_overhead_ms', 't6')):.4f} ms`"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def build_provenance_manifest(output_root: Path, fig_dir: Path, manifest_path: Path) -> Dict[str, Any]:
    artifacts: List[Dict[str, Any]] = []
    for base in (output_root, fig_dir):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.resolve() != manifest_path.resolve():
                artifacts.append({
                    "path": str(p.resolve()),
                    "size_bytes": p.stat().st_size,
                    "sha256": compute_sha256_file(p),
                })
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    save_json(manifest, manifest_path)
    return manifest


def verify_provenance_manifest(manifest_path: Path) -> Dict[str, Any]:
    manifest = load_json(manifest_path)
    missing, mismatches = [], []
    for item in manifest.get("artifacts", []):
        p = Path(item["path"])
        if not p.exists():
            missing.append(str(p))
        elif compute_sha256_file(p) != item["sha256"]:
            mismatches.append(str(p))
    return {
        "verified": (not missing and not mismatches),
        "checked_count": len(manifest.get("artifacts", [])),
        "missing": missing,
        "mismatches": mismatches,
    }
