# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.tools.provenance_audit
Mục đích: Tạo báo cáo tổng hợp `EXPERIMENT_RESULTS_REPORT.md` không hardcode, lập danh mục
SHA-256 `provenance_manifest.json` cho mọi artifact đầu ra và kiểm toán tính toàn vẹn.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from paper_4_clip_siglip_paradox.utils.io_helpers import compute_sha256_file, load_json, save_json


def _req(mapping: Dict[str, Any], key: str, ctx: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise KeyError(f"Thiếu khóa bắt buộc '{key}' khi lập báo cáo ({ctx}).")
    return mapping[key]


def generate_experiment_report(summary_dir: Path, report_path: Path) -> Path:
    """Sinh báo cáo Markdown kiểm toán toàn bộ số liệu trực tiếp từ JSON Task 1..6."""
    t1 = load_json(summary_dir / "task1_paradox_benchmark.json")
    t2 = load_json(summary_dir / "task2_sweeps_and_inversion.json")
    t3 = load_json(summary_dir / "task3_causal_pooling_surgery.json")
    t4 = load_json(summary_dir / "task4_retrieval_transfer_downstream.json")
    t5 = load_json(summary_dir / "task5_defense_evaluation.json")
    t6 = load_json(summary_dir / "task6_latency_profiler.json")

    lines: List[str] = [
        "# Paper 4 Automated Experiment Results Report (Strict Provenance)",
        "",
        f"- Generated UTC: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Schema Version: `{_req(t1, 'schema_version', 'task1')}`",
        "",
        "## 1. Softmax-Free Paradox Main Benchmark (Task 1)",
    ]
    for r in _req(t1, "main_paradox_rows", "task1"):
        lines.append(
            f"- `{_req(r, 'model_tag', 't1')}` | `{_req(r, 'attack', 't1')}` ({_req(r, 'norm_mode', 't1')}): "
            f"Phantoms = `{float(_req(r, 'phantom_mean', 't1')):.2f} ± {float(_req(r, 'phantom_sd', 't1')):.2f}`, "
            f"ASR@1 = `{float(_req(r, 'asr_1_pct', 't1')):.2f}%`, Top-1 = `{float(_req(r, 'top1_pct', 't1')):.2f}%`"
        )

    lines.extend(["", "## 2. Cross-Objective Inversion & Incremental R^2_cv (Task 2)"])
    for r in _req(t2, "cross_objective_inversions", "task2"):
        lines.append(
            f"- `{_req(r, 'model_tag', 't2')}` (eps={_req(r, 'eps_255', 't2')}/255): "
            f"Inversion = `{float(_req(r, 'inversion_rate_pct', 't2')):.2f}%`, "
            f"Delta R^2_cv = `{float(_req(r, 'delta_r2_cv_linear', 't2')):.4f}`, "
            f"VIF = `{float(_req(r, 'vif', 't2')):.2f}`"
        )

    lines.extend(["", "## 3. 2x2 Causal Pooling Surgery (Task 3)"])
    for m_tag, mv in _req(t3, "models", "task3").items():
        an = _req(mv, "anova_2x2_phantoms", f"t3.{m_tag}")
        lines.append(
            f"- `{m_tag}`: eta_p^2(V_patch) = `{float(_req(an['main_V_patch'], 'partial_eta_sq', 't3')):.3f}`, "
            f"eta_p^2(A_pool) = `{float(_req(an['main_A_pool'], 'partial_eta_sq', 't3')):.3f}`, "
            f"Max Recon Err = `{float(_req(mv, 'max_reconstruction_err', 't3')):.2e}`"
        )

    lines.extend(["", "## 4. Retrieval Hubness, Transfer & Downstream Impact (Task 4)"])
    for r in _req(t4, "downstream_rows", "task4"):
        lines.append(
            f"- `{_req(r, 'model_tag', 't4')}` ({_req(r, 'condition', 't4')}): "
            f"R@1 = `{100.0 * float(_req(r, 'r_at_1', 't4')):.2f}%`, "
            f"Hubness Skew = `{float(_req(r, 'hubness_skewness', 't4')):.3f}`, "
            f"Moderation FAR = `{100.0 * float(_req(r, 'moderation_false_alarm_rate', 't4')):.2f}%`, "
            f"RAG Poison = `{100.0 * float(_req(r, 'rag_poison_hit_rate', 't4')):.2f}%`"
        )

    lines.extend(["", "## 5. 9-Defense Benchmark & Adaptive Limits (Task 5)"])
    for r in _req(t5, "defense_rows", "task5"):
        lines.append(
            f"- `{_req(r, 'defense_name', 't5')}` vs `{_req(r, 'attack_name', 't5')}`: "
            f"Reduction = `{float(_req(r, 'phantom_reduction_pct', 't5')):.2f}%`, "
            f"Post ASR@1 = `{float(_req(r, 'post_asr_1_pct', 't5')):.2f}%`, "
            f"Post ASR@5 = `{float(_req(r, 'post_asr_5_pct', 't5')):.2f}%`"
        )

    lines.extend(["", "## 6. Edge Latency & Paired TOST Equivalence (Task 6)"])
    for r in _req(t6, "latency_rows", "task6"):
        lines.append(
            f"- `{_req(r, 'model_tag', 't6')}`: Clean = `{float(_req(r, 'clean_mean_ms', 't6')):.3f} ms`, "
            f"Attack = `{float(_req(r, 'adv_mean_ms', 't6')):.3f} ms`, "
            f"TOST p = `{float(_req(r, 'tost_p_value', 't6')):.4f}`, "
            f"HHG Overhead = `{float(_req(r, 'hhg_overhead_ms', 't6')):.4f} ms`"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def build_provenance_manifest(output_root: Path, fig_dir: Path, manifest_path: Path) -> Dict[str, Any]:
    """Lập bản kê khai SHA-256 cho toàn bộ JSON, bảng biểu và đồ thị xuất bản."""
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
    """Kiểm toán toàn vẹn SHA-256 trên toàn bộ artifact đã ghi nhận."""
    manifest = load_json(manifest_path)
    mismatches: List[str] = []
    missing: List[str] = []
    for item in manifest.get("artifacts", []):
        p = Path(item["path"])
        if not p.exists():
            missing.append(str(p))
            continue
        actual = compute_sha256_file(p)
        if actual != item["sha256"]:
            mismatches.append(str(p))
    return {
        "verified": (len(missing) == 0 and len(mismatches) == 0),
        "checked_count": len(manifest.get("artifacts", [])),
        "missing": missing,
        "mismatches": mismatches,
    }
