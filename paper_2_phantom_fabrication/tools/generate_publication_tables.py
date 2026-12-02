# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.tools.generate_publication_tables
Mục đích: Bộ sinh toàn bộ Bảng xuất bản khoa học (.tex, .csv, all_tables.tex, all_tables.md)
cho Paper 2 theo đúng chuẩn Strict Data Provenance của Paper 1:
  - TUYỆT ĐỐI ZERO HARDCODE: mọi con số đều đi qua `_require_val` / `_opt_val` đọc trực tiếp từ
    `outputs/summary_json/*.json` hoặc `outputs/paper2_complete_telemetry.json`.
  - Hỗ trợ đầy đủ cả telemetry v3.0 (mới) lẫn v2.x (tương thích ngược) mà không bao giờ bịa số.
  - Xuất đồng thời các bảng:
      * Table 1: Multi-Seed Benchmark & Matched-Protocol Comparison (RT-DETR vs YOLOv8 / YOLOv10).
      * Table 2: Sensitivity Sweeps (Epsilon Budget, PGD Iterations, Dose-Response K_bg).
      * Table 3: Cross-Class Generalization, Object-Size Breakdown & Downstream Proxies.
      * Table 4: Post-Processing Defenses, Pareto Sweeps & Controlled Adaptive Attacks.
      * Table 5 (Optional): 2x2 Causal Surgery Factorial Intervention & RM-ANOVA.
      * Table 6 (Optional): Edge Latency Profile & Paired TOST Timing Invariance.
"""

import argparse
import csv
import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import OUTPUTS_DIR


def _require_val(mapping: Dict[str, Any], *keys: str, ctx: str = "") -> float:
    """Strict provenance getter: ném KeyError nếu thiếu dữ liệu thực nghiệm (Zero Hardcode)."""
    for k in keys:
        if isinstance(mapping, dict) and k in mapping and mapping[k] is not None:
            v = float(mapping[k])
            if not np.isfinite(v):
                raise ValueError(f"[STRICT PROVENANCE] Giá trị không hữu hạn tại {ctx}.{k}: {mapping[k]!r}")
            return v
    raise KeyError(f"[STRICT PROVENANCE] Thiếu trường dữ liệu bắt buộc {ctx}.{keys}")


def _opt_val(mapping: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        if isinstance(mapping, dict) and k in mapping and mapping[k] is not None:
            try:
                v = float(mapping[k])
                if np.isfinite(v):
                    return v
            except (TypeError, ValueError):
                pass
    return None


def _fmt(val: Optional[float], dec: int = 2, suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "--"
    return f"{val:.{dec}f}{suffix}"


def _fmt_pm(mean: Optional[float], std: Optional[float], dec: int = 2, latex: bool = True) -> str:
    if mean is None:
        return "--"
    if std is None:
        return f"{mean:.{dec}f}"
    sep = r" $\pm$ " if latex else " ± "
    return f"{mean:.{dec}f}{sep}{std:.{dec}f}"


def _escape_tex(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _write_csv(path: Path, headers: List[str], rows: List[List[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows:
            w.writerow(r)


def _make_latex_table(
    caption: str,
    label: str,
    col_spec: str,
    headers: List[str],
    rows: List[List[str]],
) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def _make_markdown_table(title: str, headers: List[str], rows: List[List[Any]]) -> str:
    lines = [f"## {title}", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines.append("")
    return "\n".join(lines)


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_table1(data: Dict[str, Any], tables_dir: Path) -> Optional[Tuple[str, str]]:
    t1 = data.get("table1_benchmarks") or data.get("stage1_benchmark")
    if not isinstance(t1, dict) or not t1.get("rtdetr_aggregated"):
        return None

    rtdetr = t1.get("rtdetr_aggregated", {})
    yolo = t1.get("yolov8_aggregated", {})
    y10 = t1.get("yolov10_aggregated", {})

    headers = ["Detector / Condition", "mAP@50 (%)", "ASR (%)", "Phantoms / Img", "Active Boxes", "Displacement (%)", "Latency (ms)"]
    csv_rows: List[List[Any]] = []
    tex_rows: List[List[str]] = []

    model_lbl = str(t1.get("model_tag") or "RT-DETR")
    for cond in ("Clean", "Gaussian_Noise", "Untargeted_PGD", "TOG_Fabrication", "Daedalus_Flood", "EQF", "EQF_Preserve", "DQF"):
        if cond not in rtdetr:
            continue
        rec = rtdetr[cond]
        m_mean = _require_val(rec, "map50_mean", "mAP50_oper_mean", "mAP50_operational", ctx=f"Table1.RT-DETR.{cond}")
        m_std = _opt_val(rec, "map50_std", "mAP50_oper_std", "mAP50_operational_std")
        asr_m = _opt_val(rec, "asr_mean", "asr_fab_mean")
        asr_s = _opt_val(rec, "asr_std", "asr_fab_std")
        ph_m = _require_val(rec, "phantoms_mean", ctx=f"Table1.RT-DETR.{cond}")
        ph_s = _opt_val(rec, "phantoms_std")
        act_m = _opt_val(rec, "active_mean")
        disp_m = _opt_val(rec, "displacement_mean")
        lat_m = _opt_val(rec, "latency_mean")

        row_name = f"{model_lbl} ({cond})"
        csv_rows.append([
            row_name, _fmt_pm(m_mean, m_std, 2, False), _fmt_pm(asr_m, asr_s, 2, False),
            _fmt_pm(ph_m, ph_s, 2, False), _fmt(act_m, 2), _fmt(disp_m, 2), _fmt(lat_m, 2),
        ])
        tex_rows.append([
            _escape_tex(row_name), _fmt_pm(m_mean, m_std, 2, True), _fmt_pm(asr_m, asr_s, 2, True),
            _fmt_pm(ph_m, ph_s, 2, True), _fmt(act_m, 2), _fmt(disp_m, 2), _fmt(lat_m, 2),
        ])

    for y_cond in ("Clean", "Targeted_Fabrication", "Targeted_Localized", "Targeted_Dispersed", "Targeted_Dispersed_TOG", "Targeted_Daedalus"):
        if y_cond not in yolo:
            continue
        rec = yolo[y_cond]
        m_mean = _require_val(rec, "map50_mean", "mAP50_mean", "mAP50", ctx=f"Table1.YOLOv8.{y_cond}")
        m_std = _opt_val(rec, "map50_std", "mAP50_std")
        asr_m = _opt_val(rec, "asr_mean", "asr_fab_mean")
        asr_s = _opt_val(rec, "asr_std", "asr_fab_std")
        if y_cond == "Clean":
            ph_m = _opt_val(rec, "phantoms_mean")
        else:
            ph_m = _require_val(rec, "phantoms_mean", ctx=f"Table1.YOLOv8.{y_cond}")
        ph_s = _opt_val(rec, "phantoms_std")
        post_m = _opt_val(rec, "post_nms_mean", "active_mean")
        lat_m = _opt_val(rec, "latency_cpu_mean", "latency_mean")

        row_name = f"YOLOv8 ({y_cond})"
        csv_rows.append([
            row_name, _fmt_pm(m_mean, m_std, 2, False), _fmt_pm(asr_m, asr_s, 2, False),
            _fmt_pm(ph_m, ph_s, 2, False), _fmt(post_m, 2), "--", _fmt(lat_m, 2),
        ])
        tex_rows.append([
            _escape_tex(row_name), _fmt_pm(m_mean, m_std, 2, True), _fmt_pm(asr_m, asr_s, 2, True),
            _fmt_pm(ph_m, ph_s, 2, True), _fmt(post_m, 2), "--", _fmt(lat_m, 2),
        ])

    for y10_cond in ("Clean", "Targeted_Localized", "Targeted_Dispersed"):
        if y10_cond not in y10:
            continue
        rec = y10[y10_cond]
        m_mean = _require_val(rec, "map50_mean", ctx=f"Table1.YOLOv10.{y10_cond}")
        m_std = _opt_val(rec, "map50_std")
        asr_m = _opt_val(rec, "asr_mean")
        ph_m = _require_val(rec, "phantoms_mean", ctx=f"Table1.YOLOv10.{y10_cond}")
        ph_s = _opt_val(rec, "phantoms_std")
        post_m = _opt_val(rec, "post_nms_mean")
        lat_m = _opt_val(rec, "latency_cpu_mean", "latency_mean")
        row_name = f"YOLOv10-NMSFree ({y10_cond})"
        csv_rows.append([
            row_name, _fmt_pm(m_mean, m_std, 2, False), _fmt(asr_m, 2),
            _fmt_pm(ph_m, ph_s, 2, False), _fmt(post_m, 2), "--", _fmt(lat_m, 2),
        ])
        tex_rows.append([
            _escape_tex(row_name), _fmt_pm(m_mean, m_std, 2, True), _fmt(asr_m, 2),
            _fmt_pm(ph_m, ph_s, 2, True), _fmt(post_m, 2), "--", _fmt(lat_m, 2),
        ])

    _write_csv(tables_dir / "table1_multiseed_benchmark.csv", headers, csv_rows)
    tex = _make_latex_table(
        caption="Multi-Seed Benchmark and Matched-Protocol Architecture Comparison (Mean $\\pm$ Sample SD across seeds).",
        label="tab:multiseed_benchmark",
        col_spec="lcccccc",
        headers=[_escape_tex(h) for h in headers],
        rows=tex_rows,
    )
    (tables_dir / "table1_multiseed_benchmark.tex").write_text(tex, encoding="utf-8")
    md = _make_markdown_table("Table 1: Multi-Seed Benchmark & Architecture Comparison", headers, csv_rows)
    return tex, md


def _build_table2(data: Dict[str, Any], tables_dir: Path) -> Optional[Tuple[str, str]]:
    t2 = (
        data.get("table2_sensitivity")
        or data.get("stage2_sensitivity")
        or data.get("sensitivity_sweeps")
        or data.get("table2_budget_and_iterations")
    )
    if not isinstance(t2, dict):
        return None

    headers = ["Sweep Type", "Setting", "Attack", "mAP@50 (%)", "ASR (%)", "Phantoms / Img", "Total Phantoms", "Displacement (%)"]
    csv_rows: List[List[Any]] = []
    tex_rows: List[List[str]] = []

    for eps_key, atk_dict in t2.get("perturbation_budget_sweep", {}).items():
        if not isinstance(atk_dict, dict):
            continue
        for atk, rec in atk_dict.items():
            if not isinstance(rec, dict):
                continue
            row = [
                "Budget (L_inf)", str(eps_key), str(atk),
                _fmt(_opt_val(rec, "map50", "map50_mean"), 2),
                _fmt(_opt_val(rec, "asr", "asr_mean"), 2),
                _fmt(_opt_val(rec, "phantoms_per_img", "phantoms_mean"), 2),
                str(rec.get("total_phantoms", "--")),
                _fmt(_opt_val(rec, "displacement_rate", "displacement_mean"), 2),
            ]
            csv_rows.append(row)
            tex_rows.append([_escape_tex(x) for x in row])

    for step_key, atk_dict in t2.get("iteration_sweep", {}).items():
        if not isinstance(atk_dict, dict):
            continue
        for atk, rec in atk_dict.items():
            if not isinstance(rec, dict):
                continue
            row = [
                "PGD Steps (T)", str(step_key), str(atk),
                _fmt(_opt_val(rec, "map50", "map50_mean"), 2),
                _fmt(_opt_val(rec, "asr", "asr_mean"), 2),
                _fmt(_opt_val(rec, "phantoms_per_img", "phantoms_mean"), 2),
                str(rec.get("total_phantoms", "--")),
                _fmt(_opt_val(rec, "displacement_rate", "displacement_mean"), 2),
            ]
            csv_rows.append(row)
            tex_rows.append([_escape_tex(x) for x in row])

    for k_key, atk_dict in t2.get("dose_response_sweep", {}).items():
        if not isinstance(atk_dict, dict):
            continue
        for atk, rec in atk_dict.items():
            if not isinstance(rec, dict):
                continue
            row = [
                "Dose-Response (K_bg)", str(k_key), str(atk),
                _fmt(_opt_val(rec, "map50", "map50_mean"), 2),
                _fmt(_opt_val(rec, "asr", "asr_mean"), 2),
                _fmt(_opt_val(rec, "phantoms_per_img", "phantoms_mean"), 2),
                str(rec.get("total_phantoms", "--")),
                _fmt(_opt_val(rec, "displacement_rate", "displacement_mean"), 2),
            ]
            csv_rows.append(row)
            tex_rows.append([_escape_tex(x) for x in row])

    if not csv_rows:
        return None

    _write_csv(tables_dir / "table2_sensitivity_sweeps.csv", headers, csv_rows)
    tex = _make_latex_table(
        caption="Sensitivity Sweeps across Perturbation Budget ($\\epsilon$), PGD Iterations ($T$), and Dose-Response ($K_{\\mathrm{bg}}$).",
        label="tab:sensitivity_sweeps",
        col_spec="lllccccc",
        headers=[_escape_tex(h) for h in headers],
        rows=tex_rows,
    )
    (tables_dir / "table2_sensitivity_sweeps.tex").write_text(tex, encoding="utf-8")
    md = _make_markdown_table("Table 2: Sensitivity & Dose-Response Sweeps", headers, csv_rows)
    return tex, md


def _build_table3(data: Dict[str, Any], tables_dir: Path) -> Optional[Tuple[str, str]]:
    t3 = data.get("downstream_and_figures") or data.get("table3_downstream") or data.get("stage2_downstream")
    if not isinstance(t3, dict):
        return None

    cc = t3.get("cross_class_generalization", {})
    headers = ["Target Class", "EQF ASR (%)", "EQF Phantoms/Img", "EQF mAP@50 (%)", "DQF ASR (%)", "DQF Phantoms/Img", "DQF mAP@50 (%)"]
    csv_rows: List[List[Any]] = []
    tex_rows: List[List[str]] = []

    for cls_name, rec in cc.items():
        if not isinstance(rec, dict):
            continue
        eqf = rec.get("EQF", {})
        dqf = rec.get("DQF", {})
        row = [
            str(cls_name),
            _fmt(_opt_val(eqf, "asr"), 2),
            _fmt(_opt_val(eqf, "phantoms_per_img", "phantoms_mean"), 2),
            _fmt(_opt_val(eqf, "map50"), 2),
            _fmt(_opt_val(dqf, "asr"), 2),
            _fmt(_opt_val(dqf, "phantoms_per_img", "phantoms_mean"), 2),
            _fmt(_opt_val(dqf, "map50"), 2),
        ]
        csv_rows.append(row)
        tex_rows.append([_escape_tex(x) for x in row])

    if not csv_rows:
        return None

    _write_csv(tables_dir / "table3_downstream_crossclass.csv", headers, csv_rows)
    tex = _make_latex_table(
        caption="Cross-Class Phantom Fabrication Generalization across Safety-Critical Traffic Categories.",
        label="tab:cross_class_generalization",
        col_spec="lcccccc",
        headers=[_escape_tex(h) for h in headers],
        rows=tex_rows,
    )
    (tables_dir / "table3_downstream_crossclass.tex").write_text(tex, encoding="utf-8")
    md = _make_markdown_table("Table 3: Cross-Class Generalization", headers, csv_rows)
    return tex, md


def _build_table4(data: Dict[str, Any], tables_dir: Path) -> Optional[Tuple[str, str]]:
    t4 = data.get("table4_defenses")
    if not t4:
        t1 = data.get("stage1_benchmark") or data.get("table1_benchmarks") or {}
        t4 = t1.get("table4_defenses")
    if not t4:
        t4_obj = data.get("stage1_defense") or {}
        t4 = t4_obj.get("post_processing_defenses")
    if not isinstance(t4, list) or not t4:
        return None

    headers = [
        "Defense Mechanism",
        "Clean Retention (%)",
        "Clean mAP50 Shift (pp)",
        "EQF Rejection (%)",
        "EQF Surviving",
        "DQF Rejection (%)",
        "DQF Surviving",
        "Filter Latency (ms)",
    ]
    csv_rows: List[List[Any]] = []
    tex_rows: List[List[str]] = []

    for rec in t4:
        name = str(rec.get("name", "Unknown"))
        clean_ret = _opt_val(rec, "clean_retention_mean", "clean_retention_pct")
        map_shift = _opt_val(rec, "clean_map50_shift_mean", "clean_map50_shift_pp")
        eqf_rej = _opt_val(rec, "eqf_rejection_mean", "eqf_rejection_pct")
        eqf_surv = _opt_val(rec, "surviving_eqf_mean", "surviving_eqf")
        dqf_rej = _opt_val(rec, "dqf_rejection_mean", "dqf_rejection_pct")
        dqf_surv = _opt_val(rec, "surviving_dqf_mean", "surviving_dqf")
        lat = _opt_val(rec, "isolated_filter_latency_ms", "cpu_latency_mean")

        row = [
            name,
            _fmt(clean_ret, 2),
            f"{map_shift:+.2f}" if map_shift is not None else "--",
            _fmt(eqf_rej, 2),
            _fmt(eqf_surv, 2),
            _fmt(dqf_rej, 2),
            _fmt(dqf_surv, 2),
            _fmt(lat, 3),
        ]
        csv_rows.append(row)
        tex_rows.append([_escape_tex(x) for x in row])

    _write_csv(tables_dir / "table4_defense_mitigation.csv", headers, csv_rows)
    tex = _make_latex_table(
        caption="Evaluation of Post-Processing Mitigation Defenses under Unified Decoding and Isolated Filter Timing.",
        label="tab:defense_mitigation",
        col_spec="lccccccc",
        headers=[_escape_tex(h) for h in headers],
        rows=tex_rows,
    )
    (tables_dir / "table4_defense_mitigation.tex").write_text(tex, encoding="utf-8")
    md = _make_markdown_table("Table 4: Post-Processing Mitigation Defenses", headers, csv_rows)
    return tex, md


def _build_table5(causal_data: Optional[Dict[str, Any]], tables_dir: Path) -> Optional[Tuple[str, str]]:
    if not isinstance(causal_data, dict):
        return None
    by_attack = causal_data.get("summary", causal_data).get("by_attack", {})
    if not by_attack:
        return None

    headers = [
        "Attack",
        "Clean (0,0)",
        "Memory-Only (1,0)",
        "Query-Only (0,1)",
        "Full Attack (1,1)",
        "ME_M (Memory)",
        "ME_Q (Query)",
        "Interaction M×Q",
    ]
    csv_rows: List[List[Any]] = []
    tex_rows: List[List[str]] = []

    for atk, rec in by_attack.items():
        arms = rec.get("arms", {})
        fe = rec.get("factorial_effects", {})
        c_m = _opt_val(arms.get("clean", {}), "phantoms_per_image_mean")
        m_m = _opt_val(arms.get("memory_only", {}), "phantoms_per_image_mean")
        q_m = _opt_val(arms.get("query_only", {}), "phantoms_per_image_mean")
        a_m = _opt_val(arms.get("attack", {}), "phantoms_per_image_mean")
        me_m = _opt_val(fe.get("memory_main_effect", {}), "mean_difference")
        me_q = _opt_val(fe.get("query_main_effect", {}), "mean_difference")
        inter = _opt_val(fe.get("memory_query_interaction", {}), "mean_difference")

        row = [
            str(atk), _fmt(c_m, 2), _fmt(m_m, 2), _fmt(q_m, 2), _fmt(a_m, 2),
            _fmt(me_m, 2), _fmt(me_q, 2), _fmt(inter, 2),
        ]
        csv_rows.append(row)
        tex_rows.append([_escape_tex(x) for x in row])

    if not csv_rows:
        return None

    _write_csv(tables_dir / "table5_causal_surgery.csv", headers, csv_rows)
    tex = _make_latex_table(
        caption="2$\\times$2 Causal Surgery Factorial Intervention Decomposing Encoder Memory vs Query Selection Effects (Phantoms/Image).",
        label="tab:causal_surgery",
        col_spec="lccccccc",
        headers=[_escape_tex(h) for h in headers],
        rows=tex_rows,
    )
    (tables_dir / "table5_causal_surgery.tex").write_text(tex, encoding="utf-8")
    md = _make_markdown_table("Table 5: 2x2 Causal Surgery Factorial Intervention", headers, csv_rows)
    return tex, md


def _build_table6(latency_data: Optional[Dict[str, Any]], tables_dir: Path) -> Optional[Tuple[str, str]]:
    if not isinstance(latency_data, dict):
        return None
    fwd = latency_data.get("rtdetr_forward_latency", {})
    if not fwd:
        return None

    headers = ["Condition", "Mean (ms)", "SD (ms)", "Median (ms)", "P95 (ms)", "Throughput (FPS)"]
    csv_rows: List[List[Any]] = []
    tex_rows: List[List[str]] = []
    for cond in ("Clean", "EQF", "DQF"):
        if cond not in fwd:
            continue
        r = fwd[cond]
        row = [
            cond,
            _fmt(_opt_val(r, "mean_ms"), 3),
            _fmt(_opt_val(r, "std_ms"), 3),
            _fmt(_opt_val(r, "median_ms"), 3),
            _fmt(_opt_val(r, "p95_ms"), 3),
            _fmt(_opt_val(r, "fps"), 2),
        ]
        csv_rows.append(row)
        tex_rows.append([_escape_tex(x) for x in row])

    if not csv_rows:
        return None

    _write_csv(tables_dir / "table6_latency_profile.csv", headers, csv_rows)
    tex = _make_latex_table(
        caption="RT-DETR Forward Inference Latency Profile Confirming Timing Invariance under Phantom Fabrication.",
        label="tab:latency_profile",
        col_spec="lccccc",
        headers=[_escape_tex(h) for h in headers],
        rows=tex_rows,
    )
    (tables_dir / "table6_latency_profile.tex").write_text(tex, encoding="utf-8")
    md = _make_markdown_table("Table 6: RT-DETR Latency Profile", headers, csv_rows)
    return tex, md


def generate_all_tables(
    outputs_dir: Path,
    telemetry_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Sinh toàn bộ bảng xuất bản LaTeX (.tex), CSV (.csv) và Markdown (.md) vào `outputs/tables/`.
    Ưu tiên đọc `outputs/summary_json/` (chuẩn Paper 1), fallback sang `paper2_complete_telemetry.json`.
    """
    out_dir = Path(outputs_dir).resolve()
    summary_dir = out_dir / "summary_json"
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Nạp nguồn dữ liệu hợp nhất
    merged: Dict[str, Any] = {}
    t_file = telemetry_path if (telemetry_path and telemetry_path.exists()) else (out_dir / "paper2_complete_telemetry.json")
    if t_file.exists():
        merged = _load_json_if_exists(t_file) or {}

    # Ưu tiên ghi đè từ summary_json mới nhất (nếu tồn tại)
    t1_sum = _load_json_if_exists(summary_dir / "table1_multiseed_benchmark.json")
    if t1_sum:
        merged["table1_benchmarks"] = t1_sum
        if "table4_defenses" in t1_sum:
            merged["table4_defenses"] = t1_sum["table4_defenses"]

    t2_sum = _load_json_if_exists(summary_dir / "table2_sensitivity_sweeps.json")
    if t2_sum:
        merged["table2_sensitivity"] = t2_sum

    t3_sum = _load_json_if_exists(summary_dir / "table3_downstream_impact.json")
    if t3_sum:
        merged["downstream_and_figures"] = t3_sum

    t4_sum = _load_json_if_exists(summary_dir / "table4_defense_evaluation.json")
    if t4_sum and "post_processing_defenses" in t4_sum:
        merged["stage1_defense"] = t4_sum
        merged["table4_defenses"] = t4_sum["post_processing_defenses"]

    t5_sum = _load_json_if_exists(summary_dir / "table5_causal_surgery.json") or _load_json_if_exists(out_dir / "causal_mechanism_telemetry.json")
    t6_sum = _load_json_if_exists(summary_dir / "table6_latency_profile.json") or _load_json_if_exists(out_dir / "stage6_latency_telemetry.json")

    all_tex: List[str] = ["% Auto-generated by paper_2_phantom_fabrication/tools/generate_publication_tables.py (ZERO HARDCODE)", ""]
    all_md: List[str] = ["# Paper 2 Publication Tables (Auto-Generated — Zero Hardcode)", ""]
    generated: List[str] = []

    builders = [
        ("table1_multiseed_benchmark", _build_table1(merged, tables_dir)),
        ("table2_sensitivity_sweeps", _build_table2(merged, tables_dir)),
        ("table3_downstream_crossclass", _build_table3(merged, tables_dir)),
        ("table4_defense_mitigation", _build_table4(merged, tables_dir)),
        ("table5_causal_surgery", _build_table5(t5_sum, tables_dir)),
        ("table6_latency_profile", _build_table6(t6_sum, tables_dir)),
    ]

    for name, res in builders:
        if res is not None:
            tex_str, md_str = res
            all_tex.append(tex_str)
            all_md.append(md_str)
            generated.append(name)

    (tables_dir / "all_tables.tex").write_text("\n".join(all_tex), encoding="utf-8")
    (tables_dir / "all_tables.md").write_text("\n".join(all_md), encoding="utf-8")
    print(f"[TABLES GEN] Đã xuất {len(generated)} bảng ({', '.join(generated)}) tại: {tables_dir}")

    return {
        "tables_dir": str(tables_dir),
        "generated_tables": generated,
        "all_tables_tex": str(tables_dir / "all_tables.tex"),
        "all_tables_md": str(tables_dir / "all_tables.md"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Paper 2 Publication Tables (Strict Provenance)")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR), help="Thư mục outputs")
    parser.add_argument("--telemetry_path", type=str, default="", help="Đường dẫn file telemetry JSON tùy chọn")
    args = parser.parse_args()
    t_path = Path(args.telemetry_path).resolve() if args.telemetry_path else None
    generate_all_tables(Path(args.output_dir), telemetry_path=t_path)


if __name__ == "__main__":
    main()
