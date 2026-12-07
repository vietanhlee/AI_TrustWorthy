# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.tools.generate_tables
Mục đích: Sinh toàn bộ bảng xuất bản (.tex, .csv, .md) và bộ macro LaTeX (`paper4_metrics.tex`)
theo nguyên tắc Strict Anti-Hardcode:
  - 100% giá trị được trích trực tiếp từ JSON kết quả thực nghiệm qua `_require_key`.
  - Bắt buộc ném `KeyError` ngay lập tức nếu thiếu bất kỳ khóa dữ liệu bắt buộc nào.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from paper_4_clip_siglip_paradox.utils.io_helpers import load_json, save_csv


def _require_key(mapping: Mapping[str, Any], key: str, context: str = "") -> Any:
    """Truy xuất khóa bắt buộc, tuyệt đối không trả giá trị mặc định giấu lỗi."""
    if not isinstance(mapping, Mapping) or key not in mapping:
        raise KeyError(f"Thiếu khóa bắt buộc '{key}' trong dữ liệu thực nghiệm ({context}).")
    val = mapping[key]
    if val is None:
        raise KeyError(f"Khóa bắt buộc '{key}' có giá trị None ({context}).")
    return val


def _fmt_float(val: Any, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}"


def _escape_tex(text: Any) -> str:
    return str(text).replace("_", r"\_").replace("%", r"\%")


def _write_table_bundle(
    rows: Sequence[Dict[str, Any]],
    columns: Sequence[Tuple[str, str]],
    out_dir: Path,
    stem: str,
    caption: str,
    label: str,
) -> Dict[str, str]:
    """Xuất đồng bộ một bảng sang 3 định dạng: .csv, .md và .tex."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_csv(rows, out_dir / f"{stem}.csv")

    # Markdown table
    headers = [title for _, title in columns]
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r.get(k, "")) for k, _ in columns) + " |")
    md_path = out_dir / f"{stem}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX booktabs table
    col_spec = "l" + "c" * (len(columns) - 1)
    tex_lines = [
        r"\begin{table*}[!htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(f"\\textbf{{{_escape_tex(h)}}}" for h in headers) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        tex_lines.append(" & ".join(_escape_tex(r.get(k, "")) for k, _ in columns) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    tex_path = out_dir / f"{stem}.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return {"csv": str(csv_path), "md": str(md_path), "tex": str(tex_path)}


def generate_all_tables(summary_dir: Path, tables_dir: Path, output_root: Path) -> Dict[str, Any]:
    """Đọc toàn bộ JSON từ Task 1..6 và xuất đủ Table 1..8 + paper4_metrics.tex."""
    generated: Dict[str, Any] = {}
    macros: List[str] = ["% Auto-generated Zero-Hardcode LaTeX Macros for Paper 4"]

    # Table 1 & Table 2: Main Paradox & 2x2 Normalization Swap
    t1_data = load_json(summary_dir / "task1_paradox_benchmark.json")
    paradox_rows_raw = _require_key(t1_data, "main_paradox_rows", "task1")
    t1_rows: List[Dict[str, Any]] = []
    for rec in paradox_rows_raw:
        t1_rows.append({
            "model": _require_key(rec, "model_tag", "task1.row"),
            "family": _require_key(rec, "family", "task1.row"),
            "attack": _require_key(rec, "attack", "task1.row"),
            "norm_mode": _require_key(rec, "norm_mode", "task1.row"),
            "phantoms": f"{_fmt_float(_require_key(rec, 'phantom_mean', 'task1.row'))} +- {_fmt_float(_require_key(rec, 'phantom_sd', 'task1.row'))}",
            "asr1": f"{_fmt_float(_require_key(rec, 'asr_1_pct', 'task1.row'))}%",
            "asr5": f"{_fmt_float(_require_key(rec, 'asr_5_pct', 'task1.row'))}%",
            "top1": f"{_fmt_float(_require_key(rec, 'top1_pct', 'task1.row'))}%",
            "ece": _fmt_float(_require_key(rec, "ece", "task1.row"), 4),
        })
    generated["table1_paradox"] = _write_table_bundle(
        t1_rows,
        [
            ("model", "Model"),
            ("family", "Family"),
            ("attack", "Attack"),
            ("norm_mode", "Norm"),
            ("phantoms", "Phantoms"),
            ("asr1", "ASR@1"),
            ("asr5", "ASR@5"),
            ("top1", "Top-1"),
            ("ece", "ECE"),
        ],
        tables_dir,
        "table1_paradox_benchmark",
        "Main Softmax-Free Paradox Multi-Seed Benchmark across Vision-Language Families.",
        "tab:p4_paradox_main",
    )

    # Table 2: 2x2 Training x Inference Normalization ANOVA
    norm_swap = _require_key(t1_data, "norm_swap_2x2", "task1")
    t2_rows = [
        {
            "cell": cell_name,
            "phantom_mean": _fmt_float(_require_key(cell_val, "phantom_mean", f"task1.swap.{cell_name}")),
            "asr1_pct": f"{_fmt_float(_require_key(cell_val, 'asr_1_pct', f'task1.swap.{cell_name}'))}%",
            "f1": _fmt_float(_require_key(cell_val, "f1", f"task1.swap.{cell_name}"), 3),
        }
        for cell_name, cell_val in norm_swap.get("cells", {}).items()
    ]
    if not t2_rows:
        raise KeyError("Thiếu dữ liệu cells trong task1.norm_swap_2x2.")
    generated["table2_norm_swap"] = _write_table_bundle(
        t2_rows,
        [("cell", "Training x Inference"), ("phantom_mean", "Phantoms"), ("asr1_pct", "ASR@1"), ("f1", "F1")],
        tables_dir,
        "table2_normalization_swap_2x2",
        "2x2 Factorial Disentanglement of Training Objective vs. Inference Normalization.",
        "tab:p4_norm_swap",
    )

    # Table 3: Sweeps, Cross-Objective Inversion & Incremental R^2_cv
    t2_data = load_json(summary_dir / "task2_sweeps_and_inversion.json")
    inv_rows_raw = _require_key(t2_data, "cross_objective_inversions", "task2")
    t3_rows = [
        {
            "model": _require_key(r, "model_tag", "task2.inv"),
            "eps_255": _fmt_float(_require_key(r, "eps_255", "task2.inv"), 1),
            "inversion_pct": f"{_fmt_float(_require_key(r, 'inversion_rate_pct', 'task2.inv'))}%",
            "spearman": _fmt_float(_require_key(r, "spearman_rho", "task2.inv"), 3),
            "delta_r2": _fmt_float(_require_key(r, "delta_r2_cv_linear", "task2.inv"), 4),
            "vif": _fmt_float(_require_key(r, "vif", "task2.inv"), 2),
        }
        for r in inv_rows_raw
    ]
    generated["table3_sweeps_inversion"] = _write_table_bundle(
        t3_rows,
        [
            ("model", "Model"),
            ("eps_255", "Eps (/255)"),
            ("inversion_pct", "Inversion Rate"),
            ("spearman", "Spearman rho"),
            ("delta_r2", "Delta R2_cv"),
            ("vif", "VIF"),
        ],
        tables_dir,
        "table3_sweeps_and_inversion",
        "Cross-Objective Telemetry Ranking Inversion and Image-Grouped Incremental R2_cv.",
        "tab:p4_inversion",
    )

    # Table 4: 2x2 Causal Pooling Surgery
    t3_data = load_json(summary_dir / "task3_causal_pooling_surgery.json")
    causal_models = _require_key(t3_data, "models", "task3")
    t4_rows: List[Dict[str, Any]] = []
    for m_tag, m_val in causal_models.items():
        arms = _require_key(m_val, "arm_summary", f"task3.{m_tag}")
        anova = _require_key(m_val, "anova_2x2_phantoms", f"task3.{m_tag}")
        t4_rows.append({
            "model": m_tag,
            "clean": _fmt_float(_require_key(arms["clean"], "phantom_mean", f"task3.{m_tag}.clean")),
            "memory_only": _fmt_float(_require_key(arms["memory_only"], "phantom_mean", f"task3.{m_tag}.mem")),
            "routing_only": _fmt_float(_require_key(arms["routing_only"], "phantom_mean", f"task3.{m_tag}.route")),
            "attack": _fmt_float(_require_key(arms["attack"], "phantom_mean", f"task3.{m_tag}.attack")),
            "eta_v": _fmt_float(_require_key(anova["main_V_patch"], "partial_eta_sq", f"task3.{m_tag}.etaV"), 3),
            "eta_a": _fmt_float(_require_key(anova["main_A_pool"], "partial_eta_sq", f"task3.{m_tag}.etaA"), 3),
            "recon_err": f"{float(_require_key(m_val, 'max_reconstruction_err', f'task3.{m_tag}.recon')):.2e}",
        })
        safe_macro = "".join(ch for ch in m_tag.title() if ch.isalnum())
        macros.append(
            f"\\newcommand{{\\PFCausalMemEta{safe_macro}}}{{{_fmt_float(anova['main_V_patch']['partial_eta_sq'], 3)}}}"
        )
    generated["table4_causal_surgery"] = _write_table_bundle(
        t4_rows,
        [
            ("model", "Model"),
            ("clean", "Clean"),
            ("memory_only", "V_adv only"),
            ("routing_only", "A_adv only"),
            ("attack", "Both (V x A)"),
            ("eta_v", "eta_p^2 (V)"),
            ("eta_a", "eta_p^2 (A)"),
            ("recon_err", "Max Recon Err"),
        ],
        tables_dir,
        "table4_causal_pooling_surgery",
        "2x2 Causal Pooling Surgery (Patch Value Memory V vs. Pooling Attention Routing A).",
        "tab:p4_causal_surgery",
    )

    # Table 5 & 6: Transferability Matrix & Downstream Retrieval/Moderation/RAG
    t4_data = load_json(summary_dir / "task4_retrieval_transfer_downstream.json")
    tr_rows = [
        {
            "source": _require_key(r, "source_model", "task4.transfer"),
            "target": _require_key(r, "target_model", "task4.transfer"),
            "asr1": f"{_fmt_float(_require_key(r, 'asr_1_pct', 'task4.transfer'))}%",
            "phantoms": _fmt_float(_require_key(r, "phantom_mean", "task4.transfer")),
        }
        for r in _require_key(t4_data, "transfer_matrix", "task4")
    ]
    generated["table5_transfer"] = _write_table_bundle(
        tr_rows,
        [("source", "Source"), ("target", "Target"), ("asr1", "Transfer ASR@1"), ("phantoms", "Phantoms")],
        tables_dir,
        "table5_transferability_matrix",
        "Cross-Architecture Black-Box Transferability Matrix across VLM Families.",
        "tab:p4_transfer",
    )

    ds_rows = [
        {
            "model": _require_key(r, "model_tag", "task4.downstream"),
            "condition": _require_key(r, "condition", "task4.downstream"),
            "r1": f"{_fmt_float(100.0 * float(_require_key(r, 'r_at_1', 'task4.downstream')))}%",
            "hubness": _fmt_float(_require_key(r, "hubness_skewness", "task4.downstream"), 3),
            "mod_far": f"{_fmt_float(100.0 * float(_require_key(r, 'moderation_false_alarm_rate', 'task4.downstream')))}%",
            "rag_hit": f"{_fmt_float(100.0 * float(_require_key(r, 'rag_poison_hit_rate', 'task4.downstream')))}%",
        }
        for r in _require_key(t4_data, "downstream_rows", "task4")
    ]
    generated["table6_downstream"] = _write_table_bundle(
        ds_rows,
        [
            ("model", "Model"),
            ("condition", "Condition"),
            ("r1", "I2T R@1"),
            ("hubness", "Hubness Skew"),
            ("mod_far", "Moderation FAR"),
            ("rag_hit", "RAG Poison@K"),
        ],
        tables_dir,
        "table6_retrieval_and_downstream",
        "Cross-Modal Retrieval Hubness and Downstream Content Moderation / RAG Poisoning Impact.",
        "tab:p4_downstream",
    )

    # Table 7: 9-Defense Suite & Adaptive Limits
    t5_data = load_json(summary_dir / "task5_defense_evaluation.json")
    def_rows = [
        {
            "defense": _require_key(r, "defense_name", "task5.def"),
            "attack": _require_key(r, "attack_name", "task5.def"),
            "clean_f1": _fmt_float(_require_key(r, "clean_f1", "task5.def"), 3),
            "phantoms": _fmt_float(_require_key(r, "adv_phantom_mean", "task5.def")),
            "reduction": f"{_fmt_float(_require_key(r, 'phantom_reduction_pct', 'task5.def'))}%",
            "asr1": f"{_fmt_float(_require_key(r, 'post_asr_1_pct', 'task5.def'))}%",
            "asr5": f"{_fmt_float(_require_key(r, 'post_asr_5_pct', 'task5.def'))}%",
        }
        for r in _require_key(t5_data, "defense_rows", "task5")
    ]
    generated["table7_defenses"] = _write_table_bundle(
        def_rows,
        [
            ("defense", "Defense"),
            ("attack", "Attack"),
            ("clean_f1", "Clean F1"),
            ("phantoms", "Post Phantoms"),
            ("reduction", "Reduction"),
            ("asr1", "Post ASR@1"),
            ("asr5", "Post ASR@5"),
        ],
        tables_dir,
        "table7_defense_suite",
        "Comprehensive 9-Defense Benchmark and Adaptive Evasion Mitigation Limits.",
        "tab:p4_defenses",
    )

    # Table 8: Edge Latency & Paired TOST
    t6_data = load_json(summary_dir / "task6_latency_profiler.json")
    lat_rows = [
        {
            "model": _require_key(r, "model_tag", "task6.lat"),
            "clean_ms": _fmt_float(_require_key(r, "clean_mean_ms", "task6.lat"), 3),
            "adv_ms": _fmt_float(_require_key(r, "adv_mean_ms", "task6.lat"), 3),
            "tost_p": f"{float(_require_key(r, 'tost_p_value', 'task6.lat')):.4f}",
            "hhg_ms": _fmt_float(_require_key(r, "hhg_overhead_ms", "task6.lat"), 4),
        }
        for r in _require_key(t6_data, "latency_rows", "task6")
    ]
    generated["table8_latency"] = _write_table_bundle(
        lat_rows,
        [
            ("model", "Model"),
            ("clean_ms", "Clean (ms)"),
            ("adv_ms", "Attack (ms)"),
            ("tost_p", "TOST p"),
            ("hhg_ms", "HHG Overhead (ms)"),
        ],
        tables_dir,
        "table8_edge_latency_tost",
        "Inference Timing Invariance (Paired TOST) and Isolated HHG Guardrail Latency.",
        "tab:p4_latency",
    )

    # Xuất bộ macro LaTeX không hardcode
    if t1_rows:
        macros.append(f"\\newcommand{{\\PFFirstModelPhantoms}}{{{t1_rows[0]['phantoms']}}}")
    if lat_rows:
        macros.append(f"\\newcommand{{\\PFHHGOverheadMs}}{{{lat_rows[0]['hhg_ms']}}}")
    macros_path = output_root / "paper4_metrics.tex"
    macros_path.write_text("\n".join(macros) + "\n", encoding="utf-8")
    generated["latex_macros"] = str(macros_path)
    return generated
