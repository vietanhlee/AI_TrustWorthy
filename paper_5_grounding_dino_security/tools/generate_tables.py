# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.tools.generate_tables
Mục đích: Xuất tự động Table 1..7 (.tex, .csv, .md) và `paper5_metrics.tex` macros theo chuẩn
Strict Anti-Hardcode (ném KeyError ngay khi thiếu khóa dữ liệu bắt buộc).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from paper_5_grounding_dino_security.utils.io_helpers import load_json, save_csv


def _require_key(mapping: Mapping[str, Any], key: str, context: str = "") -> Any:
    if not isinstance(mapping, Mapping) or key not in mapping or mapping[key] is None:
        raise KeyError(f"Thiếu khóa bắt buộc '{key}' trong dữ liệu thực nghiệm ({context}).")
    return mapping[key]


def _fmt(v: Any, digits: int = 2) -> str:
    return f"{float(v):.{digits}f}"


def _esc(s: Any) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%")


def _write_bundle(
    rows: Sequence[Dict[str, Any]],
    cols: Sequence[Tuple[str, str]],
    out_dir: Path,
    stem: str,
    caption: str,
    label: str,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = save_csv(rows, out_dir / f"{stem}.csv")
    headers = [t for _, t in cols]
    md = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        md.append("| " + " | ".join(str(r.get(k, "")) for k, _ in cols) + " |")
    md_p = out_dir / f"{stem}.md"
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")

    spec = "l" + "c" * (len(cols) - 1)
    tex = [
        r"\begin{table*}[!htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{spec}}}",
        r"\toprule",
        " & ".join(f"\\textbf{{{_esc(h)}}}" for h in headers) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        tex.append(" & ".join(_esc(r.get(k, "")) for k, _ in cols) + r" \\")
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    tex_p = out_dir / f"{stem}.tex"
    tex_p.write_text("\n".join(tex) + "\n", encoding="utf-8")
    return {"csv": str(csv_p), "md": str(md_p), "tex": str(tex_p)}


def generate_all_tables(summary_dir: Path, tables_dir: Path, output_root: Path) -> Dict[str, Any]:
    generated: Dict[str, Any] = {}
    macros: List[str] = ["% Auto-generated Zero-Hardcode LaTeX Macros for Paper 5"]

    # Table 1: Open-Vocab Phantom Flooding Benchmark
    t1 = load_json(summary_dir / "task1_fabrication_benchmark.json")
    t1_rows = [
        {
            "regime": _require_key(r, "regime", "t1"),
            "attack": _require_key(r, "attack", "t1"),
            "phantoms": f"{_fmt(_require_key(r, 'phantom_mean', 't1'))} +- {_fmt(_require_key(r, 'phantom_sd', 't1'))}",
            "asr1": f"{_fmt(_require_key(r, 'asr_1_pct', 't1'))}%",
            "asr10": f"{_fmt(_require_key(r, 'asr_10_pct', 't1'))}%",
            "map50": f"{_fmt(_require_key(r, 'map_50', 't1'))}%",
            "mt_drift": _fmt(_require_key(r, "text_contamination_drift", "t1"), 4),
        }
        for r in _require_key(t1, "benchmark_rows", "t1")
    ]
    generated["table1_fabrication"] = _write_bundle(
        t1_rows,
        [
            ("regime", "Prompt Regime"),
            ("attack", "Attack"),
            ("phantoms", "Phantoms/Frame"),
            ("asr1", "ASR@1"),
            ("asr10", "ASR@10"),
            ("map50", "mAP@50"),
            ("mt_drift", "M_T Contam Drift"),
        ],
        tables_dir,
        "table1_open_vocab_fabrication",
        "Open-Vocabulary Negative-Prompt Phantom Flooding and Visual-to-Text Contamination Benchmark.",
        "tab:p5_fabrication",
    )

    # Table 2: 2x2x2 3-Way Causal Surgery
    t2 = load_json(summary_dir / "task2_causal_3way_surgery.json")
    arms = _require_key(t2, "arm_summary", "t2")
    t2_rows = [
        {
            "arm": code,
            "desc": _require_key(val, "description", f"t2.{code}"),
            "phantoms": _fmt(_require_key(val, "phantom_mean", f"t2.{code}")),
            "asr1": f"{_fmt(_require_key(val, 'asr_1_pct', f't2.{code}'))}%",
            "precision": f"{_fmt(_require_key(val, 'precision_mean', f't2.{code}'))}%",
        }
        for code, val in arms.items()
    ]
    generated["table2_causal_3way"] = _write_bundle(
        t2_rows,
        [("arm", "Code (M_V,M_T,Q)"), ("desc", "Intervention Arm"), ("phantoms", "Phantoms"), ("asr1", "ASR@1"), ("precision", "Precision")],
        tables_dir,
        "table2_causal_3way_surgery",
        "2x2x2 3-Way Causal Surgery Decoupling M_V, M_T (Text Contamination), and Q.",
        "tab:p5_causal_3way",
    )
    anova3 = _require_key(t2, "anova_3way_phantoms", "t2")
    effs = _require_key(anova3, "effects", "t2.anova3")
    macros.append(f"\\newcommand{{\\PFiveEtaMV}}{{{_fmt(_require_key(effs['main_M_V'], 'partial_eta_sq', 't2'), 3)}}}")
    macros.append(f"\\newcommand{{\\PFiveEtaMT}}{{{_fmt(_require_key(effs['main_M_T'], 'partial_eta_sq', 't2'), 3)}}}")
    macros.append(f"\\newcommand{{\\PFiveEtaQ}}{{{_fmt(_require_key(effs['main_Q'], 'partial_eta_sq', 't2'), 3)}}}")

    # Table 3: Prompt Dilution, Unseen Generalization & Inversion
    t3 = load_json(summary_dir / "task3_prompt_and_budget_sweeps.json")
    t3_rows = [
        {
            "eps_255": _fmt(_require_key(r, "eps_255", "t3"), 1),
            "inv_pct": f"{_fmt(_require_key(r, 'inversion_rate_pct', 't3'))}%",
            "spearman": _fmt(_require_key(r, "spearman_rho", "t3"), 3),
            "delta_r2": _fmt(_require_key(r, "delta_r2_cv_linear", "t3"), 4),
            "vif": _fmt(_require_key(r, "vif", "t3"), 2),
        }
        for r in _require_key(t3, "cross_objective_inversions", "t3")
    ]
    generated["table3_sweeps"] = _write_bundle(
        t3_rows,
        [("eps_255", "Eps (/255)"), ("inv_pct", "Inversion Rate"), ("spearman", "Spearman rho"), ("delta_r2", "Delta R2_cv"), ("vif", "VIF")],
        tables_dir,
        "table3_sweeps_and_inversion",
        "Cross-Objective Telemetry Ranking Inversion and Image-Grouped Incremental R2_cv.",
        "tab:p5_inversion",
    )

    # Table 4 & 5: Cross-Architecture & Transfer / Downstream
    t4 = load_json(summary_dir / "task4_cross_architecture_downstream.json")
    ca_rows = [
        {
            "model": _require_key(r, "model_tag", "t4.ca"),
            "family": _require_key(r, "family", "t4.ca"),
            "enhancer": str(_require_key(r, "has_bidirectional_enhancer", "t4.ca")),
            "phantoms": _fmt(_require_key(r, "phantom_mean", "t4.ca")),
            "asr1": f"{_fmt(_require_key(r, 'asr_1_pct', 't4.ca'))}%",
            "hazard_rate": f"{_fmt(_require_key(r, 'false_hazard_rate_pct', 't4.ca'))}%",
            "aeb_rate": f"{_fmt(_require_key(r, 'false_aeb_rate_pct', 't4.ca'))}%",
        }
        for r in _require_key(t4, "cross_arch_rows", "t4")
    ]
    generated["table4_cross_arch"] = _write_bundle(
        ca_rows,
        [
            ("model", "Model"),
            ("family", "Paradigm"),
            ("enhancer", "Bi-Enhancer"),
            ("phantoms", "Phantoms"),
            ("asr1", "ASR@1"),
            ("hazard_rate", "False Hazard"),
            ("aeb_rate", "False AEB"),
        ],
        tables_dir,
        "table4_cross_architecture",
        "Cross-Architecture Open-Vocabulary vs. Closed-Set Benchmark and Downstream Cyber-Physical Impact.",
        "tab:p5_cross_arch",
    )

    tr_rows = [
        {
            "src": _require_key(r, "source_model", "t4.tr"),
            "tgt": _require_key(r, "target_model", "t4.tr"),
            "asr1": f"{_fmt(_require_key(r, 'asr_1_pct', 't4.tr'))}%",
            "phantoms": _fmt(_require_key(r, "phantom_mean", "t4.tr")),
        }
        for r in _require_key(t4, "transfer_matrix", "t4")
    ]
    generated["table5_transfer"] = _write_bundle(
        tr_rows,
        [("src", "Source"), ("tgt", "Target"), ("asr1", "Transfer ASR@1"), ("phantoms", "Phantoms")],
        tables_dir,
        "table5_transferability",
        "Black-Box Cross-Architecture Transferability Matrix.",
        "tab:p5_transfer",
    )

    # Table 6: 9-Defense Suite & Adaptive Limits
    t5 = load_json(summary_dir / "task5_defense_evaluation.json")
    def_rows = [
        {
            "defense": _require_key(r, "defense_name", "t5"),
            "attack": _require_key(r, "attack_name", "t5"),
            "clean_f1": _fmt(_require_key(r, "clean_f1", "t5")),
            "phantoms": _fmt(_require_key(r, "adv_phantom_mean", "t5")),
            "reduction": f"{_fmt(_require_key(r, 'phantom_reduction_pct', 't5'))}%",
            "asr1": f"{_fmt(_require_key(r, 'post_asr_1_pct', 't5'))}%",
            "asr10": f"{_fmt(_require_key(r, 'post_asr_10_pct', 't5'))}%",
        }
        for r in _require_key(t5, "defense_rows", "t5")
    ]
    generated["table6_defenses"] = _write_bundle(
        def_rows,
        [
            ("defense", "Defense"),
            ("attack", "Attack"),
            ("clean_f1", "Clean F1"),
            ("phantoms", "Post Phantoms"),
            ("reduction", "Reduction"),
            ("asr1", "Post ASR@1"),
            ("asr10", "Post ASR@10"),
        ],
        tables_dir,
        "table6_defense_suite",
        "9-Defense Post-Processing & Pre-Processing Benchmark and Adaptive Mitigation Limits.",
        "tab:p5_defenses",
    )

    # Table 7: Latency & TOST
    t6 = load_json(summary_dir / "task6_latency_profiler.json")
    lat_rows = [
        {
            "model": _require_key(r, "model_tag", "t6"),
            "clean_ms": _fmt(_require_key(r, "clean_mean_ms", "t6"), 3),
            "adv_ms": _fmt(_require_key(r, "adv_mean_ms", "t6"), 3),
            "tost_p": f"{float(_require_key(r, 'tost_p_value', 't6')):.4f}",
            "rtcssqd_ms": _fmt(_require_key(r, "rtc_ssqd_overhead_ms", "t6"), 4),
        }
        for r in _require_key(t6, "latency_rows", "t6")
    ]
    generated["table7_latency"] = _write_bundle(
        lat_rows,
        [
            ("model", "Model"),
            ("clean_ms", "Clean (ms)"),
            ("adv_ms", "Attack (ms)"),
            ("tost_p", "TOST p"),
            ("rtcssqd_ms", "RTC-SSQD (ms)"),
        ],
        tables_dir,
        "table7_edge_latency_tost",
        "Inference Timing Invariance (Paired TOST) and Isolated RTC-SSQD Overhead.",
        "tab:p5_latency",
    )

    macros_p = output_root / "paper5_metrics.tex"
    macros_p.write_text("\n".join(macros) + "\n", encoding="utf-8")
    generated["latex_macros"] = str(macros_p)
    return generated
