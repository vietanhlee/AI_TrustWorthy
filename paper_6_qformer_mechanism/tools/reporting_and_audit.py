# -*- coding: utf-8 -*-
"""Sinh bảng LaTeX/CSV/MD, paper6_metrics.tex, đồ thị PDF/PNG và kiểm toán SHA-256 (0% hardcode) cho Paper 6."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_6_qformer_mechanism.utils.io_helpers import compute_sha256_file, load_json, save_csv, save_json


def _req(mapping: Mapping[str, Any], key: str, ctx: str = "") -> Any:
    if not isinstance(mapping, Mapping) or key not in mapping or mapping[key] is None:
        raise KeyError(f"Thiếu khóa bắt buộc '{key}' ({ctx}).")
    return mapping[key]


def _write_table(rows: Sequence[Dict[str, Any]], cols: Sequence[Tuple[str, str]], out_dir: Path, stem: str, caption: str, label: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = save_csv(rows, out_dir / f"{stem}.csv")
    headers = [h for _, h in cols]
    md = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        md.append("| " + " | ".join(str(r.get(k, "")) for k, _ in cols) + " |")
    md_p = out_dir / f"{stem}.md"
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")

    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%")
    tex = [
        r"\begin{table*}[!htbp]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{l{'c'*(len(cols)-1)}}}", r"\toprule",
        " & ".join(f"\\textbf{{{esc(h)}}}" for h in headers) + r" \\", r"\midrule",
    ]
    for r in rows:
        tex.append(" & ".join(esc(r.get(k, "")) for k, _ in cols) + r" \\")
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    tex_p = out_dir / f"{stem}.tex"
    tex_p.write_text("\n".join(tex) + "\n", encoding="utf-8")
    return {"csv": str(csv_p), "md": str(md_p), "tex": str(tex_p)}


def generate_all_tables(summary_dir: Path, tables_dir: Path, output_root: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    t1 = load_json(summary_dir / "task1_qformer_dynamics.json")
    t2 = load_json(summary_dir / "task2_causal_qformer_surgery.json")
    t3 = load_json(summary_dir / "task3_crosstask_inversion.json")
    t4 = load_json(summary_dir / "task4_generative_pope_chair.json")
    t5 = load_json(summary_dir / "task5_latency_tost.json")

    t1_rows = [
        {
            "attack": _req(r, "attack", "t1"),
            "eff_rank": f"{float(_req(r, 'effective_rank_mean', 't1')):.2f}",
            "redundancy": f"{float(_req(r, 'cosine_redundancy_mean', 't1')):.3f}",
            "win_turn": f"{float(_req(r, 'winning_query_turnover_pct', 't1')):.1f}%",
            "hit_rate": f"{100.0*float(_req(r, 'spatial_hit_rate_mean', 't1')):.1f}%",
            "itc_r1": f"{100.0*float(_req(r, 'itc_top1_acc', 't1')):.1f}%",
            "itm_acc": f"{100.0*float(_req(r, 'itm_acc', 't1')):.1f}%",
        }
        for r in _req(t1, "dynamics_rows", "t1")
    ]
    out["table1_dynamics"] = _write_table(
        t1_rows,
        [("attack", "Attack"), ("eff_rank", "Eff. Rank"), ("redundancy", "Cos Redund."), ("win_turn", "Win-Q Turn."), ("hit_rate", "Spatial Hit"), ("itc_r1", "ITC Top-1"), ("itm_acc", "ITM Acc")],
        tables_dir, "table1_qformer_dynamics", "Q-Former Query Rank Collapse, Winning-Query Turnover and Cross-Attention Diagnostics.", "tab:p6_dynamics",
    )

    arms = _req(t2, "arm_summary", "t2")
    an = _req(t2, "anova_2x2_itc_drop", "t2")
    t2_rows = [
        {
            "arm": k,
            "itc_score": f"{float(_req(v, 'pos_itc_sim_mean', f't2.{k}')):.4f}",
            "eff_rank": f"{float(_req(v, 'effective_rank_mean', f't2.{k}')):.2f}",
            "win_turn": f"{float(_req(v, 'winning_query_turnover_pct', f't2.{k}')):.1f}%",
        }
        for k, v in arms.items()
    ]
    out["table2_causal"] = _write_table(
        t2_rows,
        [("arm", "2x2 Arm (M_ViT x A_QF)"), ("itc_score", "Pos ITC Sim"), ("eff_rank", "Eff. Rank"), ("win_turn", "Win-Q Turn.")],
        tables_dir, "table2_causal_qformer_surgery", "2x2 Causal Surgery Decoupling Frozen ViT Memory (M_ViT) vs. Q-Former Routing (A_QF).", "tab:p6_causal",
    )

    t3_rows = [
        {
            "eps_255": f"{float(_req(r, 'eps_255', 't3')):.1f}",
            "inv_pct": f"{float(_req(r, 'inversion_rate_pct', 't3')):.2f}%",
            "delta_r2": f"{float(_req(r, 'delta_r2_cv_linear', 't3')):.4f}",
            "vif": f"{float(_req(r, 'vif', 't3')):.2f}",
        }
        for r in _req(t3, "inversion_rows", "t3")
    ]
    out["table3_inversion"] = _write_table(
        t3_rows,
        [("eps_255", "Eps (/255)"), ("inv_pct", "Cross-Task Inversion"), ("delta_r2", "Delta R2_cv"), ("vif", "VIF")],
        tables_dir, "table3_crosstask_inversion", "Cross-Task Telemetry Ranking Inversion (ITC vs. ITM) and Incremental R2_cv.", "tab:p6_inv",
    )

    t4_rows = [
        {
            "model": _req(r, "model_tag", "t4"),
            "condition": _req(r, "condition", "t4"),
            "pope_acc": f"{100.0*float(_req(r, 'pope_acc', 't4')):.1f}%",
            "yes_bias": f"{100.0*float(_req(r, 'pope_yes_rate', 't4')):.1f}%",
            "chair_s": f"{float(_req(r, 'chair_s', 't4')):.1f}%",
            "chair_i": f"{float(_req(r, 'chair_i', 't4')):.1f}%",
        }
        for r in _req(t4, "generative_rows", "t4")
    ]
    out["table4_pope_chair"] = _write_table(
        t4_rows,
        [("model", "Model"), ("condition", "Condition"), ("pope_acc", "POPE Acc"), ("yes_bias", "Yes Rate"), ("chair_s", "CHAIR_s"), ("chair_i", "CHAIR_i")],
        tables_dir, "table4_pope_and_chair", "Generative Cross-Task Transfer to BLIP-2 and InstructBLIP (POPE & CHAIR).", "tab:p6_gen",
    )

    t5_rows = [
        {
            "model": _req(r, "model_tag", "t5"),
            "clean_ms": f"{float(_req(r, 'clean_mean_ms', 't5')):.3f}",
            "adv_ms": f"{float(_req(r, 'adv_mean_ms', 't5')):.3f}",
            "tost_p": f"{float(_req(r, 'tost_p_value', 't5')):.4f}",
        }
        for r in _req(t5, "latency_rows", "t5")
    ]
    out["table5_latency"] = _write_table(
        t5_rows,
        [("model", "Model"), ("clean_ms", "Clean (ms)"), ("adv_ms", "Attack (ms)"), ("tost_p", "TOST p")],
        tables_dir, "table5_latency_tost", "Q-Former Batch-1 Timing Invariance (Paired TOST).", "tab:p6_lat",
    )

    macros = [
        "% Auto-generated Zero-Hardcode LaTeX Macros for Paper 6",
        f"\\newcommand{{\\PSixEtaMViT}}{{{float(_req(an['main_M_ViT'], 'partial_eta_sq', 't2')):.3f}}}",
        f"\\newcommand{{\\PSixEtaAQF}}{{{float(_req(an['main_A_QF'], 'partial_eta_sq', 't2')):.3f}}}",
    ]
    mp = output_root / "paper6_metrics.tex"
    mp.write_text("\n".join(macros) + "\n", encoding="utf-8")
    out["latex_macros"] = str(mp)
    return out


def generate_all_figures(summary_dir: Path, fig_dir: Path) -> Dict[str, Dict[str, str]]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    figs: Dict[str, Dict[str, str]] = {}

    def _save(fig: plt.Figure, stem: str) -> Dict[str, str]:
        p1, p2 = fig_dir / f"{stem}.pdf", fig_dir / f"{stem}.png"
        fig.savefig(p1, bbox_inches="tight")
        fig.savefig(p2, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return {"pdf": str(p1), "png": str(p2)}

    t1 = load_json(summary_dir / "task1_qformer_dynamics.json")
    rows = t1["dynamics_rows"]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    xs = np.arange(len(rows))
    ax.bar(xs, [float(r["effective_rank_mean"]) for r in rows], color="#2B6CB0")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["attack"] for r in rows], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Query Effective Rank")
    ax.set_title("Q-Former Query Rank Collapse Across Attack Families")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    figs["fig1_query_collapse"] = _save(fig, "fig1_qformer_rank_collapse")

    t2 = load_json(summary_dir / "task2_causal_qformer_surgery.json")
    arms = t2["arm_summary"]
    names = list(arms.keys())
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(np.arange(len(names)), [float(arms[k]["pos_itc_sim_mean"]) for k in names], color=["#4A5568", "#3182CE", "#DD6B20", "#C53030"])
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Positive ITC Max Similarity")
    ax.set_title("2x2 Causal Q-Former Surgery (M_ViT x A_QF)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    figs["fig2_causal_qformer"] = _save(fig, "fig2_causal_qformer_surgery")
    return figs


def generate_report_and_provenance(summary_dir: Path, output_root: Path, fig_dir: Path) -> Dict[str, Any]:
    t1 = load_json(summary_dir / "task1_qformer_dynamics.json")
    t2 = load_json(summary_dir / "task2_causal_qformer_surgery.json")
    lines = [
        "# Paper 6 Experiment Results Report (Strict Provenance)",
        f"- Generated UTC: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## Q-Former Dynamics (Task 1)",
    ]
    for r in _req(t1, "dynamics_rows", "t1"):
        lines.append(f"- `{_req(r, 'attack', 't1')}`: EffRank=`{float(_req(r, 'effective_rank_mean', 't1')):.2f}`, WinQ-Turnover=`{float(_req(r, 'winning_query_turnover_pct', 't1')):.1f}%`")
    lines.extend(["", "## 2x2 Causal Surgery (Task 2)"])
    an = _req(t2, "anova_2x2_itc_drop", "t2")
    lines.append(f"- eta_p^2(M_ViT)=`{float(_req(an['main_M_ViT'], 'partial_eta_sq', 't2')):.3f}`, eta_p^2(A_QF)=`{float(_req(an['main_A_QF'], 'partial_eta_sq', 't2')):.3f}`")
    rep_p = output_root / "EXPERIMENT_RESULTS_REPORT.md"
    rep_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest_p = output_root / "audit" / "provenance_manifest.json"
    arts = []
    for base in (output_root, fig_dir):
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.resolve() != manifest_p.resolve():
                    arts.append({"path": str(p.resolve()), "size_bytes": p.stat().st_size, "sha256": compute_sha256_file(p)})
    save_json({"generated_utc": datetime.now(timezone.utc).isoformat(), "artifact_count": len(arts), "artifacts": arts}, manifest_p)

    # Tự kiểm toán toàn vẹn
    loaded = load_json(manifest_p)
    ok = all(Path(a["path"]).exists() and compute_sha256_file(Path(a["path"])) == a["sha256"] for a in loaded["artifacts"])
    return {"report_path": str(rep_p), "manifest_path": str(manifest_p), "verified": ok, "checked_count": len(arts)}
