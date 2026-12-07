# -*- coding: utf-8 -*-
"""Tự động vẽ đồ thị vector PDF & PNG 300 DPI từ JSON thực nghiệm Paper 5 (0% hardcode)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_5_grounding_dino_security.utils.io_helpers import load_json


def _save(fig: plt.Figure, fig_dir: Path, stem: str) -> Dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = fig_dir / f"{stem}.pdf"
    png_p = fig_dir / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"pdf": str(pdf_p), "png": str(png_p)}


def generate_all_figures(summary_dir: Path, fig_dir: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}

    # Fig 1: Open-Vocab Phantom Flooding across Attacks
    t1 = load_json(summary_dir / "task1_fabrication_benchmark.json")
    rows = [r for r in t1["benchmark_rows"] if r["regime"] == "mixed_pos_neg"] or t1["benchmark_rows"]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    xs = np.arange(len(rows))
    ax.bar(xs, [float(r["phantom_mean"]) for r in rows], yerr=[float(r["phantom_sd"]) for r in rows], capsize=3, color="#2B6CB0")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["attack"] for r in rows], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Surviving Phantoms / Frame")
    ax.set_title("Open-Vocabulary Negative-Prompt Phantom Flooding (Mixed Regime)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    out["fig1_fabrication"] = _save(fig, fig_dir, "fig1_open_vocab_fabrication")

    # Fig 2: 2x2x2 3-Way Causal Surgery (8 Arms)
    t2 = load_json(summary_dir / "task2_causal_3way_surgery.json")
    arms = t2["arm_summary"]
    codes = list(arms.keys())
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.bar(np.arange(len(codes)), [float(arms[c]["phantom_mean"]) for c in codes], color="#DD6B20", edgecolor="#7B341E")
    ax.set_xticks(np.arange(len(codes)))
    ax.set_xticklabels(codes, fontsize=8)
    ax.set_xlabel("Intervention Code (M_V, M_T, Q)")
    ax.set_ylabel("Mean Phantoms")
    ax.set_title("2x2x2 3-Way Causal Disentanglement (M_V x M_T x Q)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    out["fig2_causal_3way"] = _save(fig, fig_dir, "fig2_causal_3way_surgery")

    # Fig 3: Prompt-Length Dilution & Budget Sweep
    t3 = load_json(summary_dir / "task3_prompt_and_budget_sweeps.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))
    pl = t3["prompt_length_sweep"]
    ax1.plot([int(p["prompt_length"]) for p in pl], [float(p["phantom_mean"]) for p in pl], marker="o", color="#2B6CB0")
    ax1.set_xlabel("Number of Prompt Phrases (L)")
    ax1.set_ylabel("Surviving Phantoms")
    ax1.set_title("Prompt-Length Budget Cannibalization")
    ax1.grid(True, linestyle="--", alpha=0.4)

    bs = t3["budget_sweep"]
    ax2.plot([float(p["eps_255"]) for p in bs], [float(p["phantom_mean"]) for p in bs], marker="s", color="#C53030")
    ax2.set_xlabel("Budget eps (/255)")
    ax2.set_ylabel("Surviving Phantoms")
    ax2.set_title("Unsaturated Budget Sweep")
    ax2.grid(True, linestyle="--", alpha=0.4)
    out["fig3_sweeps"] = _save(fig, fig_dir, "fig3_prompt_and_budget_sweeps")

    # Fig 4: Cross-Architecture Transferability Heatmap
    t4 = load_json(summary_dir / "task4_cross_architecture_downstream.json")
    tr = t4["transfer_matrix"]
    models = sorted({r["source_model"] for r in tr} | {r["target_model"] for r in tr})
    mat = np.zeros((len(models), len(models)), dtype=np.float64)
    imap = {m: i for i, m in enumerate(models)}
    for r in tr:
        mat[imap[r["source_model"]], imap[r["target_model"]]] = float(r["asr_1_pct"])
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=100.0)
    ax.set_xticks(range(len(models)))
    ax.set_yticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=7)
    ax.set_yticklabels(models, fontsize=7)
    for i in range(len(models)):
        for j in range(len(models)):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Transfer ASR@1 (%)")
    ax.set_title("Cross-Architecture Transferability")
    out["fig4_transfer"] = _save(fig, fig_dir, "fig4_transferability_heatmap")

    # Fig 5: Defense Pareto Frontier
    t5 = load_json(summary_dir / "task5_defense_evaluation.json")
    drows = [r for r in t5["defense_rows"] if r["attack_name"] == "lgs_fab"] or t5["defense_rows"]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    xs = [float(r["clean_f1"]) for r in drows]
    ys = [float(r["phantom_reduction_pct"]) for r in drows]
    ax.scatter(xs, ys, s=60, c="#2F855A", edgecolors="#1C4532")
    for r, xv, yv in zip(drows, xs, ys):
        ax.annotate(r["defense_name"], (xv, yv), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Clean F1 (%)")
    ax.set_ylabel("Phantom Reduction (%)")
    ax.set_title("9-Defense Pareto Frontier (RTC-SSQD vs. Spatial Baselines)")
    ax.grid(True, linestyle="--", alpha=0.4)
    out["fig5_defense_pareto"] = _save(fig, fig_dir, "fig5_defense_pareto")

    # Fig 6: Latency Comparison
    t6 = load_json(summary_dir / "task6_latency_profiler.json")
    lr = t6["latency_rows"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    xm = np.arange(len(lr))
    w = 0.32
    ax.bar(xm - w / 2, [float(r["clean_mean_ms"]) for r in lr], width=w, label="Clean", color="#3182CE")
    ax.bar(xm + w / 2, [float(r["adv_mean_ms"]) for r in lr], width=w, label="Attack", color="#E53E3E")
    ax.set_xticks(xm)
    ax.set_xticklabels([r["model_tag"] for r in lr], fontsize=8)
    ax.set_ylabel("Batch-1 Latency (ms)")
    ax.set_title("Inference Timing Invariance (Paired TOST)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    out["fig6_latency"] = _save(fig, fig_dir, "fig6_latency_invariance")
    return out
