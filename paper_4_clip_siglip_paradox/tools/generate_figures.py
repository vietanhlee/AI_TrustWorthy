# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.tools.generate_figures
Mục đích: Tự động xuất toàn bộ đồ thị khoa học dạng PDF vector và PNG 300 DPI (matplotlib thuần,
không dùng seaborn, 0% số liệu hardcode — đọc 100% từ JSON kết quả thực nghiệm Task 1..6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_4_clip_siglip_paradox.utils.io_helpers import load_json


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> Dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = fig_dir / f"{stem}.pdf"
    png_p = fig_dir / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"pdf": str(pdf_p), "png": str(png_p)}


def generate_all_figures(summary_dir: Path, fig_dir: Path) -> Dict[str, Dict[str, str]]:
    """Sinh tự động bộ hình Fig 1..Fig 6 từ JSON thực nghiệm Paper 4."""
    outputs: Dict[str, Dict[str, str]] = {}

    # Fig 1: Softmax-Free Paradox Bar Chart (Task 1)
    t1 = load_json(summary_dir / "task1_paradox_benchmark.json")
    rows = [r for r in t1["main_paradox_rows"] if r["attack"] == "mcf"]
    if not rows:
        rows = t1["main_paradox_rows"][:6]
    labels = [f"{r['model_tag']}\n({r['norm_mode']})" for r in rows]
    vals = [float(r["phantom_mean"]) for r in rows]
    errs = [float(r["phantom_sd"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(labels))
    ax.bar(x, vals, yerr=errs, capsize=4, color="#2B6CB0", edgecolor="#1A365D")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Surviving Phantom Concepts / Image")
    ax.set_title("Softmax-Free Security Paradox: Multi-Concept Flooding Volume")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    outputs["fig1_paradox_volume"] = _save_fig(fig, fig_dir, "fig1_softmax_free_paradox")

    # Fig 2: Budget & Dose-Response Sweeps (Task 2)
    t2 = load_json(summary_dir / "task2_sweeps_and_inversion.json")
    eps_curves = t2.get("budget_sweep", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for m_tag, pts in eps_curves.items():
        xs = [float(p["eps_255"]) for p in pts]
        ys = [float(p["phantom_mean"]) for p in pts]
        ax1.plot(xs, ys, marker="o", label=m_tag)
    ax1.set_xlabel("Perturbation Budget eps (/255)")
    ax1.set_ylabel("Phantom Concepts")
    ax1.set_title("Unsaturated Budget Sweep")
    ax1.grid(True, linestyle="--", alpha=0.4)
    if eps_curves:
        ax1.legend(fontsize=7)

    dose_curves = t2.get("dose_response_k", {})
    for m_tag, pts in dose_curves.items():
        xs = [int(p["k_concepts"]) for p in pts]
        ys = [float(p["phantom_mean"]) for p in pts]
        ax2.plot(xs, ys, marker="s", label=m_tag)
    ax2.set_xlabel("Target Flood Concepts (K)")
    ax2.set_ylabel("Surviving Phantoms")
    ax2.set_title("Multi-Concept Dose-Response")
    ax2.grid(True, linestyle="--", alpha=0.4)
    if dose_curves:
        ax2.legend(fontsize=7)
    outputs["fig2_sweeps"] = _save_fig(fig, fig_dir, "fig2_budget_and_dose_response")

    # Fig 3: 2x2 Causal Pooling Surgery Interaction (Task 3)
    t3 = load_json(summary_dir / "task3_causal_pooling_surgery.json")
    models_t3 = list(t3["models"].keys())
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    arm_order = ["clean", "routing_only", "memory_only", "attack"]
    width = 0.18
    x = np.arange(len(models_t3))
    colors = ["#4A5568", "#DD6B20", "#3182CE", "#C53030"]
    for idx, arm in enumerate(arm_order):
        ys = [float(t3["models"][m]["arm_summary"][arm]["phantom_mean"]) for m in models_t3]
        ax.bar(x + (idx - 1.5) * width, ys, width=width, label=arm, color=colors[idx])
    ax.set_xticks(x)
    ax.set_xticklabels(models_t3, fontsize=8)
    ax.set_ylabel("Mean Phantom Concepts")
    ax.set_title("2x2 Causal Pooling Surgery (Patch Value V vs. Pooling Routing A)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    outputs["fig3_causal_pooling"] = _save_fig(fig, fig_dir, "fig3_causal_pooling_surgery")

    # Fig 4: Black-Box Transferability Heatmap (Task 4)
    t4 = load_json(summary_dir / "task4_retrieval_transfer_downstream.json")
    tr_list = t4["transfer_matrix"]
    models_tr = sorted({r["source_model"] for r in tr_list} | {r["target_model"] for r in tr_list})
    mat = np.zeros((len(models_tr), len(models_tr)), dtype=np.float64)
    idx_map = {m: i for i, m in enumerate(models_tr)}
    for r in tr_list:
        mat[idx_map[r["source_model"]], idx_map[r["target_model"]]] = float(r["asr_1_pct"])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=100.0)
    ax.set_xticks(range(len(models_tr)))
    ax.set_yticks(range(len(models_tr)))
    ax.set_xticklabels(models_tr, rotation=35, ha="right", fontsize=7)
    ax.set_yticklabels(models_tr, fontsize=7)
    for i in range(len(models_tr)):
        for j in range(len(models_tr)):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Transfer ASR@1 (%)")
    ax.set_title("Cross-Architecture Transferability Matrix")
    outputs["fig4_transfer_heatmap"] = _save_fig(fig, fig_dir, "fig4_transferability_heatmap")

    # Fig 5: Defense Pareto Frontier (Task 5)
    t5 = load_json(summary_dir / "task5_defense_evaluation.json")
    def_rows = [r for r in t5["defense_rows"] if r["attack_name"] == "mcf"]
    if not def_rows:
        def_rows = t5["defense_rows"]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    xs = [float(r["clean_f1"]) for r in def_rows]
    ys = [float(r["phantom_reduction_pct"]) for r in def_rows]
    ax.scatter(xs, ys, s=60, c="#2F855A", edgecolors="#1C4532")
    for r, xv, yv in zip(def_rows, xs, ys):
        ax.annotate(r["defense_name"], (xv, yv), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Clean Multi-Label F1")
    ax.set_ylabel("Phantom Volume Reduction (%)")
    ax.set_title("Defense Pareto Frontier: Clean Utility vs. Phantom Suppression")
    ax.grid(True, linestyle="--", alpha=0.4)
    outputs["fig5_defense_pareto"] = _save_fig(fig, fig_dir, "fig5_defense_pareto")

    # Fig 6: Latency Comparison (Task 6)
    t6 = load_json(summary_dir / "task6_latency_profiler.json")
    l_rows = t6["latency_rows"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    xm = np.arange(len(l_rows))
    w = 0.32
    ax.bar(xm - w / 2, [float(r["clean_mean_ms"]) for r in l_rows], width=w, label="Clean", color="#3182CE")
    ax.bar(xm + w / 2, [float(r["adv_mean_ms"]) for r in l_rows], width=w, label="Attack", color="#E53E3E")
    ax.set_xticks(xm)
    ax.set_xticklabels([r["model_tag"] for r in l_rows], fontsize=8)
    ax.set_ylabel("Batch-1 Latency (ms)")
    ax.set_title("Inference Timing Invariance (Paired TOST)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    outputs["fig6_latency"] = _save_fig(fig, fig_dir, "fig6_latency_invariance")
    return outputs
