#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script sinh 2 hình chuẩn tạp chí Elsevier Neurocomputing cho Paper 1:
  1. fig/fig_sweep_family_correlation.{pdf,png}:
     Cập nhật đủ 11 họ tấn công hoạt động (bỏ Box Misalign Null, bổ sung TOG-Vanishing,
     DAG Mislabeling và Obj.-Matched Enc. BCE) trên cả 3 panel Dose-Response, Cosine và Turnover.
  2. fig/fig_iou_matched_sensitivity.{pdf,png}:
     Hình 3 panel mới cho Mục 5.7 — đường cong mAP@50 theo mức giảm IoU hộp tham chiếu
     Delta_IoU_ref in [0.00, 0.90] (N=4,500) cho cả RT-DETR-R18VD và RT-DETR-R50VD,
     kèm biểu đồ hiệu từng ảnh ghép cặp (Scale - Center, pp) và 95% bootstrap CI.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"g:\Edge_Sec\paper_1_aqsm_mechanism")
OUT = ROOT / "outputs"
FIG_DIR = ROOT / "fig"


def _set_pub_style() -> None:
    """Cấu hình kiểu chữ và độ phân giải chuẩn Elsevier (DejaVu Serif, 300 DPI)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "axes.edgecolor": "black",
        "axes.linewidth": 0.9,
        "savefig.dpi": 300,
    })


def generate_fig_sweep_11fam() -> None:
    """Tái sinh fig_sweep_family_correlation.{pdf,png} với đủ 11 họ tấn công hoạt động."""
    mb_path = OUT / "summary_json_r18" / "matched_budget_results.json"
    r4_path = OUT / "summary_json_r18" / "round4_upgrades_r18.json"
    mb = json.loads(mb_path.read_text(encoding="utf-8"))
    r4 = json.loads(r4_path.read_text(encoding="utf-8"))

    sr_old = mb["sweep_results"]
    sr_new = r4["published_and_objective_matched_sweep_t20"]
    clean_map = float(mb["clean_baseline"]["mAP@50"])

    eps_pairs = [
        ("eps_0.5", "0.5/255", "0.5"),
        ("eps_1", "1/255", "1"),
        ("eps_2", "2/255", "2"),
        ("eps_4", "4/255", "4"),
        ("eps_8", "8/255", "8"),
        ("eps_16", "16/255", "16"),
    ]

    # 11 họ hoạt động (phân biệt màu sắc, ký hiệu và nét đứt cho 3 họ mới công bố/đồng mục tiêu)
    families: List[Tuple[str, str, str, str, str, str]] = [
        ("old", "aqsm", "AQSM (Enc. Probe)", "#d62728", "o", "-"),
        ("new", "enc_tog_vanishing", "Obj.-Matched Enc. BCE", "#bcbd22", "h", "--"),
        ("old", "enc_attn", "Enc. Attn. Disrupt.", "#ff7f0e", "v", "-"),
        ("old", "pure_memory", "Memory Disruption", "#2ca02c", "D", "-"),
        ("old", "mem_reg_aqsm", "Mem-Reg AQSM", "#17becf", "X", "-"),
        ("new", "tog_vanishing", "TOG-Vanishing", "#e377c2", "p", "--"),
        ("new", "dag_mislabel", "DAG Mislabeling", "#000000", "d", "-."),
        ("old", "vanishing", "Query Vanishing", "#9467bd", "s", "-"),
        ("old", "fabrication", "Proposal Fabrication", "#8c564b", "P", "-"),
        ("old", "taskpgd", "End-to-End PGD", "#1f77b4", "^", "-"),
        ("old", "gaussian_noise", "Gaussian Noise", "#7f7f7f", "*", ":"),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.35))
    ax1.axhline(clean_map, color="black", linestyle=":", linewidth=1.0, alpha=0.55)

    for src, fkey, label, color, marker, ls in families:
        maps, coss, turns = [], [], []
        for ek_old, ek_new, _ in eps_pairs:
            d = sr_old[fkey][ek_old] if src == "old" else sr_new[fkey][ek_new]
            maps.append(float(d["mAP@50"]))
            coss.append(float(d["post_encoder_cosine"]))
            turns.append(float(d["unweighted_turnover_pct"]))
        xs_eps = list(range(len(eps_pairs)))
        lw = 1.9 if src == "new" or fkey in ("aqsm", "taskpgd") else 1.45
        ms = 5.4 if src == "new" else 4.8
        ax1.plot(xs_eps, maps, marker=marker, linestyle=ls, color=color, linewidth=lw, markersize=ms, label=label)
        ax2.plot(coss, maps, marker=marker, linestyle=ls, color=color, linewidth=lw, markersize=ms, label=label)
        ax3.plot(turns, maps, marker=marker, linestyle=ls, color=color, linewidth=lw, markersize=ms, label=label)

    ax1.set_xticks(range(len(eps_pairs)))
    ax1.set_xticklabels([x[2] for x in eps_pairs], fontsize=9)
    ax1.set_xlabel("Perturbation Budget $\\epsilon$ (/255)", fontweight="bold", fontsize=9.5)
    ax1.set_ylabel("Subset mAP@50 (%)", fontweight="bold", fontsize=9.5)
    ax1.set_title("(a) Dose-Response Across 11 Families ($N=500$)", fontweight="bold", fontsize=9.8)
    ax1.set_ylim(-3, 72)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_xlabel("Post-Encoder Memory Cosine", fontweight="bold", fontsize=9.5)
    ax2.set_ylabel("Subset mAP@50 (%)", fontweight="bold", fontsize=9.5)
    ax2.set_title("(b) mAP@50 vs. Encoder Memory Cosine", fontweight="bold", fontsize=9.8)
    ax2.set_xlim(-0.02, 1.05)
    ax2.set_ylim(-3, 72)
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax3.set_xlabel("Unweighted Top-300 Turnover (%)", fontweight="bold", fontsize=9.5)
    ax3.set_ylabel("Subset mAP@50 (%)", fontweight="bold", fontsize=9.5)
    ax3.set_title("(c) mAP@50 vs. Top-300 Selection Turnover", fontweight="bold", fontsize=9.8)
    ax3.set_xlim(-3, 100)
    ax3.set_ylim(-3, 72)
    ax3.grid(True, linestyle="--", alpha=0.4)

    handles, labels = ax3.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=8.2,
        bbox_to_anchor=(0.5, -0.05),
        columnspacing=1.1,
        handletextpad=0.5,
    )
    plt.tight_layout(rect=[0.0, 0.14, 1.0, 1.0])

    out_pdf = FIG_DIR / "fig_sweep_family_correlation.pdf"
    out_png = FIG_DIR / "fig_sweep_family_correlation.png"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()
    print(f"[OK] Generated 11-family {out_pdf.name} & {out_png.name}")


def _load_full_iou_curve(model_key: str) -> Dict[str, object]:
    """Ghép dữ liệu Delta_IoU in {0.00..0.40} (task11) với {0.50, 0.65, 0.80, 0.90} (task12 có CI)."""
    sdir = OUT / f"summary_json_{model_key}"
    t11 = json.loads((sdir / f"iou_matched_sensitivity_{model_key}.json").read_text(encoding="utf-8"))
    t12 = json.loads((sdir / f"round4_upgrades_{model_key}.json").read_text(encoding="utf-8"))["extended_iou_matched_sweep_n4500"]

    clean_m50 = float(t12["clean_mAP@50"])
    xs: List[float] = [0.0]
    c_vals: List[float] = [clean_m50]
    s_vals: List[float] = [clean_m50]

    for row in t11["iou_matched_sweep"]:
        d = float(row["target_delta_iou"])
        if d < 0.49:
            xs.append(d)
            c_vals.append(float(row["center_only"]["mAP@50"]))
            s_vals.append(float(row["scale_only"]["mAP@50"]))

    ci_deltas, ci_means, ci_lo, ci_hi = [], [], [], []
    for row in t12["sweep"]:
        d = float(row["target_delta_iou"])
        xs.append(d)
        c_vals.append(float(row["center_mAP@50"]))
        s_vals.append(float(row["scale_mAP@50"]))
        ci_deltas.append(d)
        ci_means.append(float(row["per_image_gap_scale_minus_center_pp"]))
        ci_lo.append(float(row["per_image_gap_ci95"][0]))
        ci_hi.append(float(row["per_image_gap_ci95"][1]))

    return {
        "xs": xs,
        "center": c_vals,
        "scale": s_vals,
        "ci_deltas": ci_deltas,
        "ci_means": ci_means,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }


def generate_fig_iou_matched() -> None:
    """Sinh hình 3 panel mới cho Mục 5.7 (Exact IoU-Drop Center vs Scale Sensitivity, N=4,500)."""
    r18 = _load_full_iou_curve("r18")
    r50 = _load_full_iou_curve("r50")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 3.95))

    for ax, dat, title, gap80_str, ylo, yhi in [
        (ax1, r18, "(a) RT-DETR-R18VD ($N=4,500$, 3 Layers)", "+10.96 pp", 26, 70),
        (ax2, r50, "(b) RT-DETR-R50VD ($N=4,500$, 6 Layers)", "+7.68 pp", 44, 76),
    ]:
        xs = np.array(dat["xs"])
        c_y = np.array(dat["center"])
        s_y = np.array(dat["scale"])
        ax.axvspan(0.0, 0.50, color="#e8f4f8", alpha=0.55, label="Local Refinement Zone ($\\leq 0.50$)")
        ax.plot(xs, s_y, "-s", color="#1f77b4", linewidth=2.0, markersize=5.5, label="Scale-Only $(w,h)$")
        ax.plot(xs, c_y, "-o", color="#d62728", linewidth=2.0, markersize=5.5, label="Center-Only $(c_x,c_y)$")
        ax.fill_between(xs, c_y, s_y, where=(s_y >= c_y), color="#f4a582", alpha=0.35, interpolate=True)
        # Chú thích chênh lệch tại Delta_IoU = 0.80
        idx80 = int(np.argmin(np.abs(xs - 0.80)))
        mid_y = 0.5 * (c_y[idx80] + s_y[idx80])
        ax.annotate(
            gap80_str,
            xy=(0.80, mid_y),
            xytext=(0.56, mid_y - 3.5),
            fontsize=8.6,
            fontweight="bold",
            color="#8b0000",
            arrowprops=dict(arrowstyle="->", color="#8b0000", lw=1.0),
        )
        ax.set_xlabel("Reference-Box IoU Drop ($\\Delta\\mathrm{IoU}_{\\mathrm{ref}}$)", fontweight="bold", fontsize=9.3)
        ax.set_ylabel("Pooled mAP@50 (%)", fontweight="bold", fontsize=9.3)
        ax.set_title(title, fontweight="bold", fontsize=9.8)
        ax.set_xlim(-0.02, 0.94)
        ax.set_ylim(ylo, yhi)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    # Panel (c): Paired Per-Image Scale-minus-Center Gap with 95% Bootstrap CI
    labels_x = ["0.50", "0.65", "0.80", "0.90"]
    x_pos = np.arange(len(labels_x))
    w = 0.34

    for offset, dat, lbl, col in [
        (-w / 2, r18, "RT-DETR-R18VD", "#d62728"),
        (+w / 2, r50, "RT-DETR-R50VD", "#1f77b4"),
    ]:
        means = np.array(dat["ci_means"])
        lo = np.array(dat["ci_lo"])
        hi = np.array(dat["ci_hi"])
        yerr = np.vstack([means - lo, hi - means])
        bars = ax3.bar(
            x_pos + offset,
            means,
            width=w,
            color=col,
            alpha=0.85,
            edgecolor="black",
            linewidth=0.8,
            yerr=yerr,
            capsize=3.5,
            label=lbl,
        )
        for bx, val, hi_v in zip(x_pos + offset, means, hi):
            ax3.text(bx, hi_v + 0.35, f"+{val:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(labels_x, fontsize=9)
    ax3.set_xlabel("Reference-Box IoU Drop ($\\Delta\\mathrm{IoU}_{\\mathrm{ref}}$)", fontweight="bold", fontsize=9.3)
    ax3.set_ylabel("Paired Per-Image Gap $\\Delta\\mathrm{AP}_{\\mathrm{S}-\\mathrm{C}}$ (pp)", fontweight="bold", fontsize=9.0)
    ax3.set_title("(c) Paired Per-Image Gap [95% CI]", fontweight="bold", fontsize=9.8)
    ax3.set_ylim(0, 14.5)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax3.legend(loc="upper left", fontsize=8.2, frameon=True)

    plt.tight_layout()
    out_pdf = FIG_DIR / "fig_iou_matched_sensitivity.pdf"
    out_png = FIG_DIR / "fig_iou_matched_sensitivity.png"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()
    print(f"[OK] Generated new {out_pdf.name} & {out_png.name}")


def main() -> None:
    _set_pub_style()
    generate_fig_sweep_11fam()
    generate_fig_iou_matched()


if __name__ == "__main__":
    main()
