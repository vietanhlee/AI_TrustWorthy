"""
Sinh Hình 1 (fig1_system_architecture.pdf & .png) hoàn toàn bằng mã nguồn vector (matplotlib),
không sử dụng bất kỳ hình ảnh minh họa sinh bằng AI nào nhằm tuân thủ 100% chính sách
Generative AI hiện hành của Elsevier (Neurocomputing).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#0f172a",
    title_size: float = 8.8,
    sub_size: float = 7.4,
    lw: float = 1.6,
) -> None:
    """Vẽ khối kiến trúc bo góc với khoảng đệm rộng, đảm bảo chữ không bao giờ tràn viền."""
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.16",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h * 0.72,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2.0,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=sub_size,
        color="#334155",
        linespacing=1.28,
        zorder=4,
    )


def draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#334155",
    lw: float = 1.6,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    """Vẽ mũi tên kết nối chuẩn vector."""
    arr = patches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.8,head_width=3.5",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)


def build_figure() -> None:
    """Tạo và lưu fig1_system_architecture.pdf và .png sạch tuyệt đối (300 DPI)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(12.4, 4.95), dpi=300)
    ax.set_xlim(0.0, 15.6)
    ax.set_ylim(0.0, 6.25)
    ax.axis("off")

    # Vùng nền phân tách RQ1 (Encoder + Selection) và RQ2 (Deformable Decoder)
    enc_zone = patches.FancyBboxPatch(
        (2.40, 1.78),
        6.85,
        2.68,
        boxstyle="round,pad=0.05,rounding_size=0.20",
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(enc_zone)
    ax.text(
        5.15,
        1.96,
        "Coupled Encoder & Query-Selection Interface (RQ1)",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#475569",
        zorder=2,
    )

    dec_zone = patches.FancyBboxPatch(
        (9.75, 1.78),
        5.65,
        2.68,
        boxstyle="round,pad=0.05,rounding_size=0.20",
        facecolor="#f0fdf4",
        edgecolor="#bbf7d0",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(dec_zone)
    ax.text(
        11.82,
        1.96,
        "Deformable Decoder & Geometry (RQ2)",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#166534",
        zorder=2,
    )

    # Hàng chính các khối xử lý
    y_main, h_main = 2.30, 1.95
    draw_box(
        ax,
        0.20,
        y_main,
        1.85,
        h_main,
        "Input Image",
        r"$X + \delta \in [0,1]^{3\times 640^2}$" + "\n" + r"$\|\delta\|_\infty \leq \epsilon$",
        facecolor="#eef2ff",
        edgecolor="#6366f1",
        title_color="#312e81",
    )
    draw_box(
        ax,
        2.62,
        y_main,
        1.90,
        h_main,
        "CNN Backbone",
        "ResNet-18VD / 50VD\nMulti-scale pyramid\n" + r"$\{S_3, S_4, S_5\}$",
        facecolor="#e0f2fe",
        edgecolor="#0284c7",
        title_color="#0c4a6e",
    )
    draw_box(
        ax,
        4.92,
        y_main,
        1.92,
        h_main,
        "Hybrid Encoder",
        "AIFI ($S_5$) + CCFF\nShared memory " + r"$\mathbf{M}$" + "\n" + r"$N_a = 8,400$ tokens",
        facecolor="#dbeafe",
        edgecolor="#2563eb",
        title_color="#1e3a8a",
    )
    draw_box(
        ax,
        7.22,
        y_main,
        1.85,
        h_main,
        "Top-K Selection",
        r"$\max_c \sigma(L^{\mathrm{enc}}_{i,c})$" + "\n" + r"$8,400 \rightarrow N_q = 300$" + "\n" + r"Prior $Q = (E, b^{\mathrm{init}})$",
        facecolor="#fef3c7",
        edgecolor="#d97706",
        title_color="#92400e",
    )
    draw_box(
        ax,
        9.95,
        y_main,
        2.50,
        h_main,
        "Deformable Decoder",
        "3 (R18) / 6 (R50) layers\n12 sparse keys per head\nIterative box refinement",
        facecolor="#dcfce7",
        edgecolor="#16a34a",
        title_color="#14532d",
    )
    draw_box(
        ax,
        12.88,
        y_main,
        2.32,
        h_main,
        "Set Predictions",
        "Fixed 300 slots (no NMS)\nClass-aware COCO mAP\n(vs. class-blind turnover)",
        facecolor="#f1f5f9",
        edgecolor="#475569",
        title_color="#0f172a",
    )

    # Mũi tên chính dọc pipeline
    yc = y_main + h_main / 2.0
    draw_arrow(ax, 2.13, yc, 2.54, yc)
    draw_arrow(ax, 4.60, yc, 4.84, yc)
    draw_arrow(ax, 6.92, yc, 7.14, yc)
    draw_arrow(ax, 9.15, yc, 9.87, yc, color="#b45309", lw=1.9)
    draw_arrow(ax, 12.53, yc, 12.80, yc, color="#15803d", lw=1.9)
    ax.text(9.50, yc + 0.24, r"$Q$", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#b45309")

    # Đường Shared-Memory Cross-Attention Highway dạng cầu vuông góc gọn phía trên (không đè nhãn vùng!)
    y_bridge = 5.20
    x_enc_mid = 5.88
    x_dec_mid = 11.20
    ax.plot(
        [x_enc_mid, x_enc_mid, x_dec_mid],
        [y_main + h_main + 0.08, y_bridge, y_bridge],
        color="#1d4ed8",
        linewidth=2.0,
        zorder=5,
    )
    draw_arrow(ax, x_dec_mid, y_bridge, x_dec_mid, y_main + h_main + 0.08, color="#1d4ed8", lw=2.0)
    ax.text(
        (x_enc_mid + x_dec_mid) / 2.0,
        5.72,
        r"Shared-Memory Cross-Attention Highway ($\mathbf{M}$ read at every decoder layer)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#1e40af",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1.1),
        zorder=6,
    )

    # Hai khối phản hồi đối kháng phía dưới — gói chữ gọn gàng nằm trọn trong hộp
    draw_box(
        ax,
        3.10,
        0.18,
        5.90,
        1.15,
        "Encoder-Interface Probes (AQSM, Enc. BCE, Controls)",
        r"$\nabla_X \mathcal{L}(L^{\mathrm{enc}})$ targets top-$K$ logits without decoder backprop,"
        + "\n"
        + r"yet necessarily perturbs shared multi-scale memory $\mathbf{M}$",
        facecolor="#fff1f2",
        edgecolor="#e11d48",
        title_color="#9f1239",
        title_size=7.6,
        sub_size=6.8,
        lw=1.5,
    )
    draw_box(
        ax,
        9.75,
        0.18,
        5.45,
        1.15,
        "Decoder & End-to-End Attacks (TOG, DAG, E2E-PGD)",
        r"Backpropagate from decoder or Hungarian matching losses"
        + "\n"
        + r"into both routed query priors $Q$ and encoder memory $\mathbf{M}$",
        facecolor="#f5f3ff",
        edgecolor="#7c3aed",
        title_color="#5b21b6",
        title_size=7.6,
        sub_size=6.8,
        lw=1.4,
    )

    # Mũi tên phản hồi gradient gọn gàng, không cắt ngang chữ
    draw_arrow(ax, 8.15, y_main - 0.08, 8.15, 1.40, color="#e11d48", lw=1.6, ls="--")
    ax.plot([3.02, 1.12], [0.76, 0.76], color="#e11d48", lw=1.8, ls="--", zorder=5)
    draw_arrow(ax, 1.12, 0.76, 1.12, y_main - 0.08, color="#e11d48", lw=1.8, ls="--")
    ax.text(
        2.05,
        1.16,
        r"$\ell_\infty$ PGD update" + "\n" + r"$\mathrm{sign}(\nabla_X \mathcal{L})$",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#be123c",
    )

    draw_arrow(ax, 14.04, y_main - 0.08, 14.04, 1.40, color="#7c3aed", lw=1.5, ls=":")
    draw_arrow(ax, 9.67, 0.76, 9.08, 0.76, color="#7c3aed", lw=1.4, ls=":")

    fig_dir = Path("g:/Edge_Sec/paper_1_aqsm_mechanism/fig")
    pdf_path = fig_dir / "fig1_system_architecture.pdf"
    png_path = fig_dir / "fig1_system_architecture.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.06, dpi=220)
    plt.close(fig)

    for dst in [
        Path("g:/Edge_Sec/assets/images/fig1_system_architecture.png"),
        Path("g:/Edge_Sec/docs/assets/images/fig1_system_architecture.png"),
    ]:
        dst.write_bytes(png_path.read_bytes())
    print(f"Rebuilt clean vector Figure 1: {pdf_path} ({pdf_path.stat().st_size:,} B) & {png_path} ({png_path.stat().st_size:,} B)")


if __name__ == "__main__":
    build_figure()
