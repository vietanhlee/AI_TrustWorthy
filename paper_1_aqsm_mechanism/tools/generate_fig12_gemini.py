#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Công cụ sinh hình minh họa khoa học chuẩn tạp chí Q1 / hội nghị A* (CVPR, NeurIPS, Elsevier EAAI)
cho Figure 1 (Kiến trúc suy luận RT-DETR & Probe giao diện Encoder AQSM) và
Figure 2 (Phân loại bề mặt nhiễu đối kháng qua 3 thế hệ bộ phát hiện đối tượng)
sử dụng Google GenAI SDK hiện hành (`google-genai`, Interactions API với `gemini-3-pro-image`
và cơ chế dự phòng / chỉnh sửa hội thoại với `gemini-nano-banana-2.1`).

Tuân thủ nghiêm ngặt:
- Dùng `from google import genai` và `client.interactions.create(...)`.
- Đảm bảo 100% tính chính xác học thuật, ký hiệu toán học và thuật ngữ khớp tuyệt đối với `main.tex`.
- Tự động cắt viền trắng dư thừa một cách cân đối và xuất đồng thời `.png` độ phân giải cao (2K)
  cùng `.pdf` chuẩn in ấn 300 DPI để nhúng trực tiếp vào LaTeX.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from PIL import Image, ImageChops

# Đường dẫn thư mục gốc của bài báo số 1 và thư mục lưu hình ảnh
PAPER_DIR: Path = Path(__file__).resolve().parent.parent
FIG_DIR: Path = PAPER_DIR / "fig"
METADATA_PATH: Path = FIG_DIR / "gemini_fig12_metadata.json"

# Mô hình ưu tiên cho sơ đồ kiến trúc khoa học độ nét chữ cao (Nano Banana Pro)
PRIMARY_IMAGE_MODEL: str = "gemini-3-pro-image"
FALLBACK_IMAGE_MODEL: str = "gemini-nano-banana-2.1"


# ==============================================================================
# ĐỊNH NGHĨA PROMPT CHUẨN HỌC THUẬT Q1 / A* CHO FIGURE 1 VÀ FIGURE 2
# ==============================================================================

FIG1_PROMPT: str = """Create a publication-grade scientific system architecture diagram in the clean flat-vector schematic style of top computer vision papers (CVPR, NeurIPS, Elsevier Q1 journal).

GLOBAL VISUAL RULES:
- Pure solid white background (#FFFFFF) with generous clean margins.
- Crisp 2D flat vector boxes with subtle pastel fills, thin dark-slate borders, rounded 8px corners, and orthogonal directional arrows.
- NO outer figure title or "Figure 1:" caption text at the top or bottom. NO watermarks, NO 3D sci-fi glow, NO dark background, NO cluttered decorations.
- Every text label must be rendered in crisp, legible, high-contrast dark sans-serif typography with 100% exact spelling.

LEFT-TO-RIGHT ARCHITECTURE LAYOUT (RT-DETR Inference & Encoder-Interface Probe):

1. [Far Left] Input Block (soft slate card):
   - Header: "Perturbed Input"
   - Sub-label: "X + δ  (640 × 640)"
   - Badge: "||δ||∞ ≤ 16/255"
   - Inside: a clean miniature autonomous-driving street scene thumbnail (cars and pedestrians) plus a subtle adversarial perturbation pattern "+ δ".

2. [Arrow ->] Stage 1 Block (soft blue card):
   - Header: "CNN Backbone"
   - Sub-label: "ResNet-18VD / ResNet-50VD"
   - Output badge: "Multi-Scale Features {C3, C4, C5}"

3. [Arrow ->] Stage 2 Block (soft teal card):
   - Header: "Multi-Scale Hybrid Encoder"
   - Sub-label: "AIFI + CCFF Fusion"
   - Visual icon of 3 stacked feature grids inside a sub-box titled:
     "Shared Memory M = {S3, S4, S5}"
   - Dimension badge: "80×80 + 40×40 + 20×20 = 8,400 Tokens"

4. [Two Coupled Horizontal Branches Splitting Rightward from Shared Memory M]:
   - UPPER BRANCH (soft indigo card):
     * Header: "Dynamic Top-K Query Selection"
     * Formula badge: "argTopK (8,400 → 300)"
     * Sub-label: "300 Content Queries + Initial Reference Boxes"
   - LOWER BRANCH (clean horizontal skip highway arrow in teal):
     * Label on arrow: "Shared Memory M (Cross-Attention Keys & Values)"

5. [Highlighted Diagnostic Probe Callout Box Above/Connected to Dynamic Top-K Query Selection] (warm amber/coral dashed border, soft cream fill #FFFBEB):
   - Header: "AQSM Label-Free Encoder Probe"
   - Bullet 1: "L_AQSM = L_suppr + λ_rank L_rank + λ_elev L_elev"
   - Bullet 2: "Top-15 Clean-Score Proxy (C_real, No GT Labels)"
   - Red/amber dashed backward gradient arrow pointing back into Shared Memory M and Input δ labeled:
     "Coupled Gradient Flow into M"

6. [Both Upper Selected Queries and Lower Shared Memory M Arrows Converge Into ->] Stage 3 Block (soft blue card):
   - Header: "Deformable Decoder"
   - Sub-label: "Fixed Pool: N_q = 300 Queries"
   - Detail badge: "3 Layers (R18VD) / 6 Layers (R50VD)"

7. [Arrow -> Far Right] Output Block (soft slate card):
   - Header: "NMS-Free Set Predictions"
   - Sub-label: "Class Scores & Bounding Boxes"
   - Inside: two small side-by-side street-scene thumbnails: top mini-thumbnail labeled "Clean (Accurate Boxes)" with green bounding boxes on cars, bottom mini-thumbnail labeled "Perturbed (Misrouted / Suppressed)" with dashed red boxes.
"""


FIG2_PROMPT: str = """Create a publication-grade three-column comparative architectural diagram in the clean flat-vector style of top computer vision papers (CVPR, NeurIPS, Elsevier Q1 journal).

GLOBAL VISUAL RULES:
- Pure solid white background (#FFFFFF), clean balanced spacing across three equal-width vertical panel cards arranged side-by-side: Panel (a), Panel (b), and Panel (c).
- Crisp 2D flat vector flowcharts inside each column (top-to-bottom data flow with vertical arrows), subtle pastel fills, thin slate borders, rounded corners, and crisp dark sans-serif text.
- NO outer "Figure 2:" caption text, NO watermarks, NO 3D clutter, NO typos. Every word must be spelled with 100% precision.

COLUMN (a) [Left Card — light slate container]:
- Column Title: "(a) Dense CNN Detectors"
- Subtitle: "RetinaNet / YOLO Paradigm"
- Top-to-bottom blocks connected by clean downward arrows:
  1. Box (soft blue): "CNN Backbone + FPN"
  2. Highlighted Box (warm amber border & soft amber fill #FFFBEB):
     "Dense Anchor Grid (Scores & Boxes)"
     with small dark-amber pill badge: "Tier A: Dense Proposal Surface"
  3. Box (soft slate): "Thresholding & NMS Post-Processing"
     with sub-label: "Uncapped Candidate Filtering"
  4. Bottom Box (soft green-gray): "Filtered Final Detections"

COLUMN (b) [Center Card — light slate container]:
- Column Title: "(b) Static-Query DETR"
- Subtitle: "Vanilla DETR Paradigm"
- Top-to-bottom blocks connected by clean downward arrows:
  1. Two side-by-side mini input boxes at top:
     Left mini-box (soft blue): "Encoder Feature Map"
     Right mini-box (soft purple): "Static Learned Queries (Fixed N_q)"
  2. Both feed into Box (soft blue): "Transformer Decoder"
  3. Highlighted Box (warm amber border & soft amber fill #FFFBEB):
     "Final Class & Box Prediction Heads"
     with small dark-amber pill badge: "Tier B: Decoder-Head Surface"
  4. Bottom Box (soft green-gray): "NMS-Free Set Predictions"

COLUMN (c) [Right Card — light teal-tinted container highlighting our study's focus]:
- Column Title: "(c) Dynamic-Selection RT-DETR"
- Subtitle: "Two-Stage Real-Time DETR"
- Top-to-bottom blocks connected by clean downward arrows:
  1. Box (soft teal): "Hybrid Encoder & Shared Memory M"
     with sub-label: "N_a = 8,400 Multi-Scale Tokens"
  2. Highlighted Box (coral-red/amber border & soft warm fill #FEF2F2):
     "Dynamic Top-K Selection (8,400 → 300)"
     with sub-label: "Content Queries + Initial Ref. Boxes"
     and bold pill badge: "Tier C: AQSM Encoder Probe (Coupled with M)"
  3. Box (soft blue): "Deformable Decoder (Fixed N_q = 300)"
     - Receives downward arrow from Dynamic Top-K Selection AND a clean side bypass arrow directly from "Shared Memory M" labeled "Cross-Attention to M".
     - Includes subtle slate badge: "Decoder / E2E Baselines"
  4. Bottom Box (soft green-gray): "NMS-Free Set Predictions"
"""


def trim_white_margins(
    img: Image.Image,
    padding_px: int = 28,
    bg_threshold: int = 248,
) -> Image.Image:
    """
    Cắt gọn khoảng trắng dư thừa quanh sơ đồ nhưng vẫn giữ viền đệm đồng đều `padding_px`
    để hình hiển thị cân đối, sắc nét trong khung LaTeX.
    """
    rgb_img = img.convert("RGB")
    # Tạo ảnh nền trắng để tìm vùng chứa nội dung khác trắng
    white_bg = Image.new("RGB", rgb_img.size, (255, 255, 255))
    diff = ImageChops.difference(rgb_img, white_bg).convert("L")
    # Ngưỡng hóa nhẹ để bỏ qua nhiễu nén cực nhỏ sát màu trắng (255 - 248 = 7)
    mask = diff.point(lambda p: 255 if p > (255 - bg_threshold) else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return rgb_img

    left, upper, right, lower = bbox
    width, height = rgb_img.size
    crop_box = (
        max(0, left - padding_px),
        max(0, upper - padding_px),
        min(width, right + padding_px),
        min(height, lower + padding_px),
    )
    cropped = rgb_img.crop(crop_box)

    # Đặt trên nền trắng tinh khiết với padding mỏng nếu chạm sát biên gốc
    canvas = Image.new(
        "RGB",
        (cropped.width + 2 * padding_px, cropped.height + 2 * padding_px),
        (255, 255, 255),
    )
    canvas.paste(cropped, (padding_px, padding_px))
    return canvas


def extract_image_bytes_from_interaction(interaction: Any) -> Optional[bytes]:
    """
    Trích xuất dữ liệu ảnh nhị phân từ đối tượng trả về của `client.interactions.create`.
    Hỗ trợ cả thuộc tính tiện ích `output_image` lẫn duyệt qua `outputs`.
    """
    output_img = getattr(interaction, "output_image", None)
    if output_img is not None and getattr(output_img, "data", None):
        raw_data = output_img.data
        if isinstance(raw_data, bytes):
            return raw_data
        return base64.b64decode(raw_data)

    outputs = getattr(interaction, "outputs", None) or []
    for item in reversed(outputs):
        item_type = getattr(item, "type", None) or (
            item.get("type") if isinstance(item, dict) else None
        )
        if item_type == "image":
            raw_data = getattr(item, "data", None) or (
                item.get("data") if isinstance(item, dict) else None
            )
            if raw_data:
                if isinstance(raw_data, bytes):
                    return raw_data
                return base64.b64decode(raw_data)
    return None


def save_png_and_pdf(
    image_bytes: bytes,
    out_stem: Path,
    trim_margins: bool = True,
    dpi: float = 300.0,
) -> Tuple[Path, Path, Tuple[int, int]]:
    """
    Lưu ảnh gốc dưới dạng PNG độ phân giải cao và bản PDF 300 DPI chuẩn in ấn cho pdflatex.
    """
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    raw_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    final_img = trim_white_margins(raw_img, padding_px=24) if trim_margins else raw_img

    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")

    final_img.save(png_path, format="PNG", dpi=(dpi, dpi), optimize=True)
    final_img.save(pdf_path, format="PDF", resolution=dpi)
    return png_path, pdf_path, final_img.size


def load_metadata() -> Dict[str, Any]:
    """Đọc tệp lưu trữ lịch sử interaction_id phục vụ chỉnh sửa nhiều bước."""
    if METADATA_PATH.exists():
        try:
            return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_metadata(meta: Dict[str, Any]) -> None:
    """Ghi lịch sử interaction_id và thông số mô hình ra tệp JSON."""
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def generate_or_edit_figure(
    client: genai.Client,
    fig_key: str,
    prompt: str,
    out_stem: Path,
    model_name: str = PRIMARY_IMAGE_MODEL,
    aspect_ratio: str = "16:9",
    image_size: str = "2K",
    reference_image_path: Optional[Path] = None,
    previous_interaction_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Gọi Gemini Interactions API để sinh mới hoặc tinh chỉnh hình minh họa khoa học.
    Tự động thử lại với mô hình dự phòng `gemini-nano-banana-2.1` nếu mô hình chính gặp giới hạn.
    """
    models_to_try: List[str] = [model_name]
    if model_name != FALLBACK_IMAGE_MODEL:
        models_to_try.append(FALLBACK_IMAGE_MODEL)

    # Xây dựng payload đầu vào (text thuần hoặc kết hợp text + ảnh gốc cần chỉnh sửa)
    if reference_image_path is not None and reference_image_path.exists():
        ref_bytes = reference_image_path.read_bytes()
        input_payload: Any = [
            {"type": "text", "text": prompt},
            {
                "type": "image",
                "data": base64.b64encode(ref_bytes).decode("utf-8"),
                "mime_type": "image/png",
            },
        ]
    else:
        input_payload = prompt

    last_error: Optional[Exception] = None
    for candidate_model in models_to_try:
        try:
            print(
                f"[{fig_key}] Đang gọi Gemini Interactions API với model='{candidate_model}', "
                f"aspect_ratio='{aspect_ratio}', image_size='{image_size}'...",
                flush=True,
            )
            request_kwargs: Dict[str, Any] = {
                "model": candidate_model,
                "input": input_payload,
                "response_format": {
                    "type": "image",
                    "mime_type": "image/jpeg",
                    "aspect_ratio": aspect_ratio,
                    "image_size": image_size,
                },
                "timeout": 120.0,
            }
            if previous_interaction_id and reference_image_path is None:
                request_kwargs["previous_interaction_id"] = previous_interaction_id

            interaction = client.interactions.create(**request_kwargs)
            image_bytes = extract_image_bytes_from_interaction(interaction)
            if not image_bytes:
                raise RuntimeError(
                    f"Phản hồi từ model '{candidate_model}' không chứa dữ liệu hình ảnh."
                )

            png_path, pdf_path, dimensions = save_png_and_pdf(
                image_bytes=image_bytes,
                out_stem=out_stem,
                trim_margins=True,
                dpi=300.0,
            )
            interaction_id = getattr(interaction, "id", None)
            print(
                f"[{fig_key}] Hoàn tất! Kích thước={dimensions[0]}x{dimensions[1]} px | "
                f"PNG={png_path.name} | PDF={pdf_path.name} | interaction_id={interaction_id}",
                flush=True,
            )
            return {
                "figure": fig_key,
                "model_used": candidate_model,
                "aspect_ratio": aspect_ratio,
                "image_size": image_size,
                "dimensions_px": list(dimensions),
                "png_path": str(png_path),
                "pdf_path": str(pdf_path),
                "interaction_id": interaction_id,
            }
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(
                f"[{fig_key}] Cảnh báo khi gọi model '{candidate_model}': {exc}",
                file=sys.stderr,
            )
            # Nếu response_format nâng cao chưa được chấp nhận ở một biến thể endpoint,
            # thử gọi cấu hình tối giản đúng chuẩn tài liệu Interactions API
            try:
                print(
                    f"[{fig_key}] Thử lại model '{candidate_model}' với cấu hình tương thích chuẩn..."
                )
                fallback_kwargs: Dict[str, Any] = {
                    "model": candidate_model,
                    "input": input_payload,
                }
                interaction = client.interactions.create(**fallback_kwargs)
                image_bytes = extract_image_bytes_from_interaction(interaction)
                if image_bytes:
                    png_path, pdf_path, dimensions = save_png_and_pdf(
                        image_bytes=image_bytes,
                        out_stem=out_stem,
                        trim_margins=True,
                        dpi=300.0,
                    )
                    interaction_id = getattr(interaction, "id", None)
                    print(
                        f"[{fig_key}] Hoàn tất (chế độ tương thích)! Kích thước={dimensions[0]}x{dimensions[1]} px"
                    )
                    return {
                        "figure": fig_key,
                        "model_used": candidate_model,
                        "aspect_ratio": aspect_ratio,
                        "image_size": "default",
                        "dimensions_px": list(dimensions),
                        "png_path": str(png_path),
                        "pdf_path": str(pdf_path),
                        "interaction_id": interaction_id,
                    }
            except Exception as inner_exc:  # noqa: BLE001
                last_error = inner_exc
                print(
                    f"[{fig_key}] Lỗi ở chế độ tương thích trên '{candidate_model}': {inner_exc}",
                    file=sys.stderr,
                )

    raise RuntimeError(
        f"Không thể tạo hình '{fig_key}' sau khi thử các mô hình {models_to_try}. Lỗi cuối: {last_error}"
    )


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh phục vụ tạo mới hoặc tinh chỉnh từng hình."""
    parser = argparse.ArgumentParser(
        description="Sinh Figure 1 và Figure 2 chuẩn Q1/A* bằng Gemini Interactions API."
    )
    parser.add_argument(
        "--target",
        choices=["all", "fig1", "fig2"],
        default="all",
        help="Chọn hình cần sinh: 'fig1', 'fig2' hoặc 'all' (mặc định: all).",
    )
    parser.add_argument(
        "--model",
        default=PRIMARY_IMAGE_MODEL,
        help=f"Tên mô hình Gemini Image (mặc định: {PRIMARY_IMAGE_MODEL}).",
    )
    parser.add_argument(
        "--aspect-ratio",
        default="16:9",
        help="Tỷ lệ khung hình mong muốn (mặc định: 16:9).",
    )
    parser.add_argument(
        "--image-size",
        default="2K",
        help="Độ phân giải ảnh đầu ra: 1K, 2K, 4K (mặc định: 2K).",
    )
    parser.add_argument(
        "--edit-prompt",
        default=None,
        help="Câu lệnh chỉnh sửa tinh vi trên ảnh hiện có (dùng kèm --target fig1 hoặc fig2).",
    )
    parser.add_argument(
        "--convert-raw",
        default=None,
        help="Đường dẫn tệp ảnh thô (.png/.jpg) cần cắt viền chuẩn và xuất ra cặp .png + .pdf 300 DPI.",
    )
    return parser.parse_args()


def main() -> int:
    """Hàm điều phối chính."""
    args = parse_args()

    # Chế độ hậu kỳ trực tiếp từ ảnh sinh sẵn sang PNG + PDF chuẩn in ấn 300 DPI
    if args.convert_raw:
        if args.target not in ("fig1", "fig2"):
            print(
                "Lỗi: Khi dùng --convert-raw, vui lòng chỉ định --target fig1 hoặc --target fig2.",
                file=sys.stderr,
            )
            return 1
        raw_path = Path(args.convert_raw).resolve()
        if not raw_path.exists():
            print(f"Lỗi: Không tìm thấy tệp ảnh '{raw_path}'.", file=sys.stderr)
            return 1
        out_stem = (
            FIG_DIR / "fig1_system_architecture"
            if args.target == "fig1"
            else FIG_DIR / "fig2_threat_taxonomy"
        )
        png_path, pdf_path, dims = save_png_and_pdf(
            image_bytes=raw_path.read_bytes(),
            out_stem=out_stem,
            trim_margins=True,
            dpi=300.0,
        )
        print(
            f"[{args.target}] Đã chuẩn hóa viền và xuất bản 300 DPI: "
            f"{dims[0]}x{dims[1]} px -> {png_path.name}, {pdf_path.name}"
        )
        return 0

    if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
        print(
            "Lỗi: Biến môi trường GEMINI_API_KEY chưa được thiết lập.",
            file=sys.stderr,
        )
        return 1

    # Thiết lập attempts=2 để tránh treo vô hạn khi khóa API thuộc gói Free Tier (limit: 0 cho tạo ảnh)
    client = genai.Client(http_options={"retry_options": {"attempts": 2}})
    metadata = load_metadata()

    targets: List[Tuple[str, str, Path]] = []
    if args.target in ("all", "fig1"):
        targets.append(("fig1", FIG1_PROMPT, FIG_DIR / "fig1_system_architecture"))
    if args.target in ("all", "fig2"):
        targets.append(("fig2", FIG2_PROMPT, FIG_DIR / "fig2_threat_taxonomy"))

    if args.edit_prompt and args.target == "all":
        print(
            "Lỗi: Khi dùng --edit-prompt, vui lòng chỉ định cụ thể --target fig1 hoặc --target fig2.",
            file=sys.stderr,
        )
        return 1

    for fig_key, default_prompt, out_stem in targets:
        if args.edit_prompt:
            existing_png = out_stem.with_suffix(".png")
            prev_id = metadata.get(fig_key, {}).get("interaction_id")
            result = generate_or_edit_figure(
                client=client,
                fig_key=fig_key,
                prompt=args.edit_prompt,
                out_stem=out_stem,
                model_name=args.model,
                aspect_ratio=args.aspect_ratio,
                image_size=args.image_size,
                reference_image_path=existing_png if existing_png.exists() else None,
                previous_interaction_id=prev_id,
            )
        else:
            result = generate_or_edit_figure(
                client=client,
                fig_key=fig_key,
                prompt=default_prompt,
                out_stem=out_stem,
                model_name=args.model,
                aspect_ratio=args.aspect_ratio,
                image_size=args.image_size,
            )
        latest_meta = load_metadata()
        latest_meta[fig_key] = result
        save_metadata(latest_meta)

    print("Hoàn thành xuất bản hình minh họa chuẩn Q1/A*!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
