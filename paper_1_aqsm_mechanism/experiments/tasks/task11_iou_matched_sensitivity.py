# -*- coding: utf-8 -*-
"""
Task 11: IoU-Drop-Matched Center-Only vs Scale-Only Sensitivity Sweep (Paper 1 - RT-DETR)
Giải quyết trực tiếp góp ý phản biện (Vấn đề 5): so sánh độ nhạy kênh dịch tâm (cx, cy)
và kênh đổi kích thước (w, h) của Deformable Decoder dưới bộ nhớ sạch đóng băng (M_clean, Q_clean)
trên CÙNG MỘT THƯỚC ĐO HÌNH HỌC CHUNG: mức giảm IoU của hộp tham chiếu
Delta_IoU_ref = 1 - IoU(b_perturbed, b_clean) in {0.10, 0.20, 0.30, 0.40, 0.50}
trên toàn bộ N=4,500 ảnh COCO val2017 cho cả RT-DETR-R18VD và RT-DETR-R50VD.
"""

import argparse
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_1_aqsm_mechanism.core.coco_gt import (
    evaluate_coco_predictions,
    postprocess_rtdetr_predictions,
)
from paper_1_aqsm_mechanism.core.dataset_loader import FlexibleCOCODataset
from paper_1_aqsm_mechanism.core.detr_wrapper import RTDETRModelWrapper
from paper_1_aqsm_mechanism.core.mechanism_analyzer import (
    extract_encoder_components,
    run_decoder_from_components,
)
from paper_1_aqsm_mechanism.experiments.config import (
    RANDOM_SEED,
    get_img_size,
    resolve_model_name,
)


def _pairwise_paired_iou_cxcywh(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Tính IoU từng cặp hộp dạng [..., 4] (cx, cy, w, h)."""
    x1_min = b1[..., 0] - 0.5 * b1[..., 2]
    y1_min = b1[..., 1] - 0.5 * b1[..., 3]
    x1_max = b1[..., 0] + 0.5 * b1[..., 2]
    y1_max = b1[..., 1] + 0.5 * b1[..., 3]

    x2_min = b2[..., 0] - 0.5 * b2[..., 2]
    y2_min = b2[..., 1] - 0.5 * b2[..., 3]
    x2_max = b2[..., 0] + 0.5 * b2[..., 2]
    y2_max = b2[..., 1] + 0.5 * b2[..., 3]

    ix_min = np.maximum(x1_min, x2_min)
    iy_min = np.maximum(y1_min, y2_min)
    ix_max = np.minimum(x1_max, x2_max)
    iy_max = np.minimum(y1_max, y2_max)

    inter = np.maximum(0.0, ix_max - ix_min) * np.maximum(0.0, iy_max - iy_min)
    a1 = np.maximum(0.0, b1[..., 2]) * np.maximum(0.0, b1[..., 3])
    a2 = np.maximum(0.0, b2[..., 2]) * np.maximum(0.0, b2[..., 3])
    union = np.maximum(a1 + a2 - inter, 1e-12)
    return inter / union


def perturb_scale_exact_iou(
    clean_boxes: np.ndarray,
    delta_iou: float,
    rng: np.random.RandomState,
    eps_clip: float = 1e-4,
) -> np.ndarray:
    """
    Nhiễu thuần kích thước (w, h) giữ nguyên tâm (cx, cy) sao cho mỗi hộp có đúng
    IoU(b', b) = 1 - delta_iou (chọn ngẫu nhiên 50/50 giữa thu nhỏ s và phóng lớn 1/s
    khi phóng lớn không vượt biên 1.0, ngược lại dùng thu nhỏ s để bảo toàn exact IoU).
    """
    target_iou = max(1e-4, min(1.0, 1.0 - float(delta_iou)))
    s = float(np.sqrt(target_iou))
    out = clean_boxes.copy().astype(np.float64)
    w = np.clip(out[..., 2], eps_clip, 1.0 - eps_clip)
    h = np.clip(out[..., 3], eps_clip, 1.0 - eps_clip)

    grow_choice = rng.rand(*w.shape) < 0.5
    can_grow = (w / s <= 1.0 - eps_clip) & (h / s <= 1.0 - eps_clip)
    use_grow = grow_choice & can_grow

    factor = np.where(use_grow, 1.0 / s, s)
    out[..., 2] = np.clip(w * factor, eps_clip, 1.0 - eps_clip)
    out[..., 3] = np.clip(h * factor, eps_clip, 1.0 - eps_clip)
    return out


def perturb_center_exact_iou(
    clean_boxes: np.ndarray,
    delta_iou: float,
    rng: np.random.RandomState,
    eps_clip: float = 1e-4,
) -> np.ndarray:
    """
    Nhiễu thuần tâm (cx, cy) giữ nguyên kích thước (w, h) theo hướng ngẫu nhiên theta ~ U[0, 2pi)
    với nghiệm đóng bậc 2 cho bước dịch t sao cho mỗi hộp đạt chính xác IoU(b', b) = 1 - delta_iou.
    Nếu dịch chuyển vượt biên [eps_clip, 1-eps_clip], lật dấu thành phần tương ứng (bảo toàn |cos|, |sin| và IoU).
    """
    target_iou = max(1e-4, min(1.0, 1.0 - float(delta_iou)))
    # (1 - a*t)(1 - b*t) = A* = 2*IoU* / (1 + IoU*) => a*b*t^2 - (a+b)*t + (1 - A*) = 0
    a_star = (2.0 * target_iou) / (1.0 + target_iou)
    c_val = 1.0 - a_star

    out = clean_boxes.copy().astype(np.float64)
    cx = out[..., 0]
    cy = out[..., 1]
    w = np.clip(out[..., 2], eps_clip, 1.0 - eps_clip)
    h = np.clip(out[..., 3], eps_clip, 1.0 - eps_clip)

    thetas = rng.uniform(0.0, 2.0 * np.pi, size=cx.shape)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    a = np.abs(cos_t)
    b = np.abs(sin_t)

    ab = a * b
    apb = a + b
    disc = np.maximum(0.0, apb * apb - 4.0 * ab * c_val)
    t_quad = np.where(ab > 1e-8, (apb - np.sqrt(disc)) / np.maximum(2.0 * ab, 1e-12), c_val / np.maximum(apb, 1e-12))

    dx = t_quad * w * cos_t
    dy = t_quad * h * sin_t

    # Lật dấu trục nếu vượt biên ảnh để bảo toàn đúng độ lớn |dx|, |dy| (giữ nguyên exact IoU)
    bad_x = (cx + dx < eps_clip) | (cx + dx > 1.0 - eps_clip)
    dx = np.where(bad_x, -dx, dx)
    bad_y = (cy + dy < eps_clip) | (cy + dy > 1.0 - eps_clip)
    dy = np.where(bad_y, -dy, dy)

    out[..., 0] = np.clip(cx + dx, eps_clip, 1.0 - eps_clip)
    out[..., 1] = np.clip(cy + dy, eps_clip, 1.0 - eps_clip)
    return out


def run_iou_matched_sweep(
    model_key: str,
    folder_image: str,
    annotations_file: str,
    n_samples: int = 4500,
    batch_size: int = 24,
    output_dir: Path = Path("outputs/summary_json"),
) -> Dict[str, Any]:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    chosen_model = resolve_model_name(model_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== [Task 11 IoU-Matched Center vs Scale Sweep] Model: {chosen_model} | N={n_samples} | Device: {device} ===")

    wrapper = RTDETRModelWrapper(pretrained_model_name=chosen_model, device=device)
    wrapper.eval()
    model = wrapper.model
    is_sigmoid = bool(getattr(wrapper, "is_sigmoid", True))
    pp_mode = "hf_multilabel" if is_sigmoid else "detr_softmax"

    dataset = FlexibleCOCODataset(
        folder_image=folder_image,
        annotations_file=annotations_file,
        img_size=get_img_size(),
        id2label=wrapper.model.config.id2label,
        lazy_tensors=True,
        device=device,
        max_samples=n_samples,
    )
    clean_imgs = dataset.tensors
    gt_list = dataset.gt_list

    delta_ious = [0.10, 0.20, 0.30, 0.40, 0.50]
    branches: List[str] = ["clean"]
    for d in delta_ious:
        tag = f"{int(round(d * 100)):02d}"
        branches.append(f"center_diou_{tag}")
        branches.append(f"scale_diou_{tag}")

    preds_by_branch: Dict[str, List[Dict[str, np.ndarray]]] = {b: [] for b in branches}
    realized_diou_acc: Dict[str, List[float]] = {b: [] for b in branches if b != "clean"}
    realized_l2_acc: Dict[str, List[float]] = {b: [] for b in branches if b != "clean"}

    rng_center = np.random.RandomState(RANDOM_SEED)
    rng_scale = np.random.RandomState(RANDOM_SEED + 1000)
    t_start = time.time()

    with torch.no_grad():
        for start in tqdm(range(0, n_samples, batch_size), desc=f"Task 11 ({model_key})"):
            end = min(n_samples, start + batch_size)
            c_sub = clean_imgs[start:end]
            if hasattr(c_sub, "to"):
                c_sub = c_sub.to(device)

            c_comp = extract_encoder_components(model, c_sub)
            frozen_target = c_comp["target"]
            frozen_source = c_comp["source_flatten"]
            clean_ref_logits = c_comp["init_reference_points"]
            c_ref_np = torch.sigmoid(clean_ref_logits).detach().cpu().numpy()

            # 1. Clean reference pass
            dec_clean = run_decoder_from_components(
                model=model,
                target=frozen_target,
                source_flatten=frozen_source,
                init_reference_points=clean_ref_logits,
                spatial_shapes=c_comp["spatial_shapes"],
                spatial_shapes_list=c_comp["spatial_shapes_list"],
                level_start_index=c_comp["level_start_index"],
            )
            preds_by_branch["clean"].extend(
                postprocess_rtdetr_predictions(dec_clean["logits"], dec_clean["pred_boxes"], mode=pp_mode, max_dets=100)
            )

            # 2. Matched IoU-drop center-only vs scale-only passes
            for d in delta_ious:
                tag = f"{int(round(d * 100)):02d}"
                for mode_name, fn, rng_obj in [
                    (f"center_diou_{tag}", perturb_center_exact_iou, rng_center),
                    (f"scale_diou_{tag}", perturb_scale_exact_iou, rng_scale),
                ]:
                    pert_np = fn(c_ref_np, d, rng_obj)
                    ious_real = _pairwise_paired_iou_cxcywh(c_ref_np, pert_np)
                    realized_diou_acc[mode_name].append(float(np.mean(1.0 - ious_real)))
                    l2_real = np.mean(np.sqrt(np.sum((pert_np - c_ref_np) ** 2, axis=-1)))
                    realized_l2_acc[mode_name].append(float(l2_real))

                    pert_safe = np.clip(pert_np, 1e-5, 1.0 - 1e-5)
                    pert_logits = torch.from_numpy(np.log(pert_safe / (1.0 - pert_safe))).to(device).float()
                    dec_p = run_decoder_from_components(
                        model=model,
                        target=frozen_target,
                        source_flatten=frozen_source,
                        init_reference_points=pert_logits,
                        spatial_shapes=c_comp["spatial_shapes"],
                        spatial_shapes_list=c_comp["spatial_shapes_list"],
                        level_start_index=c_comp["level_start_index"],
                    )
                    preds_by_branch[mode_name].extend(
                        postprocess_rtdetr_predictions(dec_p["logits"], dec_p["pred_boxes"], mode=pp_mode, max_dets=100)
                    )

    print(f">>> Forward passes done in {time.time() - t_start:.1f}s. Evaluating COCO mAP across {len(branches)} branches...")

    def _eval_branch(bname: str) -> Tuple[str, Dict[str, Any]]:
        m = evaluate_coco_predictions(preds_by_branch[bname], gt_list)
        return bname, m

    with ThreadPoolExecutor(max_workers=min(len(branches), 12)) as pool:
        eval_res = dict(pool.map(_eval_branch, branches))

    clean_map50 = float(eval_res["clean"]["mAP@50"])
    clean_map95 = float(eval_res["clean"]["mAP@50:95"])
    print(f"Clean Baseline: mAP@50={clean_map50:.2f}% | mAP@50:95={clean_map95:.2f}%")

    sweep_table: List[Dict[str, Any]] = []
    for d in delta_ious:
        tag = f"{int(round(d * 100)):02d}"
        c_key = f"center_diou_{tag}"
        s_key = f"scale_diou_{tag}"
        c_m50 = float(eval_res[c_key]["mAP@50"])
        s_m50 = float(eval_res[s_key]["mAP@50"])
        c_m95 = float(eval_res[c_key]["mAP@50:95"])
        s_m95 = float(eval_res[s_key]["mAP@50:95"])
        row = {
            "target_delta_iou": round(d, 2),
            "center_only": {
                "mAP@50": round(c_m50, 2),
                "mAP@50:95": round(c_m95, 2),
                "retention_pct": round(100.0 * c_m50 / max(clean_map50, 1e-6), 2),
                "realized_delta_iou": round(float(np.mean(realized_diou_acc[c_key])), 4),
                "realized_4d_l2": round(float(np.mean(realized_l2_acc[c_key])), 4),
            },
            "scale_only": {
                "mAP@50": round(s_m50, 2),
                "mAP@50:95": round(s_m95, 2),
                "retention_pct": round(100.0 * s_m50 / max(clean_map50, 1e-6), 2),
                "realized_delta_iou": round(float(np.mean(realized_diou_acc[s_key])), 4),
                "realized_4d_l2": round(float(np.mean(realized_l2_acc[s_key])), 4),
            },
            "gap_scale_minus_center_pp": round(s_m50 - c_m50, 2),
        }
        sweep_table.append(row)
        print(
            f"  dIoU={d:.2f} | Center: {c_m50:5.2f}% ({row['center_only']['retention_pct']:5.1f}%, real_dIoU={row['center_only']['realized_delta_iou']:.4f}) "
            f"vs Scale: {s_m50:5.2f}% ({row['scale_only']['retention_pct']:5.1f}%, real_dIoU={row['scale_only']['realized_delta_iou']:.4f}) "
            f"| Gap(Scale-Center)={s_m50 - c_m50:+.2f} pp"
        )

    summary = {
        "experiment": "Task 11: Exact IoU-Drop-Matched Center-Only vs Scale-Only Sensitivity Sweep",
        "model": chosen_model,
        "n_samples": n_samples,
        "clean_baseline": {"mAP@50": round(clean_map50, 2), "mAP@50:95": round(clean_map95, 2)},
        "iou_matched_sweep": sweep_table,
        "elapsed_total_sec": round(time.time() - t_start, 1),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"iou_matched_sensitivity_{model_key.lower()}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved {out_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 11 IoU-Matched Center vs Scale Sensitivity Sweep")
    parser.add_argument("--model", type=str, default="r18", choices=["r18", "r50"])
    parser.add_argument("--folder_image", type=str, required=True)
    parser.add_argument("--annotations", type=str, required=True)
    parser.add_argument("--n_samples", type=int, default=4500)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--output_dir", type=str, default="outputs/summary_json")
    args = parser.parse_args()
    run_iou_matched_sweep(
        model_key=args.model,
        folder_image=args.folder_image,
        annotations_file=args.annotations,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
