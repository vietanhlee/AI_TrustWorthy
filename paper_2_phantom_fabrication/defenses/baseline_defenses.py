# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.defenses.baseline_defenses
Mục đích: Cài đặt và đánh giá công bằng toàn diện các cơ chế phòng thủ cho Paper 2 (Table 4):
  1. No Defense (Raw RT-DETR Model)
  2. Standard Post-hoc NMS (IoU = 0.50)
  3. DIoU-NMS (Distance-IoU NMS, IoU = 0.50)
  4. Soft-NMS (Gaussian Decay, sigma = 0.50)
  5. Containment-NMS (Intersection-over-Min-Area, IoMin = 0.50)
  6. Threshold Elevation (Confidence Threshold tau = 0.50)
  7. Spatial Clustering DBSCAN (eps = 0.15)
  8. Proposed SQD-Filter (Center-Distance Threshold d = 0.15)
  9. Input Pre-Processing Defenses (JPEG Compression, Gaussian Blur, Median Filter, Bit-Depth Reduction)

Chuẩn hóa khoa học về đo đạc độ trễ (Fair Timing Protocol):
  - MỌI phương pháp đều dùng CHUNG 1 bộ giải mã (`decode_mode="per_query_max"`) để loại bỏ sai lệch giải mã.
  - Tách bạch rõ ràng:
      * `isolated_filter_latency_ms`: Chỉ đo thời gian riêng của thuật toán lọc trên danh sách detections đã giải mã
        (trung bình trên nhiều lần lặp sau warm-up, báo cáo mean/std/median/p95).
      * `cpu_latency_ms` (end-to-end decoding + filtering): Thời gian toàn tuyến giải mã + lọc nhất quán.
  - Bổ sung `evaluate_defense_pareto_sweeps` quét ngưỡng SQD radius và Containment IoMin để xây đường biên Pareto.
"""

import io
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision.ops import nms

from paper_2_phantom_fabrication.core.coco_gt import (
    evaluate_coco_predictions,
    postprocess_rtdetr_predictions,
)
from paper_2_phantom_fabrication.core.matcher import match_detections_against_gt
from paper_2_phantom_fabrication.defenses.sqd_filter import (
    apply_sqd_filter_on_decoded,
)


class JPEGCompressionDefense(nn.Module):
    """Phòng thủ tiền xử lý ảnh bằng nén JPEG chuẩn hóa không suy giảm không gian màu."""

    def __init__(self, quality: int = 75):
        super().__init__()
        self.quality = int(quality)

    def forward(self, img_tensor: torch.Tensor) -> torch.Tensor:
        device = img_tensor.device
        is_batched = img_tensor.ndim == 4
        if not is_batched:
            img_tensor = img_tensor.unsqueeze(0)

        out_list = []
        for i in range(img_tensor.shape[0]):
            t_cpu = img_tensor[i].detach().cpu().clamp(0.0, 1.0)
            pil_img = TF.to_pil_image(t_cpu)
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=self.quality)
            buf.seek(0)
            rec_img = Image.open(buf).convert("RGB")
            out_list.append(TF.to_tensor(rec_img))

        out_t = torch.stack(out_list, dim=0).to(device)
        return out_t if is_batched else out_t.squeeze(0)


class GaussianBlurDefense(nn.Module):
    """Phòng thủ tiền xử lý bằng làm mờ Gauss (Spatial Smoothing)."""

    def __init__(self, kernel_size: int = 5, sigma: float = 1.0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.sigma = float(sigma)

    def forward(self, img_tensor: torch.Tensor) -> torch.Tensor:
        return TF.gaussian_blur(img_tensor, kernel_size=[self.kernel_size, self.kernel_size], sigma=[self.sigma, self.sigma])


class MedianFilterDefense(nn.Module):
    """Phòng thủ tiền xử lý bằng bộ lọc Trung vị (Median Filter) loại nhiễu xung tần số cao."""

    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = int(kernel_size)

    def forward(self, img_tensor: torch.Tensor) -> torch.Tensor:
        from PIL import ImageFilter
        device = img_tensor.device
        is_batched = img_tensor.ndim == 4
        if not is_batched:
            img_tensor = img_tensor.unsqueeze(0)

        out_list = []
        for i in range(img_tensor.shape[0]):
            t_cpu = img_tensor[i].detach().cpu().clamp(0.0, 1.0)
            pil_img = TF.to_pil_image(t_cpu).filter(ImageFilter.MedianFilter(size=self.kernel_size))
            out_list.append(TF.to_tensor(pil_img))

        out_t = torch.stack(out_list, dim=0).to(device)
        return out_t if is_batched else out_t.squeeze(0)


class BitDepthReductionDefense(nn.Module):
    """Phòng thủ lượng tử hóa độ sâu màu (Bit-Depth Squeezing)."""

    def __init__(self, bits: int = 4):
        super().__init__()
        self.levels = float((2 ** int(bits)) - 1)

    def forward(self, img_tensor: torch.Tensor) -> torch.Tensor:
        return torch.round(img_tensor.clamp(0.0, 1.0) * self.levels) / self.levels


def diou_nms_single_image(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.50,
) -> List[int]:
    """Distance-IoU NMS: DIoU = IoU - rho^2(b, b_gt) / c^2."""
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: List[int] = []

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-12)

        ex1 = np.minimum(x1[i], x1[rest])
        ey1 = np.minimum(y1[i], y1[rest])
        ex2 = np.maximum(x2[i], x2[rest])
        ey2 = np.maximum(y2[i], y2[rest])
        c2 = np.maximum((ex2 - ex1) ** 2 + (ey2 - ey1) ** 2, 1e-12)
        rho2 = (cx[i] - cx[rest]) ** 2 + (cy[i] - cy[rest]) ** 2
        diou = iou - rho2 / c2

        order = rest[np.where(diou <= iou_thresh)[0]]
    return keep


def containment_nms_single_image(
    boxes: np.ndarray,
    scores: np.ndarray,
    iomin_thresh: float = 0.50,
) -> List[int]:
    """Containment-NMS (Intersection-over-Min-Area): IoMin(A, B) = Area(A ∩ B) / min(Area(A), Area(B))."""
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: List[int] = []

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        min_area = np.minimum(areas[i], areas[rest])
        iomin = inter / np.maximum(min_area, 1e-12)
        order = rest[np.where(iomin <= iomin_thresh)[0]]
    return keep


def soft_nms_single_image(
    boxes: np.ndarray,
    scores: np.ndarray,
    sigma: float = 0.50,
    score_thresh: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Gaussian Soft-NMS: s_j = s_j * exp(-IoU^2 / sigma)."""
    if len(boxes) == 0:
        return boxes, scores, []
    b_boxes = boxes.copy()
    b_scores = scores.copy()
    n = len(b_boxes)
    keep: List[int] = []

    for i in range(n):
        max_idx = i + int(np.argmax(b_scores[i:]))
        b_boxes[[i, max_idx]] = b_boxes[[max_idx, i]]
        b_scores[[i, max_idx]] = b_scores[[max_idx, i]]
        if b_scores[i] < score_thresh:
            continue
        keep.append(i)
        if i + 1 >= n:
            continue
        xx1 = np.maximum(b_boxes[i, 0], b_boxes[i + 1:, 0])
        yy1 = np.maximum(b_boxes[i, 1], b_boxes[i + 1:, 1])
        xx2 = np.minimum(b_boxes[i, 2], b_boxes[i + 1:, 2])
        yy2 = np.minimum(b_boxes[i, 3], b_boxes[i + 1:, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = (b_boxes[i, 2] - b_boxes[i, 0]) * (b_boxes[i, 3] - b_boxes[i, 1])
        area_rest = (b_boxes[i + 1:, 2] - b_boxes[i + 1:, 0]) * (b_boxes[i + 1:, 3] - b_boxes[i + 1:, 1])
        iou = inter / np.maximum(area_i + area_rest - inter, 1e-12)
        b_scores[i + 1:] *= np.exp(-(iou ** 2) / sigma)

    valid_mask = b_scores[keep] >= score_thresh
    final_keep = [keep[idx] for idx in np.where(valid_mask)[0]]
    return b_boxes[final_keep], b_scores[final_keep], final_keep


def apply_filter_on_decoded_detections(
    raw_detections: Sequence[Dict[str, np.ndarray]],
    defense_type: str = "raw",
    score_th: float = 0.35,
    kwargs: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, np.ndarray]]:
    """
    Áp dụng thuật toán lọc thuần túy (Isolated Filter Pass) lên danh sách detections đã giải mã.
    MỌI cơ chế phòng thủ đều đi qua cùng một điểm đầu vào này để bảo đảm công bằng tuyệt đối.
    """
    kw = kwargs or {}
    if defense_type == "raw":
        return list(raw_detections)

    if defense_type == "sqd":
        dist_th = float(kw.get("dist_thresh", 0.15))
        return apply_sqd_filter_on_decoded(raw_detections, dist_thresh=dist_th)

    if defense_type == "thresh":
        elevated_th = float(kw.get("thresh", 0.50))
        res = []
        for r in raw_detections:
            mask = r["scores"] >= elevated_th
            res.append({"boxes": r["boxes"][mask], "scores": r["scores"][mask], "labels": r["labels"][mask]})
        return res

    if defense_type == "nms":
        iou_th = float(kw.get("iou_thresh", 0.50))
        res = []
        for r in raw_detections:
            if len(r["boxes"]) <= 1:
                res.append(r)
                continue
            keep: List[int] = []
            boxes_t = torch.as_tensor(r["boxes"], dtype=torch.float32)
            scores_t = torch.as_tensor(r["scores"], dtype=torch.float32)
            for cls_id in np.unique(r["labels"]):
                idx = np.where(r["labels"] == cls_id)[0]
                k_c = nms(boxes_t[idx], scores_t[idx], iou_th).tolist()
                keep.extend(idx[k_c].tolist())
            keep.sort()
            res.append({"boxes": r["boxes"][keep], "scores": r["scores"][keep], "labels": r["labels"][keep]})
        return res

    if defense_type == "diou":
        iou_th = float(kw.get("iou_thresh", 0.50))
        res = []
        for r in raw_detections:
            if len(r["boxes"]) <= 1:
                res.append(r)
                continue
            keep = []
            for cls_id in np.unique(r["labels"]):
                idx = np.where(r["labels"] == cls_id)[0]
                k_c = diou_nms_single_image(r["boxes"][idx], r["scores"][idx], iou_thresh=iou_th)
                keep.extend(idx[k_c].tolist())
            keep.sort()
            res.append({"boxes": r["boxes"][keep], "scores": r["scores"][keep], "labels": r["labels"][keep]})
        return res

    if defense_type == "soft_nms":
        sigma = float(kw.get("sigma", 0.50))
        res = []
        for r in raw_detections:
            if len(r["boxes"]) <= 1:
                res.append(r)
                continue
            final_b, final_s, final_l = [], [], []
            for cls_id in np.unique(r["labels"]):
                idx = np.where(r["labels"] == cls_id)[0]
                sb, ss, _ = soft_nms_single_image(r["boxes"][idx], r["scores"][idx], sigma=sigma, score_thresh=score_th)
                if len(sb) > 0:
                    final_b.append(sb)
                    final_s.append(ss)
                    final_l.append(np.full(len(sb), cls_id, dtype=int))
            if final_b:
                res.append({
                    "boxes": np.concatenate(final_b, axis=0),
                    "scores": np.concatenate(final_s, axis=0),
                    "labels": np.concatenate(final_l, axis=0),
                })
            else:
                res.append({"boxes": np.zeros((0, 4)), "scores": np.zeros((0,)), "labels": np.zeros((0,), dtype=int)})
        return res

    if defense_type in ("containment", "containment_nms", "iomin", "iomin_nms"):
        iomin_th = float(kw.get("iomin_thresh", 0.50))
        res = []
        for r in raw_detections:
            if len(r["boxes"]) <= 1:
                res.append(r)
                continue
            keep = []
            for cls_id in np.unique(r["labels"]):
                idx = np.where(r["labels"] == cls_id)[0]
                k_c = containment_nms_single_image(r["boxes"][idx], r["scores"][idx], iomin_thresh=iomin_th)
                keep.extend(idx[k_c].tolist())
            keep.sort()
            res.append({"boxes": r["boxes"][keep], "scores": r["scores"][keep], "labels": r["labels"][keep]})
        return res

    if defense_type == "dbscan":
        from sklearn.cluster import DBSCAN
        eps_val = float(kw.get("eps", 0.15))
        res = []
        for r in raw_detections:
            if len(r["boxes"]) <= 1:
                res.append(r)
                continue
            centers = np.stack(
                [(r["boxes"][:, 0] + r["boxes"][:, 2]) * 0.5, (r["boxes"][:, 1] + r["boxes"][:, 3]) * 0.5],
                axis=-1,
            )
            labels = DBSCAN(eps=eps_val, min_samples=2).fit(centers).labels_
            keep = []
            for cid in np.unique(labels):
                if cid == -1:
                    keep.extend(np.where(labels == -1)[0].tolist())
                else:
                    cluster_idx = np.where(labels == cid)[0]
                    keep.append(int(cluster_idx[np.argmax(r["scores"][cluster_idx])]))
            keep.sort()
            res.append({"boxes": r["boxes"][keep], "scores": r["scores"][keep], "labels": r["labels"][keep]})
        return res

    if defense_type in ("hybrid", "hybrid_sqd_containment"):
        # Ket hop SQD-Filter (khoang cach tam) + Containment-NMS (IoMin long nhau)
        d_th = float(kw.get("dist_thresh", 0.12))
        iomin_th = float(kw.get("iomin_thresh", 0.65))
        step1 = apply_sqd_filter_on_decoded(raw_detections, dist_thresh=d_th, iou_thresh=0.50)
        res = []
        for r in step1:
            if len(r["boxes"]) <= 1:
                res.append(r)
                continue
            keep = []
            for cls_id in np.unique(r["labels"]):
                idx = np.where(r["labels"] == cls_id)[0]
                k_c = containment_nms_single_image(r["boxes"][idx], r["scores"][idx], iomin_thresh=iomin_th)
                keep.extend(idx[k_c].tolist())
            keep.sort()
            res.append({"boxes": r["boxes"][keep], "scores": r["scores"][keep], "labels": r["labels"][keep]})
        return res

    raise ValueError(f"Kiểu phòng thủ không được hỗ trợ: {defense_type}")


def profile_isolated_filter_latency(
    raw_detections: Sequence[Dict[str, np.ndarray]],
    defense_type: str,
    score_th: float = 0.35,
    kwargs: Optional[Dict[str, Any]] = None,
    num_warmup: int = 2,
    num_repeats: int = 10,
) -> Dict[str, float]:
    """
    Đo chính xác độ trễ phần lọc cô lập (Isolated Filter Overhead ms/ảnh) với warm-up + lặp lại,
    loại bỏ hoàn toàn sai số do khác biệt bộ giải mã.
    """
    n_imgs = max(len(raw_detections), 1)
    if defense_type == "raw":
        return {"mean_ms": 0.0, "std_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}

    for _ in range(max(0, num_warmup)):
        apply_filter_on_decoded_detections(raw_detections, defense_type=defense_type, score_th=score_th, kwargs=kwargs)

    per_img_runs: List[float] = []
    for _ in range(max(1, num_repeats)):
        t0 = time.perf_counter()
        apply_filter_on_decoded_detections(raw_detections, defense_type=defense_type, score_th=score_th, kwargs=kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_imgs
        per_img_runs.append(elapsed_ms)

    arr = np.asarray(per_img_runs, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95.0)),
    }


def apply_defense_to_predictions(
    logits_in: torch.Tensor,
    boxes_in: torch.Tensor,
    defense_type: str = "raw",
    score_th: float = 0.35,
    kwargs: Optional[Dict[str, Any]] = None,
    decode_mode: str = "per_query_max",
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Áp dụng giải mã thống nhất + cơ chế phòng thủ lên logits và boxes dự đoán của mô hình.
    Trả về (detections sau lọc, độ trễ toàn tuyến ms/ảnh).
    """
    t_start = time.perf_counter()
    raw = postprocess_rtdetr_predictions(logits_in, boxes_in, score_thresh=score_th, mode=decode_mode)
    res = apply_filter_on_decoded_detections(raw, defense_type=defense_type, score_th=score_th, kwargs=kwargs)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0 / max(len(logits_in), 1)
    return res, float(elapsed_ms)


def evaluate_defenses_suite(
    clean_logits: torch.Tensor,
    clean_boxes: torch.Tensor,
    eqf_logits: torch.Tensor,
    eqf_boxes: torch.Tensor,
    dqf_logits: torch.Tensor,
    dqf_boxes: torch.Tensor,
    gt_list: List[Dict[str, Any]],
    nominal_clean_active_mean: float,
    nominal_clean_map50: float,
    raw_eqf_phantoms_mean: float,
    raw_dqf_phantoms_mean: float,
    target_cls: int = 1,
    score_th: float = 0.35,
    decode_mode: str = "per_query_max",
    timing_repeats: int = 5,
) -> List[Dict[str, Any]]:
    """
    Đánh giá đối chứng toàn diện 8 cơ chế phòng thủ (Table 4) với bộ giải mã đồng nhất
    và phép đo độ trễ cô lập minh bạch (cả End-to-End Decoding+Filter lẫn Isolated Filter Overhead).
    """
    def_configs = [
        {"name": "No Defense (Raw Model)", "type": "raw", "kwargs": {}},
        {"name": "Standard NMS (IoU=0.50)", "type": "nms", "kwargs": {"iou_thresh": 0.50}},
        {"name": "DIoU-NMS (IoU=0.50)", "type": "diou", "kwargs": {"iou_thresh": 0.50}},
        {"name": "Soft-NMS (sigma=0.50)", "type": "soft_nms", "kwargs": {"sigma": 0.50}},
        {"name": "Containment-NMS (IoMin=0.50)", "type": "containment", "kwargs": {"iomin_thresh": 0.50}},
        {"name": "Threshold Elevation (tau=0.50)", "type": "thresh", "kwargs": {"thresh": 0.50}},
        {"name": "Spatial DBSCAN (eps=0.15)", "type": "dbscan", "kwargs": {"eps": 0.15}},
        {"name": "SQD-Filter (dist=0.15)", "type": "sqd", "kwargs": {"dist_thresh": 0.15}},
        {"name": "Hybrid SQD+Containment (d=0.12, IoMin=0.65)", "type": "hybrid_sqd_containment", "kwargs": {"dist_thresh": 0.12, "iomin_thresh": 0.65}},
    ]

    # Tiền giải mã thống nhất một lần cho phép đo Isolated Filter Overhead công bằng
    t0_dec = time.perf_counter()
    raw_clean = postprocess_rtdetr_predictions(clean_logits, clean_boxes, score_thresh=score_th, mode=decode_mode)
    decode_ms_per_img = (time.perf_counter() - t0_dec) * 1000.0 / max(len(clean_logits), 1)
    raw_eqf = postprocess_rtdetr_predictions(eqf_logits, eqf_boxes, score_thresh=score_th, mode=decode_mode)
    raw_dqf = postprocess_rtdetr_predictions(dqf_logits, dqf_boxes, score_thresh=score_th, mode=decode_mode)

    defenses_results: List[Dict[str, Any]] = []
    for cfg in def_configs:
        d_type = cfg["type"]
        kw = cfg["kwargs"]

        preds_clean = apply_filter_on_decoded_detections(raw_clean, defense_type=d_type, score_th=score_th, kwargs=kw)
        preds_eqf = apply_filter_on_decoded_detections(raw_eqf, defense_type=d_type, score_th=score_th, kwargs=kw)
        preds_dqf = apply_filter_on_decoded_detections(raw_dqf, defense_type=d_type, score_th=score_th, kwargs=kw)

        # Đo isolated filter latency trên cả Clean lẫn EQF (dưới flood)
        iso_clean_lat = profile_isolated_filter_latency(
            raw_clean, defense_type=d_type, score_th=score_th, kwargs=kw, num_warmup=1, num_repeats=timing_repeats
        )
        iso_eqf_lat = profile_isolated_filter_latency(
            raw_eqf, defense_type=d_type, score_th=score_th, kwargs=kw, num_warmup=1, num_repeats=timing_repeats
        )

        cur_clean_cnt = float(np.mean([len(p["boxes"]) for p in preds_clean]))
        clean_ret = (cur_clean_cnt / max(nominal_clean_active_mean, 1e-6)) * 100.0

        clean_coco = evaluate_coco_predictions(preds_clean, gt_list)
        eqf_coco = evaluate_coco_predictions(preds_eqf, gt_list)
        clean_map_shift = clean_coco["mAP@50"] - nominal_clean_map50

        eqf_m = [
            match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_list[i]["boxes_xyxy"], gt_list[i]["labels"], target_cls=target_cls)
            for i, p in enumerate(preds_eqf)
        ]
        dqf_m = [
            match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_list[i]["boxes_xyxy"], gt_list[i]["labels"], target_cls=target_cls)
            for i, p in enumerate(preds_dqf)
        ]

        surv_eqf = float(np.mean([m["phantoms"] for m in eqf_m]))
        surv_dqf = float(np.mean([m["phantoms"] for m in dqf_m]))
        eqf_rej = (1.0 - surv_eqf / max(raw_eqf_phantoms_mean, 1e-6)) * 100.0 if d_type != "raw" else 0.0
        dqf_rej = (1.0 - surv_dqf / max(raw_dqf_phantoms_mean, 1e-6)) * 100.0 if d_type != "raw" else 0.0

        total_pipeline_ms = float(decode_ms_per_img + iso_clean_lat["mean_ms"])
        defenses_results.append({
            "name": cfg["name"],
            "defense_type": d_type,
            "decode_mode": decode_mode,
            "eqf_rejection_pct": float(np.clip(eqf_rej, 0.0, 100.0)),
            "dqf_rejection_pct": float(np.clip(dqf_rej, 0.0, 100.0)),
            "surviving_eqf": surv_eqf,
            "surviving_dqf": surv_dqf,
            "post_defense_asr_eqf": float(np.mean([m["is_asr"] for m in eqf_m]) * 100.0),
            "post_defense_asr_dqf": float(np.mean([m["is_asr"] for m in dqf_m]) * 100.0),
            "post_defense_eqf_map50": float(eqf_coco["mAP@50"]),
            "clean_retention_pct": float(np.clip(clean_ret, 0.0, 100.0)),
            "clean_map50": float(clean_coco["mAP@50"]),
            "clean_map50_shift": float(clean_map_shift),
            "decode_baseline_ms": float(decode_ms_per_img),
            "isolated_filter_latency_clean_ms": iso_clean_lat["mean_ms"],
            "isolated_filter_latency_clean_std_ms": iso_clean_lat["std_ms"],
            "isolated_filter_latency_eqf_ms": iso_eqf_lat["mean_ms"],
            "isolated_filter_latency_eqf_p95_ms": iso_eqf_lat["p95_ms"],
            "cpu_latency_ms": total_pipeline_ms,
            "overhead_ms": iso_clean_lat["mean_ms"],
        })

    return defenses_results


def evaluate_defense_pareto_sweeps(
    clean_logits: torch.Tensor,
    clean_boxes: torch.Tensor,
    eqf_logits: torch.Tensor,
    eqf_boxes: torch.Tensor,
    dqf_logits: torch.Tensor,
    dqf_boxes: torch.Tensor,
    gt_list: List[Dict[str, Any]],
    nominal_clean_active_mean: float,
    nominal_clean_map50: float,
    raw_eqf_phantoms_mean: float,
    raw_dqf_phantoms_mean: float,
    sqd_radii: Sequence[float] = (0.05, 0.08, 0.10, 0.15, 0.20),
    containment_thresholds: Sequence[float] = (0.30, 0.50, 0.70),
    target_cls: int = 1,
    score_th: float = 0.35,
    decode_mode: str = "per_query_max",
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Quét đường biên Pareto giữa Phantom Rejection và Clean Retention / Clean mAP Shift
    cho SQD-Filter (dist_thresh) và Containment-NMS (iomin_thresh).
    """
    raw_clean = postprocess_rtdetr_predictions(clean_logits, clean_boxes, score_thresh=score_th, mode=decode_mode)
    raw_eqf = postprocess_rtdetr_predictions(eqf_logits, eqf_boxes, score_thresh=score_th, mode=decode_mode)
    raw_dqf = postprocess_rtdetr_predictions(dqf_logits, dqf_boxes, score_thresh=score_th, mode=decode_mode)

    def _eval_point(d_type: str, param_name: str, param_val: float) -> Dict[str, Any]:
        kw = {param_name: float(param_val)}
        p_clean = apply_filter_on_decoded_detections(raw_clean, defense_type=d_type, score_th=score_th, kwargs=kw)
        p_eqf = apply_filter_on_decoded_detections(raw_eqf, defense_type=d_type, score_th=score_th, kwargs=kw)
        p_dqf = apply_filter_on_decoded_detections(raw_dqf, defense_type=d_type, score_th=score_th, kwargs=kw)
        iso_lat = profile_isolated_filter_latency(raw_eqf, defense_type=d_type, score_th=score_th, kwargs=kw, num_warmup=1, num_repeats=5)

        cur_clean_cnt = float(np.mean([len(p["boxes"]) for p in p_clean]))
        clean_ret = (cur_clean_cnt / max(nominal_clean_active_mean, 1e-6)) * 100.0
        clean_map = float(evaluate_coco_predictions(p_clean, gt_list)["mAP@50"])

        eqf_m = [
            match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_list[i]["boxes_xyxy"], gt_list[i]["labels"], target_cls=target_cls)
            for i, p in enumerate(p_eqf)
        ]
        dqf_m = [
            match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_list[i]["boxes_xyxy"], gt_list[i]["labels"], target_cls=target_cls)
            for i, p in enumerate(p_dqf)
        ]
        surv_eqf = float(np.mean([m["phantoms"] for m in eqf_m]))
        surv_dqf = float(np.mean([m["phantoms"] for m in dqf_m]))
        return {
            param_name: float(param_val),
            "eqf_rejection_pct": round(float(np.clip((1.0 - surv_eqf / max(raw_eqf_phantoms_mean, 1e-6)) * 100.0, 0.0, 100.0)), 2),
            "dqf_rejection_pct": round(float(np.clip((1.0 - surv_dqf / max(raw_dqf_phantoms_mean, 1e-6)) * 100.0, 0.0, 100.0)), 2),
            "surviving_eqf": round(surv_eqf, 3),
            "surviving_dqf": round(surv_dqf, 3),
            "post_defense_asr_eqf": round(float(np.mean([m["is_asr"] for m in eqf_m]) * 100.0), 2),
            "post_defense_asr_dqf": round(float(np.mean([m["is_asr"] for m in dqf_m]) * 100.0), 2),
            "clean_retention_pct": round(float(np.clip(clean_ret, 0.0, 100.0)), 2),
            "clean_map50": round(clean_map, 2),
            "clean_map50_shift": round(clean_map - nominal_clean_map50, 2),
            "isolated_filter_latency_eqf_ms": round(iso_lat["mean_ms"], 4),
        }

    return {
        "sqd_radius_sweep": [_eval_point("sqd", "dist_thresh", r) for r in sqd_radii],
        "containment_iomin_sweep": [_eval_point("containment", "iomin_thresh", t) for t in containment_thresholds],
    }
