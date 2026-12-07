# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.core.coco_gt
Mục đích: Tiện ích hình học hộp giới hạn (cxcywh <-> xyxy, IoU, IoMin/Containment, Center Distance)
và bộ chấm điểm 101-point interpolated mAP chuẩn COCO (độc lập, hỗ trợ đối chiếu chéo với pycocotools).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Chuyển đổi tọa độ [cx, cy, w, h] -> [x1, y1, x2, y2]."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def compute_iou_and_iomin_matrices(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tính đồng thời ma trận IoU và ma trận Containment IoMin = Inter / min(AreaA, AreaB)."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        empty = np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
        return empty, empty

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    min_area = np.minimum(area_a[:, None], area_b[None, :])

    iou = np.where(union > 1e-12, inter / np.maximum(union, 1e-12), 0.0)
    iomin = np.where(min_area > 1e-12, inter / np.maximum(min_area, 1e-12), 0.0)
    return iou, iomin


def compute_center_distance_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính khoảng cách Euclidean giữa các tâm hộp chuẩn hóa trong [0, 1]^2."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    ca = np.stack([0.5 * (a[:, 0] + a[:, 2]), 0.5 * (a[:, 1] + a[:, 3])], axis=-1)
    cb = np.stack([0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])], axis=-1)
    diff = ca[:, None, :] - cb[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def compute_101pt_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Tính Average Precision nội suy 101 điểm chuẩn COCO."""
    if recalls.size == 0 or precisions.size == 0:
        return 0.0
    mrec = np.concatenate([[0.0], recalls, [1.0]])
    mpre = np.concatenate([[0.0], precisions, [0.0]])
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    r_grid = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r_t in r_grid:
        inds = np.where(mrec >= r_t)[0]
        ap += float(mpre[inds[0]]) if inds.size > 0 else 0.0
    return float(ap / 101.0)


def compute_coco_map(
    predictions_per_image: Sequence[Dict[str, Any]],
    gt_per_image: Sequence[Dict[str, Any]],
    iou_thresholds: Sequence[float] = (0.50,),
) -> Dict[str, float]:
    """
    Đánh giá mAP theo chuẩn nội suy 101 điểm trên tập ảnh (khớp phrase_label / class_id).
    Mỗi phần tử gồm: boxes_xyxy [N,4], scores [N], labels [N] (chuỗi hoặc int).
    """
    classes = sorted({
        lbl
        for gt in gt_per_image
        for lbl in gt.get("labels", [])
    })
    if not classes:
        return {"map_50": 0.0, "map_50_95": 0.0}

    ap_by_thr: Dict[float, List[float]] = {float(t): [] for t in iou_thresholds}
    for thr in iou_thresholds:
        thr_f = float(thr)
        for cls in classes:
            gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            total_gt = 0
            for img_idx, gt in enumerate(gt_per_image):
                boxes = np.asarray(gt.get("boxes_xyxy", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
                labels = list(gt.get("labels", []))
                keep_idx = [i for i, l in enumerate(labels) if l == cls]
                cls_boxes = boxes[keep_idx] if keep_idx else np.zeros((0, 4), dtype=np.float64)
                gt_by_img[img_idx] = (cls_boxes, np.zeros(cls_boxes.shape[0], dtype=bool))
                total_gt += cls_boxes.shape[0]
            if total_gt == 0:
                continue

            preds: List[Tuple[float, int, np.ndarray]] = []
            for img_idx, pred in enumerate(predictions_per_image):
                p_boxes = np.asarray(pred.get("boxes_xyxy", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
                p_scores = np.asarray(pred.get("scores", np.zeros((0,))), dtype=np.float64).ravel()
                p_labels = list(pred.get("labels", []))
                for b, s, l in zip(p_boxes, p_scores, p_labels):
                    if l == cls:
                        preds.append((float(s), img_idx, b))
            preds.sort(key=lambda x: x[0], reverse=True)

            tp = np.zeros(len(preds), dtype=np.float64)
            fp = np.zeros(len(preds), dtype=np.float64)
            for p_i, (_, img_idx, p_box) in enumerate(preds):
                g_boxes, matched = gt_by_img[img_idx]
                if g_boxes.shape[0] == 0:
                    fp[p_i] = 1.0
                    continue
                ious, _ = compute_iou_and_iomin_matrices(p_box[None, :], g_boxes)
                best_j = int(np.argmax(ious[0]))
                if ious[0, best_j] >= thr_f and not matched[best_j]:
                    matched[best_j] = True
                    tp[p_i] = 1.0
                else:
                    fp[p_i] = 1.0

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recalls = cum_tp / float(total_gt)
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
            ap_by_thr[thr_f].append(compute_101pt_ap(recalls, precisions))

    map_50 = float(np.mean(ap_by_thr.get(0.50, [0.0]))) if ap_by_thr.get(0.50) else 0.0
    all_means = [float(np.mean(v)) for v in ap_by_thr.values() if v]
    map_avg = float(np.mean(all_means)) if all_means else 0.0
    return {"map_50": 100.0 * map_50, "map_50_95": 100.0 * map_avg}
