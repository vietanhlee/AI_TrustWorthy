# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.defenses.sqd_filter
Mục đích: Bộ lọc khử trùng lặp không gian cho truy vấn (Spatial Query Deduplication Filter - SQD-Filter).
Triệt tiêu các cụm phantom query đồng tâm đa tỷ lệ dựa trên khoảng cách tâm chuẩn hóa ||c_i - c_j||_2
mà không phụ thuộc phép chia diện tích hợp (union area) của IoU-NMS.

Tách bạch rõ 2 cấp độ gọi hàm để đo độ trễ minh bạch:
  1. `apply_sqd_filter_on_decoded(raw_detections, dist_thresh)`: Chỉ chạy bước lọc khoảng cách
     trên các detections đã giải mã sẵn (đo chính xác isolated filter overhead).
  2. `apply_sqd_filter(logits, pred_boxes, score_thresh, dist_thresh)`: Chạy toàn tuyến giải mã + lọc.
"""

from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn

from paper_2_phantom_fabrication.core.coco_gt import (
    box_cxcywh_to_xyxy,
    postprocess_rtdetr_predictions,
)


class SpatialQueryDeduplicationFilter(nn.Module):
    """Module PyTorch vector hóa lọc các query tụ cụm không gian trong RT-DETR."""

    def __init__(
        self,
        distance_threshold: float = 0.15,
        conf_threshold: float = 0.35,
        max_active_queries: int = 300,
    ):
        super().__init__()
        self.distance_threshold = float(distance_threshold)
        self.conf_threshold = float(conf_threshold)
        self.max_active_queries = int(max_active_queries)

    @torch.no_grad()
    def forward(
        self,
        boxes: torch.Tensor,   # [B, K, 4] (cx, cy, w, h) trong [0, 1]
        logits: torch.Tensor,  # [B, K, C] raw classification logits
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Lọc bỏ các query đồng lớp có khoảng cách tâm < distance_threshold."""
        device = boxes.device
        bsz, num_k, _ = logits.shape
        probs = torch.sigmoid(logits)
        max_p, pred_class = probs.max(dim=-1)

        kept_masks = torch.ones((bsz, num_k), dtype=torch.bool, device=device)
        suppressed_count = 0

        for b in range(bsz):
            active_mask = max_p[b] >= self.conf_threshold
            active_indices = torch.where(active_mask)[0]
            n_active = int(active_indices.numel())
            if n_active <= 1:
                continue

            active_boxes = boxes[b, active_indices]
            active_classes = pred_class[b, active_indices]
            active_conf = max_p[b, active_indices]

            centers = active_boxes[:, :2]
            diff = centers.unsqueeze(0) - centers.unsqueeze(1)
            dist_matrix = torch.norm(diff, dim=-1)

            same_class_mask = active_classes.unsqueeze(0) == active_classes.unsqueeze(1)
            clustered = (dist_matrix < self.distance_threshold) & same_class_mask

            sorted_order = torch.argsort(active_conf, descending=True)
            suppressed = torch.zeros(n_active, dtype=torch.bool, device=device)

            for idx in sorted_order:
                if suppressed[idx]:
                    continue
                neighbors = torch.where(clustered[idx])[0]
                for n_idx in neighbors:
                    if n_idx != idx and not suppressed[n_idx]:
                        suppressed[n_idx] = True
                        kept_masks[b, active_indices[n_idx]] = False
                        suppressed_count += 1

        filtered_boxes = boxes * kept_masks.unsqueeze(-1)
        filtered_probs = probs * kept_masks.unsqueeze(-1)
        total_active = int((max_p >= self.conf_threshold).sum().item())
        telemetry = {
            "suppressed_queries": suppressed_count,
            "suppression_rate": float(suppressed_count / max(1, total_active)),
        }
        return filtered_boxes, filtered_probs, telemetry


def apply_sqd_filter_on_decoded(
    raw_detections: Sequence[Dict[str, np.ndarray]],
    dist_thresh: float = 0.15,
) -> List[Dict[str, np.ndarray]]:
    """
    Áp dụng bước lọc khoảng cách tâm SQD thuần túy trên danh sách detections đã giải mã sẵn.
    Dùng cho benchmark công bằng (Fair Isolated Filter Timing) cùng pipeline giải mã với mọi baseline.
    """
    results: List[Dict[str, np.ndarray]] = []
    for det in raw_detections:
        b_boxes = det["boxes"]
        b_scores = det["scores"]
        b_labels = det["labels"]

        if len(b_boxes) <= 1:
            results.append({"boxes": b_boxes, "scores": b_scores, "labels": b_labels})
            continue

        centers = np.stack(
            [(b_boxes[:, 0] + b_boxes[:, 2]) * 0.5, (b_boxes[:, 1] + b_boxes[:, 3]) * 0.5],
            axis=1,
        )
        diff = centers[:, None, :] - centers[None, :, :]
        dists = np.sqrt(np.sum(diff ** 2, axis=-1))

        order = np.argsort(-b_scores)
        suppressed = np.zeros(len(b_boxes), dtype=bool)
        keep: List[int] = []

        for idx in order:
            if suppressed[idx]:
                continue
            keep.append(int(idx))
            same_cls = b_labels == b_labels[idx]
            within_dist = dists[idx] < dist_thresh
            suppressed |= (same_cls & within_dist)

        keep.sort()
        results.append({
            "boxes": b_boxes[keep],
            "scores": b_scores[keep],
            "labels": b_labels[keep],
        })
    return results


def apply_sqd_filter(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    score_thresh: float = 0.35,
    dist_thresh: float = 0.15,
    decode_mode: str = "per_query_max",
) -> List[Dict[str, np.ndarray]]:
    """
    Hàm tiện ích chạy toàn tuyến giải mã + SQD-Filter trên tensor logits [B, K, C] và pred_boxes [B, K, 4].
    """
    raw = postprocess_rtdetr_predictions(
        logits, pred_boxes, score_thresh=score_thresh, mode=decode_mode
    )
    return apply_sqd_filter_on_decoded(raw, dist_thresh=dist_thresh)


SQDFilter = SpatialQueryDeduplicationFilter


def evaluate_sqd_filter_on_detections(
    detections: List[Dict[str, np.ndarray]],
    divergence_threshold: float = 0.15,
    iou_threshold: float = 0.35,
    enable_cross_class_collision: bool = True,
) -> List[Dict[str, np.ndarray]]:
    """
    Áp dụng lọc trùng lặp không gian (SQD Filter) trực tiếp trên danh sách detection thô,
    hỗ trợ tùy chọn khử xung đột dị lớp (cross-class collision suppression).
    """
    filtered_list = []
    for det in detections:
        boxes = det.get("boxes", np.zeros((0, 4), dtype=np.float32))
        scores = det.get("scores", np.zeros((0,), dtype=np.float32))
        labels = det.get("labels", np.zeros((0,), dtype=np.int64))

        if len(boxes) <= 1:
            filtered_list.append({"boxes": boxes, "scores": scores, "labels": labels})
            continue

        centers = np.stack([(boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5], axis=1)
        diff = centers[:, None, :] - centers[None, :, :]
        dists = np.sqrt(np.sum(diff ** 2, axis=-1))

        x1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
        y1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
        x2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
        y2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
        inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = area[:, None] + area[None, :] - inter
        ious = inter / np.maximum(union, 1e-6)

        order = np.argsort(-scores)
        suppressed = np.zeros(len(boxes), dtype=bool)
        keep: List[int] = []

        for idx in order:
            if suppressed[idx]:
                continue
            keep.append(int(idx))
            for other in range(len(boxes)):
                if other == idx or suppressed[other]:
                    continue
                if labels[idx] == labels[other]:
                    if dists[idx, other] < divergence_threshold or ious[idx, other] > iou_threshold:
                        suppressed[other] = True
                elif enable_cross_class_collision:
                    if ious[idx, other] > iou_threshold or dists[idx, other] < 0.08:
                        suppressed[other] = True

        keep.sort()
        filtered_list.append({
            "boxes": boxes[keep],
            "scores": scores[keep],
            "labels": labels[keep],
        })

    return filtered_list
