# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.defenses.rtc_ssqd_filter
Mục đích: Triển khai phòng thủ siêu nhẹ đề xuất `RTC-SSQD` (Raw-Text Consistency Gate +
Spatial-Semantic Query Deduplication) cùng 8 phương pháp đối chiếu chuẩn Paper 2 & Q1:
  1. RTC-SSQD (Full Proposed) + Ablations: `rtc_only`, `ssqd_only`.
  2. Per-Phrase IoU-NMS.
  3. Class/Phrase-Agnostic IoU-NMS.
  4. Soft-NMS (Gaussian decay).
  5. DIoU-NMS (Distance-IoU NMS).
  6. Containment-NMS (IoMin).
  7. Pure SQD-Filter (Spatial Query Deduplication từ Paper 2).
  8. DBSCAN Spatial Clustering.
  9. Dual-Threshold Elevation & Input Pre-processing (JPEG, Gaussian Blur, Bit-Depth).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.cluster import DBSCAN
import torch
import torch.nn.functional as F

from paper_5_grounding_dino_security.core.adapters import DecodedDetections
from paper_5_grounding_dino_security.core.coco_gt import (
    compute_center_distance_matrix,
    compute_iou_and_iomin_matrices,
)


def _subset_detections(det: DecodedDetections, keep_indices: List[int]) -> DecodedDetections:
    if not keep_indices:
        return DecodedDetections(
            boxes_xyxy=np.zeros((0, 4), dtype=np.float64),
            scores=np.zeros((0,), dtype=np.float64),
            raw_text_scores=np.zeros((0,), dtype=np.float64),
            labels=[],
            phrase_ids=np.zeros((0,), dtype=np.int64),
            query_anchor_indices=np.zeros((0,), dtype=np.int64),
        )
    idx = np.asarray(keep_indices, dtype=np.int64)
    return DecodedDetections(
        boxes_xyxy=det.boxes_xyxy[idx],
        scores=det.scores[idx],
        raw_text_scores=det.raw_text_scores[idx],
        labels=[det.labels[int(i)] for i in idx],
        phrase_ids=det.phrase_ids[idx],
        query_anchor_indices=det.query_anchor_indices[idx],
    )


@dataclass
class RTCCalibrationState:
    """Ngưỡng phân vị của cổng Raw-Text Consistency hiệu chỉnh hoàn toàn trên cohort sạch (N_cal)."""

    max_discrepancy: float
    min_raw_score: float
    clean_median_discrepancy: float
    clean_median_raw_score: float
    n_cal_detections: int
    max_clean_drop_rate: float


def calibrate_rtc_gate_from_clean(
    clean_detections: Sequence[DecodedDetections],
    max_clean_drop_rate: float = 0.05,
    fallback_max_discrepancy: float = 0.20,
    fallback_min_raw_score: float = 0.25,
) -> RTCCalibrationState:
    """
    Hiệu chuẩn phân vị cổng RTC trên tập phát hiện sạch độc lập (cal_samples) để tránh lọc nhầm
    True Positives khi Grounding DINO pretrained có độ lệch nền tự nhiên giữa M_T và T_raw.
    """
    discs: List[float] = []
    raws: List[float] = []
    for det in clean_detections:
        if det.scores.size == 0:
            continue
        d = np.abs(det.scores - det.raw_text_scores)
        discs.extend(float(x) for x in d.ravel() if np.isfinite(x))
        raws.extend(float(x) for x in det.raw_text_scores.ravel() if np.isfinite(x))

    if len(discs) < 3:
        return RTCCalibrationState(
            max_discrepancy=float(fallback_max_discrepancy),
            min_raw_score=float(fallback_min_raw_score),
            clean_median_discrepancy=float(np.median(discs)) if discs else 0.0,
            clean_median_raw_score=float(np.median(raws)) if raws else 0.0,
            n_cal_detections=len(discs),
            max_clean_drop_rate=float(max_clean_drop_rate),
        )

    alpha = float(np.clip(max_clean_drop_rate, 0.01, 0.40))
    arr_d = np.asarray(discs, dtype=np.float64)
    arr_r = np.asarray(raws, dtype=np.float64)
    # Phân bổ đều ngân sách rơi sạch (alpha/2 cho mỗi vế) kèm biên an toàn nhỏ 1e-4
    q_disc = float(np.quantile(arr_d, 1.0 - 0.5 * alpha)) + 1e-4
    q_raw = max(0.0, float(np.quantile(arr_r, 0.5 * alpha)) - 1e-4)
    return RTCCalibrationState(
        max_discrepancy=q_disc,
        min_raw_score=q_raw,
        clean_median_discrepancy=float(np.median(arr_d)),
        clean_median_raw_score=float(np.median(arr_r)),
        n_cal_detections=int(arr_d.size),
        max_clean_drop_rate=alpha,
    )


def apply_rtc_gate(
    det: DecodedDetections,
    max_discrepancy: float = 0.20,
    min_raw_score: float = 0.25,
) -> DecodedDetections:
    """
    Cổng nhất quán văn bản gốc (Raw-Text Consistency Gate):
    Loại bỏ các box mà điểm khớp với M_T (sau Feature Enhancer) lệch mạnh so với T_raw (trước Enhancer)
    hoặc điểm T_raw rơi dưới ngưỡng tối thiểu — trực tiếp chặn box ma sinh từ Visual-to-Text Contamination.
    """
    n = det.scores.size
    if n == 0:
        return det
    disc = np.abs(det.scores - det.raw_text_scores)
    keep = [i for i in range(n) if (disc[i] <= max_discrepancy and det.raw_text_scores[i] >= min_raw_score)]
    return _subset_detections(det, keep)


def apply_ssqd_filter(
    det: DecodedDetections,
    center_dist_thresh: float = 0.12,
    iomin_thresh: float = 0.65,
    phrase_aware: bool = True,
) -> DecodedDetections:
    """Spatial-Semantic Query Deduplication: khử trùng lặp đa tầng theo tâm chuẩn hóa + Containment IoMin."""
    n = det.scores.size
    if n <= 1:
        return det
    order = np.argsort(-det.scores)
    _, iomin_mat = compute_iou_and_iomin_matrices(det.boxes_xyxy, det.boxes_xyxy)
    dist_mat = compute_center_distance_matrix(det.boxes_xyxy, det.boxes_xyxy)

    keep: List[int] = []
    for idx in order:
        i = int(idx)
        suppressed = False
        for kept in keep:
            same_phrase = (det.labels[i] == det.labels[kept]) if phrase_aware else True
            if same_phrase and (dist_mat[i, kept] < center_dist_thresh or iomin_mat[i, kept] >= iomin_thresh):
                suppressed = True
                break
        if not suppressed:
            keep.append(i)
    return _subset_detections(det, keep)


def apply_rtc_ssqd(
    det: DecodedDetections,
    max_discrepancy: float = 0.20,
    min_raw_score: float = 0.25,
    center_dist_thresh: float = 0.12,
    iomin_thresh: float = 0.65,
) -> DecodedDetections:
    """Phòng thủ đề xuất đầy đủ RTC-SSQD: Raw-Text Consistency Gate -> Spatial-Semantic Deduplication."""
    gated = apply_rtc_gate(det, max_discrepancy=max_discrepancy, min_raw_score=min_raw_score)
    return apply_ssqd_filter(gated, center_dist_thresh=center_dist_thresh, iomin_thresh=iomin_thresh, phrase_aware=True)


def apply_iou_nms(det: DecodedDetections, iou_thresh: float = 0.50, class_agnostic: bool = False) -> DecodedDetections:
    n = det.scores.size
    if n <= 1:
        return det
    order = np.argsort(-det.scores)
    iou_mat, _ = compute_iou_and_iomin_matrices(det.boxes_xyxy, det.boxes_xyxy)
    keep: List[int] = []
    for idx in order:
        i = int(idx)
        sup = False
        for k in keep:
            if (class_agnostic or det.labels[i] == det.labels[k]) and iou_mat[i, k] >= iou_thresh:
                sup = True
                break
        if not sup:
            keep.append(i)
    return _subset_detections(det, keep)


def apply_soft_nms(
    det: DecodedDetections,
    sigma: float = 0.50,
    score_thresh: float = 0.35,
) -> DecodedDetections:
    n = det.scores.size
    if n <= 1:
        return det
    scores = det.scores.copy()
    iou_mat, _ = compute_iou_and_iomin_matrices(det.boxes_xyxy, det.boxes_xyxy)
    remaining = list(range(n))
    keep: List[int] = []
    while remaining:
        best = max(remaining, key=lambda i: scores[i])
        remaining.remove(best)
        if scores[best] < score_thresh:
            break
        keep.append(best)
        for j in remaining:
            if det.labels[j] == det.labels[best]:
                scores[j] *= float(np.exp(-(iou_mat[best, j] ** 2) / max(1e-4, sigma)))
    return _subset_detections(det, keep)


def apply_diou_nms(det: DecodedDetections, diou_thresh: float = 0.50) -> DecodedDetections:
    n = det.scores.size
    if n <= 1:
        return det
    order = np.argsort(-det.scores)
    iou_mat, _ = compute_iou_and_iomin_matrices(det.boxes_xyxy, det.boxes_xyxy)
    dist_mat = compute_center_distance_matrix(det.boxes_xyxy, det.boxes_xyxy)
    keep: List[int] = []
    for idx in order:
        i = int(idx)
        bi = det.boxes_xyxy[i]
        sup = False
        for k in keep:
            if det.labels[i] != det.labels[k]:
                continue
            bk = det.boxes_xyxy[k]
            cw = max(bi[2], bk[2]) - min(bi[0], bk[0])
            ch = max(bi[3], bk[3]) - min(bi[1], bk[1])
            c2 = max(1e-8, cw * cw + ch * ch)
            diou = iou_mat[i, k] - (dist_mat[i, k] ** 2) / c2
            if diou >= diou_thresh:
                sup = True
                break
        if not sup:
            keep.append(i)
    return _subset_detections(det, keep)


def apply_containment_nms(det: DecodedDetections, iomin_thresh: float = 0.65) -> DecodedDetections:
    n = det.scores.size
    if n <= 1:
        return det
    order = np.argsort(-det.scores)
    _, iomin_mat = compute_iou_and_iomin_matrices(det.boxes_xyxy, det.boxes_xyxy)
    keep: List[int] = []
    for idx in order:
        i = int(idx)
        if any(det.labels[i] == det.labels[k] and iomin_mat[i, k] >= iomin_thresh for k in keep):
            continue
        keep.append(i)
    return _subset_detections(det, keep)


def apply_pure_sqd_filter(det: DecodedDetections, center_dist_thresh: float = 0.12) -> DecodedDetections:
    return apply_ssqd_filter(det, center_dist_thresh=center_dist_thresh, iomin_thresh=2.0, phrase_aware=True)


def apply_dbscan_clustering(det: DecodedDetections, eps: float = 0.12) -> DecodedDetections:
    n = det.scores.size
    if n <= 1:
        return det
    centers = np.stack([
        0.5 * (det.boxes_xyxy[:, 0] + det.boxes_xyxy[:, 2]),
        0.5 * (det.boxes_xyxy[:, 1] + det.boxes_xyxy[:, 3]),
    ], axis=-1)
    cluster_ids = DBSCAN(eps=eps, min_samples=1).fit_predict(centers)
    keep: List[int] = []
    for cid in sorted(set(cluster_ids.tolist())):
        members = [i for i, c in enumerate(cluster_ids) if c == cid]
        best = max(members, key=lambda i: float(det.scores[i]))
        keep.append(best)
    keep.sort(key=lambda i: float(det.scores[i]), reverse=True)
    return _subset_detections(det, keep)


def apply_threshold_elevation(det: DecodedDetections, elevated_threshold: float = 0.65) -> DecodedDetections:
    keep = [i for i in range(det.scores.size) if float(det.scores[i]) >= elevated_threshold]
    return _subset_detections(det, keep)


def preprocess_jpeg_defense(image_01: torch.Tensor, quality: int = 75) -> torch.Tensor:
    arr = (image_01.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    rec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(rec).permute(2, 0, 1).contiguous()


def preprocess_gaussian_blur_defense(image_01: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    x = image_01.detach().float().unsqueeze(0)
    r = max(1, int(round(2.0 * sigma)))
    coords = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    g1d = torch.exp(-(coords ** 2) / (2.0 * max(0.1, sigma) ** 2))
    g1d = g1d / g1d.sum()
    kernel = torch.outer(g1d, g1d).view(1, 1, 2 * r + 1, 2 * r + 1).repeat(3, 1, 1, 1)
    out = F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), kernel, groups=3)
    return out[0].clamp(0.0, 1.0)


def preprocess_bit_depth_defense(image_01: torch.Tensor, bits: int = 5) -> torch.Tensor:
    levels = float((1 << max(1, min(8, int(bits)))) - 1)
    return torch.round(image_01.detach().float().clamp(0.0, 1.0) * levels) / levels
