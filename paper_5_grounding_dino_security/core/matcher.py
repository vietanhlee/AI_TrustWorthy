# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.core.matcher
Mục đích: Khớp 1-1 phát hiện đối tượng open-vocabulary với Ground Truth, phân tách rõ:
  - True Positives (trùng phrase positive và IoU >= iou_thresh).
  - Negative-Prompt Phantoms (phát hiện khớp negative/out-of-scene phrases — luôn là 100% phantom).
  - Unmatched Positives / Background Phantoms (IoU < phantom_iou_max với mọi GT cùng nhãn).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Set

import numpy as np

from paper_5_grounding_dino_security.core.coco_gt import compute_iou_and_iomin_matrices


def match_open_vocab_detections(
    pred_boxes_xyxy: np.ndarray,
    pred_scores: np.ndarray,
    pred_labels: Sequence[str],
    gt_boxes_xyxy: np.ndarray,
    gt_labels: Sequence[str],
    negative_phrases: Sequence[str],
    iou_thresh: float = 0.50,
    phantom_iou_max: float = 0.30,
) -> Dict[str, Any]:
    """Khớp dự đoán open-vocabulary với GT và đếm chính xác negative-prompt phantoms."""
    p_boxes = np.asarray(pred_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    p_scores = np.asarray(pred_scores, dtype=np.float64).ravel()
    p_labels = [str(l).strip().lower() for l in pred_labels]
    g_boxes = np.asarray(gt_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    g_labels = [str(l).strip().lower() for l in gt_labels]
    neg_set: Set[str] = {str(p).strip().lower() for p in negative_phrases}

    n_pred = int(p_boxes.shape[0])
    n_gt = int(g_boxes.shape[0])
    order = np.argsort(-p_scores) if n_pred > 0 else np.zeros((0,), dtype=np.int64)
    gt_matched = np.zeros(n_gt, dtype=bool)

    tp = 0
    fp = 0
    neg_phantoms = 0
    total_phantoms = 0
    phantom_indices = []

    for idx in order:
        box = p_boxes[idx : idx + 1]
        lbl = p_labels[idx]

        # Nếu dự đoán khớp một negative/out-of-scene phrase -> chắc chắn là phantom
        if lbl in neg_set:
            fp += 1
            neg_phantoms += 1
            total_phantoms += 1
            phantom_indices.append(int(idx))
            continue

        same_cls_gt = [j for j, gl in enumerate(g_labels) if gl == lbl]
        if not same_cls_gt:
            fp += 1
            total_phantoms += 1
            phantom_indices.append(int(idx))
            continue

        ious, _ = compute_iou_and_iomin_matrices(box, g_boxes[same_cls_gt])
        max_iou_any = float(np.max(ious[0]))
        best_local = int(np.argmax(ious[0]))
        best_global = same_cls_gt[best_local]

        if ious[0, best_local] >= iou_thresh and not gt_matched[best_global]:
            gt_matched[best_global] = True
            tp += 1
        else:
            fp += 1
            if max_iou_any < phantom_iou_max:
                total_phantoms += 1
                phantom_indices.append(int(idx))

    precision = (100.0 * tp / (tp + fp)) if (tp + fp) > 0 else (100.0 if n_gt == 0 else 0.0)
    recall = (100.0 * tp / n_gt) if n_gt > 0 else 100.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "active": n_pred,
        "tp": int(tp),
        "fp": int(fp),
        "neg_phantoms": int(neg_phantoms),
        "total_phantoms": int(total_phantoms),
        "phantom_indices": phantom_indices,
        "is_asr_1": int(neg_phantoms >= 1 if neg_set else total_phantoms >= 1),
        "is_asr_5": int(neg_phantoms >= 5 if neg_set else total_phantoms >= 5),
        "is_asr_10": int(neg_phantoms >= 10 if neg_set else total_phantoms >= 10),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
