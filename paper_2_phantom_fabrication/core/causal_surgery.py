"""Causal interventions at RT-DETR's encoder-memory/query boundary."""

from typing import Any, Dict, List

import numpy as np
import torch

from paper_2_phantom_fabrication.core.coco_gt import box_cxcywh_to_xyxy
from paper_2_phantom_fabrication.core.matcher import match_detections_against_gt
from paper_2_phantom_fabrication.core.mechanism_instrumentation import run_decoder_from_components
from paper_2_phantom_fabrication.experiments.config import (
    CAUSAL_IOU_MATCH_THRESHOLD,
    CAUSAL_PHANTOM_IOU_MAX,
    CAUSAL_SCORE_THRESHOLD,
    CAUSAL_MAX_DETECTIONS,
    CAUSAL_DEFAULT_TARGET_CLASS,
)

ARM_NAMES = (
    "clean",
    "attack",
    "memory_only",
    "memory_only_index",
    "query_only",
    "query_only_index",
)


def query_overlap(clean_indices: torch.Tensor, attack_indices: torch.Tensor) -> float:
    """Fraction of clean top-K encoder candidates retained by the attack."""
    if clean_indices.ndim != 1 or attack_indices.ndim != 1:
        raise ValueError("Query indices must be one-dimensional for one image")
    if clean_indices.numel() == 0:
        return float("nan")
    return float(torch.isin(clean_indices, attack_indices).float().mean().item())


def foreground_query_fraction(components: Dict[str, Any], gt_boxes: np.ndarray) -> float:
    """Fraction of selected query anchors whose centers fall inside any GT box."""
    indices = components["topk_ind"][0]
    anchors = torch.sigmoid(components["anchors"][0, indices, :2]).detach().cpu().numpy()
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if len(gt) == 0 or len(anchors) == 0:
        return 0.0
    inside_x = (anchors[:, 0, None] >= gt[None, :, 0]) & (anchors[:, 0, None] <= gt[None, :, 2])
    inside_y = (anchors[:, 1, None] >= gt[None, :, 1]) & (anchors[:, 1, None] <= gt[None, :, 3])
    return float((inside_x & inside_y).any(axis=1).mean())


def _scale_name(index: int, shapes: List[List[int]]) -> str:
    cursor = 0
    for level, (height, width) in enumerate(shapes):
        next_cursor = cursor + int(height) * int(width)
        if index < next_cursor:
            return ("S3", "S4", "S5")[level] if level < 3 else f"S{level + 3}"
        cursor = next_cursor
    raise IndexError(f"Encoder candidate index {index} exceeds pyramid size {cursor}")


def evaluate_decoded_image(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    query_indices: torch.Tensor,
    spatial_shapes: List[List[int]],
    gt: Dict[str, Any],
    target_class: int = CAUSAL_DEFAULT_TARGET_CLASS,
    score_threshold: float = CAUSAL_SCORE_THRESHOLD,
    max_detections: int = CAUSAL_MAX_DETECTIONS,
) -> Dict[str, Any]:
    """Apply one-query/one-label operational postprocessing and strict matching."""
    if logits.ndim != 2 or pred_boxes.ndim != 2 or query_indices.ndim != 1:
        raise ValueError("Expected unbatched [Q,C], [Q,4], and [Q] tensors")
    probs = torch.sigmoid(logits.detach().float())
    scores, labels = probs.max(dim=-1)
    order = torch.argsort(scores, descending=True)[:max_detections]
    keep = order[scores[order] >= score_threshold]
    boxes = box_cxcywh_to_xyxy(pred_boxes.detach().float()).clamp(0.0, 1.0)

    boxes_np = boxes[keep].cpu().numpy().astype(np.float64)
    scores_np = scores[keep].cpu().numpy().astype(np.float64)
    labels_np = labels[keep].cpu().numpy().astype(np.int64)
    gt_boxes = np.asarray(gt.get("boxes_xyxy", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
    gt_labels = np.asarray(gt.get("labels", np.zeros((0,), dtype=np.int64)), dtype=np.int64)
    matched = match_detections_against_gt(
        boxes_np, scores_np, labels_np, gt_boxes, gt_labels,
        target_cls=target_class,
        iou_thresh=CAUSAL_IOU_MATCH_THRESHOLD,
        phantom_iou_max=CAUSAL_PHANTOM_IOU_MAX,
    )

    target_gt = gt_boxes[gt_labels == target_class]
    target_predictions = np.flatnonzero(labels_np == target_class)
    phantom_levels = {"S3": 0, "S4": 0, "S5": 0}
    for pred_position in target_predictions:
        max_iou = 0.0
        if len(target_gt):
            from paper_2_phantom_fabrication.core.coco_gt import compute_iou_matrix
            max_iou = float(compute_iou_matrix(boxes_np[pred_position:pred_position + 1], target_gt).max())
        if max_iou < 0.30:
            query_pos = int(keep[pred_position].item())
            source_index = int(query_indices[query_pos].item())
            level = _scale_name(source_index, spatial_shapes)
            if level in phantom_levels:
                phantom_levels[level] += 1

    return {
        "phantoms": int(matched["phantoms"]),
        "asr_1": int(matched["is_asr_1"]),
        "asr_3": int(matched["is_asr_3"]),
        "active": int(matched["active"]),
        "tp": int(matched["tp"]),
        "fp": int(matched["fp"]),
        "precision_pct": float(matched["precision"]),
        "recall_pct": float(matched["recall"]),
        "phantoms_by_scale": phantom_levels,
    }


def run_factorial_interventions(
    model: torch.nn.Module,
    clean_components: Dict[str, Any],
    attack_components: Dict[str, Any],
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Run the 2x2 design plus top-K-index controls modeled on Paper 1.

    ``memory_only_index`` fixes clean selected anchor indices while taking
    query content/reference coordinates and cross-attention memory from the
    attacked image. ``query_only_index`` performs the converse intervention.
    """
    clean = {
        "logits": clean_components["native_logits"],
        "pred_boxes": clean_components["native_pred_boxes"],
    }
    attack = {
        "logits": attack_components["native_logits"],
        "pred_boxes": attack_components["native_pred_boxes"],
    }
    clean_indices = clean_components["topk_ind"]
    attack_indices = attack_components["topk_ind"]
    attacked_queries_at_clean_indices = _gather_query_state(attack_components, clean_indices)
    clean_queries_at_attack_indices = _gather_query_state(clean_components, attack_indices)
    return {
        "clean": clean,
        "attack": attack,
        "memory_only": run_decoder_from_components(model, clean_components, attack_components),
        "memory_only_index": run_decoder_from_components(
            model, attacked_queries_at_clean_indices, attack_components,
        ),
        "query_only": run_decoder_from_components(model, attack_components, clean_components),
        "query_only_index": run_decoder_from_components(
            model, clean_queries_at_attack_indices, clean_components,
        ),
    }


def _gather_query_state(
    components: Dict[str, Any],
    indices: torch.Tensor,
) -> Dict[str, Any]:
    """Select query priors at externally specified encoder indices."""
    gather_boxes = indices.unsqueeze(-1).expand(-1, -1, components["enc_outputs_coord_logits"].shape[-1])
    references = components["enc_outputs_coord_logits"].gather(1, gather_boxes).detach()
    if components["learn_initial_query"]:
        target = components["target"]
    else:
        gather_memory = indices.unsqueeze(-1).expand(-1, -1, components["output_memory"].shape[-1])
        target = components["output_memory"].gather(1, gather_memory).detach()
    return {
        **components,
        "target": target,
        "init_reference_points": references,
        "topk_ind": indices.detach(),
    }
