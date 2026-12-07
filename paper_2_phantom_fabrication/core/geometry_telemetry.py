# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.core.geometry_telemetry
Mục đích: Đo lường hình học đồng tâm đa tỷ lệ (Concentric Multi-Scale Geometry Telemetry)
trên các bounding box phantom ở đầu ra Decoder (sau toàn bộ các tầng Deformable Decoder refine).

Giải quyết trực tiếp yêu cầu kiểm chứng cơ chế hình học:
  1. Đo trực tiếp cặp phantom (i < j) trong cùng một khung hình:
     - Khoảng cách tâm chuẩn hóa: D_center = ||c_i - c_j||_2
     - Intersection-over-Union: IoU(B_i, B_j)
     - Intersection-over-Min-Area (Containment): IoMin(B_i, B_j) = Area(A ∩ B) / min(Area(A), Area(B))
     - Tỷ số diện tích (Scale Ratio): R_area = max(Area_i, Area_j) / min(Area_i, Area_j)
  2. Phân loại trực tiếp từng cặp co-located (D_center < d_thresh):
     - Tỷ lệ cặp đồng tâm nhưng IoU thấp (D < 0.15 & IoU < 0.25) -> Vùng mù của IoU-NMS.
     - Tỷ lệ cặp đồng tâm có IoU cao (D < 0.15 & IoU >= 0.50) -> Phần mà IoU-NMS lẽ ra bắt được.
     - Tỷ lệ cặp đồng tâm có Containment cao (D < 0.15 & IoMin >= 0.50) -> Khẳng định cấu trúc lồng nhau.
  3. Đối chiếu giữa nguồn gốc tầng đặc trưng Encoder (S3/S4/S5) và diện tích box thực tế sau Decoder refine,
     tách bạch rõ ảnh hưởng của anchor khởi tạo encoder với biến dạng refined box ở decoder.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from paper_2_phantom_fabrication.core.coco_gt import compute_iou_matrix


def _scale_name_from_anchor_idx(
    anchor_idx: int,
    spatial_shapes: Optional[Sequence[Tuple[int, int]]] = None,
) -> str:
    """Ánh xạ chỉ số anchor (0..8399 ở 640x640) sang tầng đặc trưng S3/S4/S5."""
    shapes = list(spatial_shapes) if spatial_shapes else [(80, 80), (40, 40), (20, 20)]
    cursor = 0
    for level_idx, (h, w) in enumerate(shapes):
        next_cursor = cursor + int(h) * int(w)
        if anchor_idx < next_cursor:
            return ("S3", "S4", "S5")[level_idx] if level_idx < 3 else f"S{level_idx + 3}"
        cursor = next_cursor
    return "S5"


def extract_strict_phantom_boxes(
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    gt_boxes_xyxy: np.ndarray,
    gt_labels: np.ndarray,
    target_cls: int = 1,
    phantom_iou_max: float = 0.30,
) -> np.ndarray:
    """Trả về mảng chỉ số của các hộp dự đoán là Phantom nghiêm ngặt (lớp mục tiêu, IoU < 0.30 với mọi GT lớp đó)."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    lbls = np.asarray(labels, dtype=np.int64).reshape(-1)
    gt_b = np.asarray(gt_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    gt_l = np.asarray(gt_labels, dtype=np.int64).reshape(-1)

    target_pred_idx = np.flatnonzero(lbls == target_cls)
    if target_pred_idx.size == 0:
        return np.zeros((0,), dtype=np.int64)

    target_gt_boxes = gt_b[gt_l == target_cls]
    if target_gt_boxes.shape[0] == 0:
        return target_pred_idx

    iou_mat = compute_iou_matrix(boxes[target_pred_idx], target_gt_boxes)
    max_iou = iou_mat.max(axis=1)
    return target_pred_idx[max_iou < phantom_iou_max]


def compute_pairwise_phantom_geometry(
    detections_list: Sequence[Dict[str, Any]],
    gt_list: Sequence[Dict[str, Any]],
    target_cls: int = 1,
    phantom_iou_max: float = 0.30,
    center_dist_thresh: float = 0.15,
    anchor_indices_list: Optional[Sequence[Optional[np.ndarray]]] = None,
    spatial_shapes: Optional[Sequence[Tuple[int, int]]] = None,
    max_points_stored: int = 4000,
) -> Dict[str, Any]:
    """
    Tính toán toàn diện phân phối hình học cặp phantom và đối chiếu tầng Encoder vs diện tích Decoder
    trên toàn bộ tập ảnh.
    """
    all_center_dists: List[float] = []
    all_ious: List[float] = []
    all_iomins: List[float] = []
    all_area_ratios: List[float] = []
    all_pair_same_level: List[int] = []   # 1=same-level, 0=cross-level, -1=unknown
    all_pair_level_keys: List[str] = []   # e.g. "S5-S5", "S4-S5", "unknown"

    decoder_areas_by_level: Dict[str, List[float]] = {"S3": [], "S4": [], "S5": []}
    per_image_geometry: List[Dict[str, Any]] = []

    n_imgs = min(len(detections_list), len(gt_list))
    for i in range(n_imgs):
        det = detections_list[i]
        gt = gt_list[i]
        boxes = np.asarray(det.get("boxes", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
        labels = np.asarray(det.get("labels", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
        gt_b = np.asarray(gt.get("boxes_xyxy", gt.get("boxes", np.zeros((0, 4)))), dtype=np.float64).reshape(-1, 4)
        gt_l = np.asarray(gt.get("labels", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)

        p_idx = extract_strict_phantom_boxes(
            boxes, labels, gt_b, gt_l, target_cls=target_cls, phantom_iou_max=phantom_iou_max
        )
        p_boxes = boxes[p_idx]
        n_p = int(p_boxes.shape[0])

        # Ghi nhận diện tích box sau Decoder theo tầng Encoder (nếu có anchor_indices)
        phantom_levels: Optional[List[str]] = None
        if n_p > 0 and anchor_indices_list is not None and i < len(anchor_indices_list):
            anc_arr = anchor_indices_list[i]
            if anc_arr is not None and len(anc_arr) == len(boxes):
                areas_p = np.maximum(0.0, p_boxes[:, 2] - p_boxes[:, 0]) * np.maximum(0.0, p_boxes[:, 3] - p_boxes[:, 1])
                phantom_levels = []
                for local_k, orig_pos in enumerate(p_idx):
                    lvl = _scale_name_from_anchor_idx(int(anc_arr[orig_pos]), spatial_shapes)
                    phantom_levels.append(lvl)
                    if lvl in decoder_areas_by_level:
                        decoder_areas_by_level[lvl].append(float(areas_p[local_k]))

        if n_p < 2:
            per_image_geometry.append({
                "image_idx": i,
                "num_phantoms": n_p,
                "num_pairs": 0,
                "colocated_pairs": 0,
                "colocated_low_iou_pairs": 0,
                "colocated_high_iomin_pairs": 0,
                "mean_iou": None,
                "mean_iomin": None,
                "median_area_ratio": None,
            })
            continue

        centers = np.stack(
            [(p_boxes[:, 0] + p_boxes[:, 2]) * 0.5, (p_boxes[:, 1] + p_boxes[:, 3]) * 0.5],
            axis=1,
        )
        areas = np.maximum(1e-12, (p_boxes[:, 2] - p_boxes[:, 0]) * (p_boxes[:, 3] - p_boxes[:, 1]))

        diff = centers[:, None, :] - centers[None, :, :]
        dist_mat = np.sqrt(np.sum(diff ** 2, axis=-1))

        xx1 = np.maximum(p_boxes[:, None, 0], p_boxes[None, :, 0])
        yy1 = np.maximum(p_boxes[:, None, 1], p_boxes[None, :, 1])
        xx2 = np.minimum(p_boxes[:, None, 2], p_boxes[None, :, 2])
        yy2 = np.minimum(p_boxes[:, None, 3], p_boxes[None, :, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[:, None] + areas[None, :] - inter
        iou_mat = inter / np.maximum(union, 1e-12)
        min_area = np.minimum(areas[:, None], areas[None, :])
        max_area = np.maximum(areas[:, None], areas[None, :])
        iomin_mat = inter / np.maximum(min_area, 1e-12)
        ratio_mat = max_area / np.maximum(min_area, 1e-12)

        iu, ju = np.triu_indices(n_p, k=1)
        d_vec = dist_mat[iu, ju]
        iou_vec = iou_mat[iu, ju]
        iomin_vec = iomin_mat[iu, ju]
        ratio_vec = ratio_mat[iu, ju]

        all_center_dists.extend(d_vec.tolist())
        all_ious.extend(iou_vec.tolist())
        all_iomins.extend(iomin_vec.tolist())
        all_area_ratios.extend(ratio_vec.tolist())

        if phantom_levels is not None:
            for a_idx, b_idx in zip(iu.tolist(), ju.tolist()):
                la, lb = phantom_levels[a_idx], phantom_levels[b_idx]
                all_pair_same_level.append(1 if la == lb else 0)
                pair_k = f"{la}-{lb}" if la <= lb else f"{lb}-{la}"
                all_pair_level_keys.append(pair_k)
        else:
            all_pair_same_level.extend([-1] * int(d_vec.size))
            all_pair_level_keys.extend(["unknown"] * int(d_vec.size))

        coloc = d_vec < center_dist_thresh
        per_image_geometry.append({
            "image_idx": i,
            "num_phantoms": n_p,
            "num_pairs": int(d_vec.size),
            "colocated_pairs": int(np.sum(coloc)),
            "colocated_low_iou_pairs": int(np.sum(coloc & (iou_vec < 0.25))),
            "colocated_high_iomin_pairs": int(np.sum(coloc & (iomin_vec >= 0.50))),
            "mean_iou": float(np.mean(iou_vec)),
            "mean_iomin": float(np.mean(iomin_vec)),
            "median_area_ratio": float(np.median(ratio_vec)),
        })

    d_arr = np.asarray(all_center_dists, dtype=np.float64)
    iou_arr = np.asarray(all_ious, dtype=np.float64)
    iomin_arr = np.asarray(all_iomins, dtype=np.float64)
    ratio_arr = np.asarray(all_area_ratios, dtype=np.float64)

    n_pairs = int(d_arr.size)
    if n_pairs > 0:
        coloc_mask = d_arr < center_dist_thresh
        n_coloc = int(np.sum(coloc_mask))
        coloc_low_iou_pct = float(np.mean(iou_arr[coloc_mask] < 0.25) * 100.0) if n_coloc > 0 else 0.0
        coloc_nms_miss_pct = float(np.mean(iou_arr[coloc_mask] < 0.50) * 100.0) if n_coloc > 0 else 0.0
        coloc_high_iomin_pct = float(np.mean(iomin_arr[coloc_mask] >= 0.50) * 100.0) if n_coloc > 0 else 0.0
        summary = {
            "total_pairs": n_pairs,
            "colocated_pairs": n_coloc,
            "colocated_pct_of_all": round(n_coloc / n_pairs * 100.0, 2),
            "colocated_low_iou_lt025_pct": round(coloc_low_iou_pct, 2),
            "colocated_nms_miss_lt050_pct": round(coloc_nms_miss_pct, 2),
            "colocated_high_iomin_ge050_pct": round(coloc_high_iomin_pct, 2),
            "all_pairs_iou_median": round(float(np.median(iou_arr)), 4),
            "all_pairs_iomin_median": round(float(np.median(iomin_arr)), 4),
            "colocated_iou_median": round(float(np.median(iou_arr[coloc_mask])), 4) if n_coloc > 0 else None,
            "colocated_iomin_median": round(float(np.median(iomin_arr[coloc_mask])), 4) if n_coloc > 0 else None,
            "colocated_area_ratio_median": round(float(np.median(ratio_arr[coloc_mask])), 3) if n_coloc > 0 else None,
            "colocated_area_ratio_iqr": [
                round(float(np.percentile(ratio_arr[coloc_mask], 25)), 3),
                round(float(np.percentile(ratio_arr[coloc_mask], 75)), 3),
            ] if n_coloc > 0 else [None, None],
        }
    else:
        summary = {
            "total_pairs": 0,
            "colocated_pairs": 0,
            "colocated_pct_of_all": 0.0,
            "colocated_low_iou_lt025_pct": 0.0,
            "colocated_nms_miss_lt050_pct": 0.0,
            "colocated_high_iomin_ge050_pct": 0.0,
            "all_pairs_iou_median": None,
            "all_pairs_iomin_median": None,
            "colocated_iou_median": None,
            "colocated_iomin_median": None,
            "colocated_area_ratio_median": None,
            "colocated_area_ratio_iqr": [None, None],
        }

    # Subsample có kiểm soát seed để lưu JSON nhẹ mà vẫn bảo toàn phân phối chính xác cho Figure 2
    if n_pairs > max_points_stored:
        rng = np.random.default_rng(42)
        sub_idx = np.sort(rng.choice(n_pairs, size=max_points_stored, replace=False))
        stored_points = {
            "center_distances": [round(float(x), 4) for x in d_arr[sub_idx]],
            "ious": [round(float(x), 4) for x in iou_arr[sub_idx]],
            "iomins": [round(float(x), 4) for x in iomin_arr[sub_idx]],
            "area_ratios": [round(float(x), 3) for x in ratio_arr[sub_idx]],
            "subsampled_from": n_pairs,
        }
    else:
        stored_points = {
            "center_distances": [round(float(x), 4) for x in d_arr],
            "ious": [round(float(x), 4) for x in iou_arr],
            "iomins": [round(float(x), 4) for x in iomin_arr],
            "area_ratios": [round(float(x), 3) for x in ratio_arr],
            "subsampled_from": n_pairs,
        }

    # Phân phối diện tích box đầu ra Decoder theo tầng Encoder khởi tạo
    level_area_summary: Dict[str, Any] = {}
    for lvl in ("S3", "S4", "S5"):
        arr_lvl = np.asarray(decoder_areas_by_level[lvl], dtype=np.float64)
        if arr_lvl.size > 0:
            q25, med, q75 = np.percentile(arr_lvl, [25.0, 50.0, 75.0])
            level_area_summary[lvl] = {
                "count": int(arr_lvl.size),
                "mean_norm_area": round(float(np.mean(arr_lvl)), 5),
                "median_norm_area": round(float(med), 5),
                "iqr_norm_area": [round(float(q25), 5), round(float(q75), 5)],
                "median_equiv_side_px_640": round(float(np.sqrt(med) * 640.0), 1),
            }
        else:
            level_area_summary[lvl] = {"count": 0, "mean_norm_area": None, "median_norm_area": None}

    # Phân tầng cặp phantom theo same-level vs cross-level (khi có anchor_indices)
    same_arr = np.asarray(all_pair_same_level, dtype=np.int64)
    key_arr = np.asarray(all_pair_level_keys, dtype=object)

    def _summarize_subset(mask: np.ndarray) -> Dict[str, Any]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {
                "count": 0,
                "median_iou": None,
                "low_iou_lt025_pct": None,
                "nms_miss_lt050_pct": None,
                "median_iomin": None,
                "high_iomin_ge050_pct": None,
                "median_area_ratio": None,
            }
        return {
            "count": cnt,
            "median_iou": round(float(np.median(iou_arr[mask])), 4),
            "low_iou_lt025_pct": round(float(np.mean(iou_arr[mask] < 0.25) * 100.0), 2),
            "nms_miss_lt050_pct": round(float(np.mean(iou_arr[mask] < 0.50) * 100.0), 2),
            "median_iomin": round(float(np.median(iomin_arr[mask])), 4),
            "high_iomin_ge050_pct": round(float(np.mean(iomin_arr[mask] >= 0.50) * 100.0), 2),
            "median_area_ratio": round(float(np.median(ratio_arr[mask])), 3),
        }

    level_pair_stratification: Dict[str, Any] = {}
    if n_pairs > 0 and np.any(same_arr >= 0):
        coloc_mask = d_arr < center_dist_thresh
        known_mask = same_arr >= 0
        coloc_known = coloc_mask & known_mask
        n_ck = int(np.sum(coloc_known))

        same_coloc = coloc_known & (same_arr == 1)
        cross_coloc = coloc_known & (same_arr == 0)

        level_pair_stratification = {
            "colocated_total_known": n_ck,
            "colocated_same_level": {
                **_summarize_subset(same_coloc),
                "pct_of_colocated": round(float(np.sum(same_coloc)) / max(n_ck, 1) * 100.0, 2),
            },
            "colocated_cross_level": {
                **_summarize_subset(cross_coloc),
                "pct_of_colocated": round(float(np.sum(cross_coloc)) / max(n_ck, 1) * 100.0, 2),
            },
            "colocated_by_level_pair": {
                pk: {
                    **_summarize_subset(coloc_known & (key_arr == pk)),
                    "pct_of_colocated": round(
                        float(np.sum(coloc_known & (key_arr == pk))) / max(n_ck, 1) * 100.0, 2
                    ),
                }
                for pk in ("S3-S3", "S4-S4", "S5-S5", "S3-S4", "S3-S5", "S4-S5")
            },
            "all_pairs_same_level": _summarize_subset(known_mask & (same_arr == 1)),
            "all_pairs_cross_level": _summarize_subset(known_mask & (same_arr == 0)),
        }

    return {
        "summary": summary,
        "pairwise_phantom_points": stored_points,
        "encoder_level_to_decoder_area": level_area_summary,
        "level_pair_stratification": level_pair_stratification,
        "per_image_geometry": per_image_geometry,
    }
