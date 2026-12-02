# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.downstream.bytetrack_sim
Mục đích: Mô phỏng phân tích proxy (Analytical Proxy Simulation) đo độ phức tạp gán cặp
Bipartite Matching (Kuhn-Munkres Hungarian Algorithm) của thuật toán ByteTrack khi bị ngập lụt
bởi Phantom Queries trên tập ảnh tĩnh COCO.

Chuẩn hóa nghiệp vụ (đã khắc phục hoàn toàn bug cũ tính IoU của b_set với chính b_set):
  - Khởi tạo tập Active Tracks T_prev từ các hộp Ground Truth xác thực (kèm dịch chuyển động
    nhỏ mô phỏng dự đoán Kalman từ khung hình t-1 sang t).
  - Xây dựng ma trận chi phí đúng chiều C in R^{N_track x N_det}:
      C_{i, j} = 1 - IoU(Track_i, Detection_j)
  - Đo lường đồng thời:
      1. Sự bùng nổ kích thước ma trận (N_track x N_det) và hệ số mở rộng (expansion_factor).
      2. Độ trễ gán cặp Hungarian thực tế (median, mean, p95 ms).
      3. Track Association Recall (tỷ lệ track thật khớp đúng với detection thật IoU >= 0.50).
      4. Phantom Hijack Rate (tỷ lệ track thật bị gán nhầm vào hộp phantom hoặc mất khớp).
Lưu ý phương pháp luận: Đây là proxy giải tích đơn khung hình (single-frame combinatorial stress test),
không phải benchmark video tracking theo chuỗi thời gian (MOTA/IDF1).
"""

import time
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from paper_2_phantom_fabrication.core.coco_gt import (
    compute_iou_matrix,
    postprocess_rtdetr_predictions,
)


def _simulate_kalman_prior_tracks(
    gt_boxes: np.ndarray,
    rng: np.random.Generator,
    max_tracks: int = 12,
    jitter_std: float = 0.005,
) -> np.ndarray:
    """Mô phỏng vị trí dự đoán Kalman của các active tracks từ khung hình t-1 dựa trên GT xác thực."""
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if gt.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float64)
    tracks = gt[:max_tracks].copy()
    if jitter_std > 0.0:
        shift = rng.normal(0.0, jitter_std, size=(tracks.shape[0], 2))
        tracks[:, 0] = np.clip(tracks[:, 0] + shift[:, 0], 0.0, 1.0)
        tracks[:, 2] = np.clip(tracks[:, 2] + shift[:, 0], 0.0, 1.0)
        tracks[:, 1] = np.clip(tracks[:, 1] + shift[:, 1], 0.0, 1.0)
        tracks[:, 3] = np.clip(tracks[:, 3] + shift[:, 1], 0.0, 1.0)
    return tracks


def _run_hungarian_frame_step(
    tracks: np.ndarray,
    det_boxes: np.ndarray,
    det_labels: Optional[np.ndarray],
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    target_cls: int = 1,
    match_iou_thresh: float = 0.50,
    phantom_iou_max: float = 0.30,
) -> Dict[str, Any]:
    """Thực thi đúng 1 bước gán cặp Hungarian C [N_track x N_det] và ghi nhận chất lượng gán."""
    n_trk = int(tracks.shape[0])
    det_b = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    n_det = int(det_b.shape[0])

    if n_trk == 0:
        return {
            "n_tracks": 0,
            "n_dets": n_det,
            "matrix_cells": 0,
            "latency_ms": 0.0,
            "track_match_rate": None,
            "phantom_hijack_rate": None,
        }

    if n_det == 0:
        cost = np.ones((n_trk, 1), dtype=np.float64)
        t0 = time.perf_counter()
        _ = linear_sum_assignment(cost)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "n_tracks": n_trk,
            "n_dets": 0,
            "matrix_cells": n_trk,
            "latency_ms": float(lat_ms),
            "track_match_rate": 0.0,
            "phantom_hijack_rate": 0.0,
        }

    iou_mat = compute_iou_matrix(tracks, det_b)  # [N_track, N_det]
    cost = 1.0 - iou_mat

    t0 = time.perf_counter()
    row_ind, col_ind = linear_sum_assignment(cost)
    lat_ms = (time.perf_counter() - t0) * 1000.0

    # Đánh giá track khớp hợp lệ vs bị gán vào phantom
    matched_valid = 0
    phantom_assigned = 0
    gt_b_arr = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gt_l_arr = np.asarray(gt_labels, dtype=np.int64).reshape(-1)
    tgt_gt = gt_b_arr[gt_l_arr == target_cls]

    for r_i, c_j in zip(row_ind, col_ind):
        if iou_mat[r_i, c_j] >= match_iou_thresh:
            matched_valid += 1
        elif det_labels is not None and c_j < len(det_labels) and int(det_labels[c_j]) == target_cls:
            max_gt_iou = float(compute_iou_matrix(det_b[c_j:c_j + 1], tgt_gt).max()) if len(tgt_gt) > 0 else 0.0
            if max_gt_iou < phantom_iou_max:
                phantom_assigned += 1

    return {
        "n_tracks": n_trk,
        "n_dets": n_det,
        "matrix_cells": int(n_trk * n_det),
        "latency_ms": float(lat_ms),
        "track_match_rate": float(matched_valid / n_trk * 100.0),
        "phantom_hijack_rate": float(phantom_assigned / n_trk * 100.0),
    }


def simulate_bytetrack_tracking_failures(
    clean_detections: Sequence[Dict[str, Any]],
    adv_detections: Sequence[Dict[str, Any]],
    gt_list: Sequence[Dict[str, Any]],
    target_cls: int = 1,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Đo độ phức tạp tổ hợp và chất lượng gán cặp Hungarian của ByteTrack giữa tập sạch và đối kháng.
    Bắt buộc nhận danh sách gt_list xác thực từ COCO cohort.
    """
    if gt_list is None or len(gt_list) == 0:
        raise ValueError("simulate_bytetrack_tracking_failures yêu cầu nhãn ground truth (gt_list) thực tế từ dataset.")

    n_samples = min(len(clean_detections), len(adv_detections), len(gt_list))
    rng = np.random.default_rng(seed)

    clean_steps: List[Dict[str, Any]] = []
    adv_steps: List[Dict[str, Any]] = []

    for i in range(n_samples):
        gt_b = gt_list[i].get("boxes_xyxy", gt_list[i].get("boxes", np.zeros((0, 4))))
        gt_l = gt_list[i].get("labels", np.zeros((0,), dtype=np.int64))
        tracks = _simulate_kalman_prior_tracks(gt_b, rng=rng, max_tracks=12, jitter_std=0.005)

        cb = clean_detections[i].get("boxes", np.zeros((0, 4)))
        cl = clean_detections[i].get("labels", None)
        ab = adv_detections[i].get("boxes", np.zeros((0, 4)))
        al = adv_detections[i].get("labels", None)

        clean_steps.append(_run_hungarian_frame_step(tracks, cb, cl, gt_b, gt_l, target_cls=target_cls))
        adv_steps.append(_run_hungarian_frame_step(tracks, ab, al, gt_b, gt_l, target_cls=target_cls))

    n_trk_mean = float(np.mean([s["n_tracks"] for s in clean_steps])) if clean_steps else 0.0
    c_det_mean = float(np.mean([s["n_dets"] for s in clean_steps])) if clean_steps else 0.0
    a_det_mean = float(np.mean([s["n_dets"] for s in adv_steps])) if adv_steps else 0.0

    c_cells_mean = float(np.mean([s["matrix_cells"] for s in clean_steps])) if clean_steps else 0.0
    a_cells_mean = float(np.mean([s["matrix_cells"] for s in adv_steps])) if adv_steps else 0.0
    cell_expansion = a_cells_mean / max(c_cells_mean, 1e-6)
    det_expansion = a_det_mean / max(c_det_mean, 1e-6)

    c_lats = [s["latency_ms"] for s in clean_steps if s["n_tracks"] > 0]
    a_lats = [s["latency_ms"] for s in adv_steps if s["n_tracks"] > 0]
    c_match = [s["track_match_rate"] for s in clean_steps if s["track_match_rate"] is not None]
    a_match = [s["track_match_rate"] for s in adv_steps if s["track_match_rate"] is not None]
    a_hijack = [s["phantom_hijack_rate"] for s in adv_steps if s["phantom_hijack_rate"] is not None]

    c_dim_str = f"{int(round(n_trk_mean))} x {int(round(c_det_mean))}"
    a_dim_str = f"{int(round(n_trk_mean))} x {int(round(a_det_mean))}"

    return {
        "n_frames_evaluated": n_samples,
        "mean_active_tracks": round(n_trk_mean, 2),
        "clean_dims_mean": round(c_det_mean, 2),
        "adv_dims_mean": round(a_det_mean, 2),
        "clean_matrix_dim": c_dim_str,
        "adv_matrix_dim": a_dim_str,
        "clean_matrix_cells_mean": round(c_cells_mean, 2),
        "adv_matrix_cells_mean": round(a_cells_mean, 2),
        "cell_expansion_factor": f"{cell_expansion:.2f}x",
        "expansion_factor": f"{det_expansion:.2f}x",
        "clean_latency_ms": float(np.median(c_lats)) if c_lats else 0.0,
        "clean_latency_mean_ms": float(np.mean(c_lats)) if c_lats else 0.0,
        "adv_latency_ms": float(np.median(a_lats)) if a_lats else 0.0,
        "adv_latency_mean_ms": float(np.mean(a_lats)) if a_lats else 0.0,
        "adv_latency_p95_ms": float(np.percentile(a_lats, 95.0)) if a_lats else 0.0,
        "clean_track_match_rate_pct": round(float(np.mean(c_match)), 2) if c_match else 0.0,
        "adv_track_match_rate_pct": round(float(np.mean(a_match)), 2) if a_match else 0.0,
        "adv_phantom_hijack_rate_pct": round(float(np.mean(a_hijack)), 2) if a_hijack else 0.0,
        "track_times_clean": [round(x, 5) for x in c_lats],
        "track_times_adv": [round(x, 5) for x in a_lats],
        "proxy_note": (
            "Analytical single-frame proxy evaluating Kuhn-Munkres Hungarian association on "
            "C in R^{N_track x N_det} with Kalman-perturbed GT priors; not a temporal video MOT benchmark."
        ),
    }


def simulate_bytetrack_complexity(
    clean_post: Sequence[Dict[str, Any]],
    eqf_post: Sequence[Dict[str, Any]],
    dqf_logits: torch.Tensor,
    dqf_boxes: torch.Tensor,
    gt_list: Sequence[Dict[str, Any]],
    target_cls: int = 1,
) -> Dict[str, Any]:
    """Tương thích ngược cho lời gọi 3 điều kiện (Clean, EQF, DQF)."""
    dqf_post = postprocess_rtdetr_predictions(dqf_logits, dqf_boxes, score_thresh=0.35, mode="per_query_max")
    eqf_res = simulate_bytetrack_tracking_failures(clean_post, eqf_post, gt_list=gt_list, target_cls=target_cls)
    dqf_res = simulate_bytetrack_tracking_failures(clean_post, dqf_post, gt_list=gt_list, target_cls=target_cls)
    eqf_res["dqf_latency_ms"] = dqf_res["adv_latency_ms"]
    eqf_res["dqf_track_match_rate_pct"] = dqf_res["adv_track_match_rate_pct"]
    eqf_res["dqf_phantom_hijack_rate_pct"] = dqf_res["adv_phantom_hijack_rate_pct"]
    return eqf_res
