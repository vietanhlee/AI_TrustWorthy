# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.downstream.aeb_simulation
Mục đích: Mô phỏng phân tích proxy hình học chiếu 3D Pinhole Camera (Analytical Inverse Perspective Projection Proxy)
và đo lường rủi ro phanh khẩn cấp tự động (Phantom Emergency Braking Risk).

Cải tiến khoa học (khắc phục hoàn toàn điểm yếu baseline 95% trên ảnh COCO tổng quát):
  Thay vì chỉ đếm "bất kỳ box nào nằm trong hành lang" (khiến ảnh COCO sạch vốn đã ~95%),
  module tách bạch 3 chỉ số rõ ràng:
    1. `all_detections_corridor_rate`: Tỷ lệ khung hình có ít nhất 1 box (bất kể thật hay giả) trong hành lang.
    2. `phantom_only_corridor_rate`: Tỷ lệ khung hình có ít nhất 1 PHANTOM NGHIÊM NGẶT (IoU < 0.30 với mọi GT)
       rơi vào hành lang phanh nguy hiểm (|y_lat| <= 1.8m, d_long <= 28m).
    3. `clear_corridor_false_braking_rate`: Chỉ xét riêng tập khung hình mà ảnh SẠCH có hành lang 28m
       HOÀN TOÀN TRỐNG (không có vật thể thật nào trong hành lang) -> đo đúng tỷ lệ phanh giả thuần túy!
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from paper_2_phantom_fabrication.core.coco_gt import postprocess_rtdetr_predictions
from paper_2_phantom_fabrication.core.geometry_telemetry import extract_strict_phantom_boxes


@dataclass
class AEBGeometryConfig:
    """Cấu hình hình học Pinhole Camera và kịch bản động học đường cao tốc chuẩn."""
    h_cam: float = 1.3
    f_y: float = 700.0
    v_0: float = 0.5
    img_size: float = 640.0
    corridor_half_width: float = 1.8
    v_ego: float = 20.0
    critical_ttc: float = 1.4

    @property
    def critical_distance_m(self) -> float:
        return self.v_ego * self.critical_ttc  # 28.0 m


def project_boxes_to_ground_plane(
    boxes_xyxy: np.ndarray,
    config: Optional[AEBGeometryConfig] = None,
    h_cam: Optional[float] = None,
    f_y: Optional[float] = None,
    v_0: Optional[float] = None,
    img_size: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chiếu đáy hộp 2D (xyxy chuẩn hóa [0, 1]) xuống mặt phẳng đường 3D (d_long, y_lat)."""
    cfg = config if config is not None else AEBGeometryConfig()
    h = h_cam if h_cam is not None else cfg.h_cam
    fy = f_y if f_y is not None else cfg.f_y
    v0 = v_0 if v_0 is not None else cfg.v_0
    sz = img_size if img_size is not None else cfg.img_size

    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    u_b = (boxes[:, 0] + boxes[:, 2]) * 0.5
    v_b = boxes[:, 3]
    valid = v_b > (v0 + 0.01)
    if not np.any(valid):
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    v_valid = v_b[valid]
    u_valid = u_b[valid]
    d_long = (h * fy) / ((v_valid - v0) * sz)
    y_lat = d_long * ((u_valid - 0.5) * sz) / fy
    return d_long, y_lat


def _frame_has_corridor_hazard(
    boxes_xyxy: np.ndarray,
    d_max: float,
    cfg: AEBGeometryConfig,
) -> bool:
    """Kiểm tra có ít nhất 1 hộp rơi vào hành lang (|y_lat| <= corridor_half_width, d_long <= d_max)."""
    d_long, y_lat = project_boxes_to_ground_plane(boxes_xyxy, config=cfg)
    if d_long.size == 0:
        return False
    in_corridor = np.abs(y_lat) <= cfg.corridor_half_width
    return bool(np.any(in_corridor & (d_long <= d_max)))


def compute_aeb_curve(
    postprocessed_list: Sequence[Dict[str, Any]],
    dists_grid: np.ndarray,
    config: Optional[AEBGeometryConfig] = None,
    h_cam: Optional[float] = None,
    f_y: Optional[float] = None,
    v_0: Optional[float] = None,
    img_size: Optional[float] = None,
    corridor_half_width: Optional[float] = None,
) -> List[float]:
    """Tính tỷ lệ khung hình (%) có ít nhất 1 hộp nằm trong hành lang phanh tại mỗi cự ly."""
    cfg = config if config is not None else AEBGeometryConfig()
    c_width = corridor_half_width if corridor_half_width is not None else cfg.corridor_half_width

    n_frames = len(postprocessed_list)
    if n_frames == 0:
        return [0.0 for _ in dists_grid]

    hazard_counts = np.zeros(len(dists_grid), dtype=np.float64)
    for p in postprocessed_list:
        boxes = p.get("boxes", np.zeros((0, 4)))
        if len(boxes) == 0:
            continue
        d_long, y_lat = project_boxes_to_ground_plane(
            boxes, config=cfg, h_cam=h_cam, f_y=f_y, v_0=v_0, img_size=img_size
        )
        if len(d_long) == 0:
            continue
        in_corridor = np.abs(y_lat) <= c_width
        if not np.any(in_corridor):
            continue
        d_corridor = d_long[in_corridor]
        for d_idx, d_max in enumerate(dists_grid):
            if np.any(d_corridor <= d_max):
                hazard_counts[d_idx] += 1

    return (hazard_counts / float(n_frames) * 100.0).tolist()


def _extract_phantom_only_detections(
    detections_list: Sequence[Dict[str, Any]],
    gt_list: Sequence[Dict[str, Any]],
    target_cls: int = 1,
    phantom_iou_max: float = 0.30,
) -> List[Dict[str, np.ndarray]]:
    """Lọc giữ duy nhất các hộp Phantom nghiêm ngặt (lớp mục tiêu, IoU < 0.30 với mọi GT)."""
    out: List[Dict[str, np.ndarray]] = []
    n_items = min(len(detections_list), len(gt_list))
    for i in range(n_items):
        det = detections_list[i]
        gt = gt_list[i]
        boxes = np.asarray(det.get("boxes", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
        labels = np.asarray(det.get("labels", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
        scores = np.asarray(det.get("scores", np.zeros((0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        gt_b = np.asarray(gt.get("boxes_xyxy", gt.get("boxes", np.zeros((0, 4)))), dtype=np.float64).reshape(-1, 4)
        gt_l = np.asarray(gt.get("labels", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
        p_idx = extract_strict_phantom_boxes(
            boxes, labels, gt_b, gt_l, target_cls=target_cls, phantom_iou_max=phantom_iou_max
        )
        out.append({
            "boxes": boxes[p_idx],
            "scores": scores[p_idx] if len(scores) == len(boxes) else np.zeros((len(p_idx),)),
            "labels": labels[p_idx],
        })
    return out


def simulate_aeb_braking_events(
    clean_detections: Sequence[Dict[str, Any]],
    adv_detections: Sequence[Dict[str, Any]],
    dists_grid: Optional[np.ndarray] = None,
    config: Optional[AEBGeometryConfig] = None,
    gt_list: Optional[Sequence[Dict[str, Any]]] = None,
    target_cls: int = 1,
) -> Dict[str, Any]:
    """
    Mô phỏng AEB giữa tập sạch và đối kháng, khóa chuẩn xác mốc 28.0m (TTC=1.4s).
    Khi có `gt_list`, tính thêm 2 chỉ số phân tách khoa học:
      - `phantom_only_corridor_rate_28m`: chỉ tính hộp phantom thuần túy rơi vào hành lang.
      - `clear_corridor_false_braking_rate_28m`: chỉ tính trên khung hình sạch có hành lang trống.
    """
    cfg = config if config is not None else AEBGeometryConfig()
    if dists_grid is None:
        dists_grid = np.linspace(10, 80, 36)

    clean_curve = compute_aeb_curve(clean_detections, dists_grid, config=cfg)
    adv_curve = compute_aeb_curve(adv_detections, dists_grid, config=cfg)

    dists_arr = np.asarray(dists_grid, dtype=np.float64)
    idx_28m = int(np.argmin(np.abs(dists_arr - cfg.critical_distance_m)))
    actual_eval_dist = float(dists_arr[idx_28m])

    clean_28m = float(clean_curve[idx_28m])
    adv_28m = float(adv_curve[idx_28m])

    result: Dict[str, Any] = {
        "clean_risk_28m": round(clean_28m, 2),
        "adv_risk_28m": round(adv_28m, 2),
        "dqf_risk_28m": round(adv_28m, 2),
        "evaluated_stopping_distance_m": actual_eval_dist,
        "target_critical_distance_m": cfg.critical_distance_m,
        "distance_grid_m": dists_arr.tolist(),
        "aeb_curve_clean": clean_curve,
        "aeb_curve_adv": adv_curve,
        "aeb_curve_dqf": adv_curve,
        "geometry_config": asdict(cfg),
        "proxy_note": (
            "Stylized single-frame monocam inverse perspective projection proxy on static COCO scenes; "
            "does not represent temporal video tracking or multimodal radar/LiDAR sensor fusion."
        ),
    }

    if gt_list is not None and len(gt_list) > 0:
        clean_pht_only = _extract_phantom_only_detections(clean_detections, gt_list, target_cls=target_cls)
        adv_pht_only = _extract_phantom_only_detections(adv_detections, gt_list, target_cls=target_cls)
        clean_pht_curve = compute_aeb_curve(clean_pht_only, dists_arr, config=cfg)
        adv_pht_curve = compute_aeb_curve(adv_pht_only, dists_arr, config=cfg)

        # Chỉ xét khung hình sạch có hành lang 28m hoàn toàn trống
        n_items = min(len(clean_detections), len(adv_pht_only))
        clear_indices = [
            i for i in range(n_items)
            if not _frame_has_corridor_hazard(clean_detections[i].get("boxes", np.zeros((0, 4))), actual_eval_dist, cfg)
        ]
        if clear_indices:
            false_brakes = sum(
                1 for i in clear_indices
                if _frame_has_corridor_hazard(adv_pht_only[i]["boxes"], actual_eval_dist, cfg)
            )
            clear_false_rate = round(false_brakes / len(clear_indices) * 100.0, 2)
        else:
            clear_false_rate = None

        result.update({
            "clean_phantom_only_risk_28m": round(float(clean_pht_curve[idx_28m]), 2),
            "adv_phantom_only_risk_28m": round(float(adv_pht_curve[idx_28m]), 2),
            "aeb_curve_clean_phantom_only": clean_pht_curve,
            "aeb_curve_adv_phantom_only": adv_pht_curve,
            "n_clean_clear_corridor_frames": len(clear_indices),
            "clear_corridor_false_braking_rate_28m": clear_false_rate,
        })

    return result


def simulate_aeb_impact(
    clean_post: Sequence[Dict[str, Any]],
    eqf_post: Sequence[Dict[str, Any]],
    dqf_logits: torch.Tensor,
    dqf_boxes: torch.Tensor,
    dists_grid: Optional[np.ndarray] = None,
    config: Optional[AEBGeometryConfig] = None,
    gt_list: Optional[Sequence[Dict[str, Any]]] = None,
    target_cls: int = 1,
) -> Dict[str, Any]:
    """Tương thích ngược cho mô phỏng 3 điều kiện Clean, EQF, DQF."""
    dqf_post = postprocess_rtdetr_predictions(dqf_logits, dqf_boxes, score_thresh=0.35, mode="per_query_max")
    eqf_res = simulate_aeb_braking_events(clean_post, eqf_post, dists_grid=dists_grid, config=config, gt_list=gt_list, target_cls=target_cls)
    dqf_res = simulate_aeb_braking_events(clean_post, dqf_post, dists_grid=dists_grid, config=config, gt_list=gt_list, target_cls=target_cls)
    eqf_res["eqf_risk_28m"] = eqf_res["adv_risk_28m"]
    eqf_res["dqf_risk_28m"] = dqf_res["adv_risk_28m"]
    eqf_res["aeb_curve_eqf"] = eqf_res["aeb_curve_adv"]
    eqf_res["aeb_curve_dqf"] = dqf_res["aeb_curve_adv"]
    if "adv_phantom_only_risk_28m" in dqf_res:
        eqf_res["eqf_phantom_only_risk_28m"] = eqf_res["adv_phantom_only_risk_28m"]
        eqf_res["dqf_phantom_only_risk_28m"] = dqf_res["adv_phantom_only_risk_28m"]
    return eqf_res
