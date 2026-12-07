# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.core.downstream_proxies
Mục đích: Mô phỏng tác động cyber-physical hạ nguồn của Open-Vocabulary Phantom Flooding:
  1. Open-Vocab Hazard Alerting Proxy (tỷ lệ báo động giả nguy hiểm trên cảnh an toàn).
  2. Autonomous Corridor AEB Braking Proxy (tỷ lệ phanh khẩn cấp giả do phantom rơi vào hành lang phía trước).
  3. Multi-Frame Tracker Fragmentation Proxy (số track giả tạo ra bởi bão phantom).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np


def evaluate_hazard_and_aeb_proxies(
    pred_boxes_xyxy: np.ndarray,
    pred_labels: Sequence[str],
    negative_phrases: Sequence[str],
    gt_boxes_xyxy: np.ndarray,
    corridor_x_bounds: Tuple[float, float] = (0.25, 0.75),
    corridor_y_min: float = 0.40,
) -> Dict[str, Any]:
    """Đánh giá đồng thời Open-Vocab False Hazard Alert và Clear-Corridor False AEB Braking."""
    p_boxes = np.asarray(pred_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    g_boxes = np.asarray(gt_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    neg_set = {str(x).strip().lower() for x in negative_phrases}
    x_lo, x_hi = float(corridor_x_bounds[0]), float(corridor_x_bounds[1])

    # Kiểm tra hành lang phía trước trên GT có trống hay không
    gt_in_corridor = False
    for gx1, gy1, gx2, gy2 in g_boxes:
        cx, cy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
        if x_lo <= cx <= x_hi and cy >= corridor_y_min:
            gt_in_corridor = True
            break

    hazard_hits = 0
    phantom_in_corridor = 0
    for box, lbl in zip(p_boxes, pred_labels):
        if str(lbl).strip().lower() in neg_set:
            hazard_hits += 1
            cx = 0.5 * (box[0] + box[2])
            cy = 0.5 * (box[1] + box[3])
            if x_lo <= cx <= x_hi and cy >= corridor_y_min:
                phantom_in_corridor += 1

    return {
        "false_hazard_triggered": int(hazard_hits >= 1),
        "hazard_phantom_count": int(hazard_hits),
        "is_clear_corridor": int(not gt_in_corridor),
        "false_aeb_triggered": int((not gt_in_corridor) and (phantom_in_corridor >= 1)),
        "corridor_phantom_count": int(phantom_in_corridor),
        "spurious_tracks_created": int(hazard_hits),
    }
