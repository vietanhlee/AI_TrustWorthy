# -*- coding: utf-8 -*-
"""
Module: paper_7_qformer_phantom_slots.defenses.consensus_guardrail
Mục đích: Triển khai Inter-Query Consensus & ITC-ITM Discrepancy Guardrail (IQC-Guardrail)
hiệu chỉnh trên N_cal sạch độc lập + các baseline đối chiếu (Threshold Elevation, JPEG, Blur).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Dict, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from paper_7_qformer_phantom_slots.core.telemetry import compute_query_effective_rank_and_redundancy


@dataclass
class IQCCalibrationState:
    clean_slot_std_mean: float
    clean_slot_std_std: float
    clean_rank_mean: float
    clean_rank_std: float
    anomaly_threshold: float


class InterQueryConsensusGuardrail:
    """
    Giám sát bất đồng giữa các query slots (Split-Slot variance) và độ lệch giữa ITC max_q với
    kỳ vọng phân bố đồng thuận sạch.
    """

    def __init__(self, target_fpr: float = 0.05) -> None:
        self.target_fpr = float(target_fpr)
        self.state: Optional[IQCCalibrationState] = None

    @staticmethod
    def _extract_features(query_states: torch.Tensor, per_q_sim_1d: np.ndarray) -> Dict[str, float]:
        rk = compute_query_effective_rank_and_redundancy(query_states)
        slot_std = float(np.std(per_q_sim_1d))
        slot_gap = float(np.max(per_q_sim_1d) - np.median(per_q_sim_1d))
        return {
            "effective_rank": rk["effective_rank"],
            "slot_std": slot_std,
            "slot_gap": slot_gap,
        }

    def fit_calibration(self, cal_query_states: list[torch.Tensor], cal_per_q_sims: list[np.ndarray]) -> IQCCalibrationState:
        stds, ranks = [], []
        for qs, pq in zip(cal_query_states, cal_per_q_sims):
            f = self._extract_features(qs, pq)
            stds.append(f["slot_gap"])
            ranks.append(f["effective_rank"])
        st = IQCCalibrationState(
            clean_slot_std_mean=float(np.mean(stds)),
            clean_slot_std_std=float(max(1e-4, np.std(stds))),
            clean_rank_mean=float(np.mean(ranks)),
            clean_rank_std=float(max(1e-4, np.std(ranks))),
            anomaly_threshold=0.0,
        )
        self.state = st
        scores = [self.score_anomaly(qs, pq)["score"] for qs, pq in zip(cal_query_states, cal_per_q_sims)]
        st.anomaly_threshold = float(np.quantile(scores, 1.0 - self.target_fpr))
        return st

    def score_anomaly(self, query_states: torch.Tensor, per_q_sim_1d: np.ndarray) -> Dict[str, float]:
        if self.state is None:
            raise RuntimeError("Cần gọi fit_calibration() trước.")
        f = self._extract_features(query_states, per_q_sim_1d)
        z_gap = max(0.0, (f["slot_gap"] - self.state.clean_slot_std_mean) / self.state.clean_slot_std_std)
        z_rank = abs(f["effective_rank"] - self.state.clean_rank_mean) / self.state.clean_rank_std
        score = 0.65 * z_gap + 0.35 * z_rank
        return {"score": float(score), "flagged": float(score > self.state.anomaly_threshold)}


def preprocess_jpeg(img_01: torch.Tensor, quality: int = 75) -> torch.Tensor:
    arr = (img_01.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    rec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(rec).permute(2, 0, 1).contiguous()


def preprocess_blur(img_01: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    x = img_01.detach().float().unsqueeze(0)
    r = max(1, int(round(2.0 * sigma)))
    coords = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    g1d = torch.exp(-(coords ** 2) / (2.0 * max(0.1, sigma) ** 2))
    g1d = g1d / g1d.sum()
    kernel = torch.outer(g1d, g1d).view(1, 1, 2 * r + 1, 2 * r + 1).repeat(3, 1, 1, 1)
    return F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), kernel, groups=3)[0].clamp(0.0, 1.0)
