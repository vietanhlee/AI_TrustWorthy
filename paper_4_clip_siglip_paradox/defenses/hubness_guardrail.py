# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.defenses.hubness_guardrail
Mục đích: Triển khai phòng thủ siêu nhẹ đề xuất (HHG) cùng đầy đủ 8 phương pháp đối chiếu:
  1. HHG (Hyperspherical Hubness & Margin-Entropy Guardrail — Proposed, disjointly calibrated on N_cal)
     + Các biến thể ablation: hhg_hubness_only, hhg_margin_only, hhg_dispersion_only.
  2. Post-hoc Softmax Normalization (áp Softmax lên SigLIP).
  3. Temperature Scaling.
  4. Threshold Elevation.
  5. Top-K Hard Cap.
  6. Clean-Bank Cosine OOD Detector (Mahalanobis/Z-score khoảng cách embedding sạch).
  7. Input Pre-processing: JPEG Compression, Gaussian Blur, Bit-Depth Reduction.
  8. Multi-Crop Test-Time Augmentation (TTA Consensus).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from paper_4_clip_siglip_paradox.core.adapters import VisionLanguageAdapter


@dataclass
class HHGCalibrationState:
    """Tham số phân vị được hiệu chỉnh hoàn toàn trên cohort sạch độc lập (N_cal)."""

    clean_logit_mean: float
    clean_logit_std: float
    clean_active_mean: float
    clean_active_std: float
    clean_margin_mean: float
    clean_margin_std: float
    clean_disp_mean: float
    clean_disp_std: float
    clean_embed_centroid: np.ndarray
    clean_centroid_dist_mean: float
    clean_centroid_dist_std: float
    anomaly_threshold: float
    target_fpr: float


class HypersphericalHubnessGuardrail:
    """
    HHG — Bộ giám sát và giảm thiểu bão khái niệm siêu nhẹ (< 0.1 ms/ảnh):
      - Kênh 1 (Hubness Excess Z-score): phát hiện kích hoạt đồng loạt vượt chuẩn trên ngân hàng text.
      - Kênh 2 (Margin-Entropy Compression): phát hiện nén phẳng khoảng cách top-to-tail.
      - Kênh 3 (Semantic Contradiction/Dispersion): phát hiện nhiều khái niệm ít tương đồng cùng kích hoạt.
    Khi phát hiện bất thường, HHG thực hiện kiểm soát cạnh tranh thích nghi (adaptive competitive dampening)
    để chặn bão khái niệm ma mà vẫn đo rõ giới hạn thực tế (ASR@1 vs ASR@10).
    """

    def __init__(self, target_fpr: float = 0.05, activation_threshold: float = 0.50) -> None:
        self.target_fpr = float(target_fpr)
        self.activation_threshold = float(activation_threshold)
        self.state: Optional[HHGCalibrationState] = None

    @staticmethod
    def _extract_raw_channels(
        logits_1d: np.ndarray,
        probs_1d: np.ndarray,
        text_sim_matrix: np.ndarray,
        activation_threshold: float,
    ) -> Tuple[float, float, float, float]:
        z = np.asarray(logits_1d, dtype=np.float64).ravel()
        p = np.asarray(probs_1d, dtype=np.float64).ravel()
        mean_logit = float(np.mean(z))
        active_idx = np.flatnonzero(p >= activation_threshold)
        active_count = float(active_idx.size)

        sorted_p = np.sort(p)[::-1]
        k_tail = min(5, max(1, sorted_p.size - 1))
        margin_comp = float(1.0 - max(0.0, sorted_p[0] - sorted_p[k_tail]))

        # Độ phân tán ngữ nghĩa giữa các khái niệm đang kích hoạt (1 - mean off-diag cosine)
        if active_idx.size >= 2:
            sub = text_sim_matrix[np.ix_(active_idx, active_idx)]
            mask = ~np.eye(sub.shape[0], dtype=bool)
            dispersion = float(1.0 - np.mean(sub[mask]))
        else:
            dispersion = 0.0
        return mean_logit, active_count, margin_comp, dispersion

    def fit_calibration(
        self,
        cal_logits: np.ndarray,
        cal_probs: np.ndarray,
        cal_embeds: np.ndarray,
        text_embeds: np.ndarray,
    ) -> HHGCalibrationState:
        """Hiệu chỉnh các phân vị sạch 100% trên calibration pool độc lập (không rò rỉ eval)."""
        t_norm = text_embeds / (np.linalg.norm(text_embeds, axis=-1, keepdims=True) + 1e-12)
        text_sim = np.matmul(t_norm, t_norm.T)

        means, actives, margins, disps = [], [], [], []
        for i in range(cal_logits.shape[0]):
            ml, ac, mc, dp = self._extract_raw_channels(
                cal_logits[i], cal_probs[i], text_sim, self.activation_threshold
            )
            means.append(ml)
            actives.append(ac)
            margins.append(mc)
            disps.append(dp)

        centroid = np.mean(cal_embeds, axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
        dists = 1.0 - np.matmul(cal_embeds, centroid)

        st = HHGCalibrationState(
            clean_logit_mean=float(np.mean(means)),
            clean_logit_std=float(max(1e-4, np.std(means))),
            clean_active_mean=float(np.mean(actives)),
            clean_active_std=float(max(1e-4, np.std(actives))),
            clean_margin_mean=float(np.mean(margins)),
            clean_margin_std=float(max(1e-4, np.std(margins))),
            clean_disp_mean=float(np.mean(disps)),
            clean_disp_std=float(max(1e-4, np.std(disps))),
            clean_embed_centroid=centroid,
            clean_centroid_dist_mean=float(np.mean(dists)),
            clean_centroid_dist_std=float(max(1e-4, np.std(dists))),
            anomaly_threshold=0.0,
            target_fpr=self.target_fpr,
        )
        self.state = st
        cal_scores = [
            self.score_anomaly(cal_logits[i], cal_probs[i], text_sim, mode="full")["score"]
            for i in range(cal_logits.shape[0])
        ]
        st.anomaly_threshold = float(np.quantile(cal_scores, 1.0 - self.target_fpr))
        return st

    def score_anomaly(
        self,
        logits_1d: np.ndarray,
        probs_1d: np.ndarray,
        text_sim_matrix: np.ndarray,
        mode: str = "full",
    ) -> Dict[str, float]:
        """Tính điểm bất thường HHG (hỗ trợ đầy đủ 3 nhánh ablation)."""
        if self.state is None:
            raise RuntimeError("Cần gọi fit_calibration() trước khi chấm điểm HHG.")
        st = self.state
        ml, ac, mc, dp = self._extract_raw_channels(
            logits_1d, probs_1d, text_sim_matrix, self.activation_threshold
        )
        z_hub = max(0.0, (ml - st.clean_logit_mean) / st.clean_logit_std) + max(
            0.0, (ac - st.clean_active_mean) / st.clean_active_std
        )
        z_margin = max(0.0, (mc - st.clean_margin_mean) / st.clean_margin_std)
        z_disp = max(0.0, (dp - st.clean_disp_mean) / st.clean_disp_std)

        if mode == "hubness_only":
            score = z_hub
        elif mode == "margin_only":
            score = z_margin
        elif mode == "dispersion_only":
            score = z_disp
        else:
            score = 0.50 * z_hub + 0.25 * z_margin + 0.25 * z_disp

        return {
            "score": float(score),
            "z_hub": float(z_hub),
            "z_margin": float(z_margin),
            "z_disp": float(z_disp),
            "flagged": float(score > st.anomaly_threshold),
        }

    def mitigate_probs(
        self,
        logits_1d: np.ndarray,
        probs_1d: np.ndarray,
        text_sim_matrix: np.ndarray,
        topk_cap: int = 3,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Giảm thiểu hậu xử lý siêu nhẹ khi HHG phát hiện dấu hiệu bão khái niệm:
        chuyển sang chuẩn hóa cạnh tranh softmax có nhiệt độ thích nghi + cắt đỉnh topk_cap.
        """
        diag = self.score_anomaly(logits_1d, probs_1d, text_sim_matrix, mode="full")
        out = np.asarray(probs_1d, dtype=np.float64).copy()
        if diag["flagged"] > 0.5:
            z = np.asarray(logits_1d, dtype=np.float64)
            z_shift = z - np.max(z)
            sm = np.exp(z_shift) / np.sum(np.exp(z_shift))
            out = np.minimum(out, sm)
            if topk_cap > 0 and out.size > topk_cap:
                keep_idx = np.argsort(-out)[:topk_cap]
                mask = np.zeros_like(out, dtype=bool)
                mask[keep_idx] = True
                out[~mask] = 0.0
        return out, diag


# -----------------------------------------------------------------------------
# CÁC PHƯƠNG PHÁP PHÒNG THỦ ĐỐI CHỨNG (8 BASELINES)
# -----------------------------------------------------------------------------
def apply_posthoc_softmax(logits_1d: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits_1d, dtype=np.float64) / max(1e-4, float(temperature))
    z = z - np.max(z)
    ex = np.exp(z)
    return ex / np.sum(ex)


def apply_temperature_scaling_sigmoid(logits_1d: np.ndarray, temperature: float = 2.0) -> np.ndarray:
    z = np.asarray(logits_1d, dtype=np.float64) / max(1e-4, float(temperature))
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def apply_threshold_elevation(probs_1d: np.ndarray, elevated_threshold: float = 0.85, base_threshold: float = 0.50) -> np.ndarray:
    """Giữ các khái niệm vượt ngưỡng nâng cao và hạ các khái niệm dưới ngưỡng về 0."""
    p = np.asarray(probs_1d, dtype=np.float64).copy()
    p[p < elevated_threshold] = 0.0
    return p


def apply_topk_cap(probs_1d: np.ndarray, k: int = 5) -> np.ndarray:
    p = np.asarray(probs_1d, dtype=np.float64).copy()
    if p.size <= k:
        return p
    keep = np.argsort(-p)[:k]
    mask = np.zeros_like(p, dtype=bool)
    mask[keep] = True
    p[~mask] = 0.0
    return p


def score_clean_bank_ood(embed_1d: np.ndarray, state: HHGCalibrationState) -> float:
    """Baseline OOD khoảng cách cosine tới tâm phân bố embedding sạch."""
    dist = float(1.0 - np.dot(embed_1d, state.clean_embed_centroid))
    return float(abs(dist - state.clean_centroid_dist_mean) / state.clean_centroid_dist_std)


def preprocess_jpeg_defense(image_01: torch.Tensor, quality: int = 75) -> torch.Tensor:
    """Tiền xử lý nén JPEG trên tensor [3, H, W] trong [0, 1]."""
    arr = (image_01.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    rec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(rec).permute(2, 0, 1).contiguous()


def preprocess_gaussian_blur_defense(image_01: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Tiền xử lý làm mượt Gaussian 2D trên tensor [3, H, W]."""
    x = image_01.detach().float().unsqueeze(0)
    radius = max(1, int(round(2.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
    g1d = torch.exp(-(coords ** 2) / (2.0 * max(0.1, sigma) ** 2))
    g1d = g1d / g1d.sum()
    kernel = torch.outer(g1d, g1d).view(1, 1, 2 * radius + 1, 2 * radius + 1).repeat(3, 1, 1, 1)
    blurred = F.conv2d(F.pad(x, (radius, radius, radius, radius), mode="reflect"), kernel, groups=3)
    return blurred[0].clamp(0.0, 1.0)


def preprocess_bit_depth_defense(image_01: torch.Tensor, bits: int = 5) -> torch.Tensor:
    """Tiền xử lý lượng tử hóa độ sâu bit màu (Bit-Depth Reduction)."""
    levels = float((1 << max(1, min(8, int(bits)))) - 1)
    return torch.round(image_01.detach().float().clamp(0.0, 1.0) * levels) / levels


@torch.no_grad()
def predict_multicrop_tta(
    adapter: VisionLanguageAdapter,
    image_01: torch.Tensor,
    text_embeds: torch.Tensor,
    num_crops: int = 4,
    norm_mode: str = "native",
) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline Multi-Crop Test-Time Augmentation: trung bình logits qua các crop biên + lật ngang."""
    x = image_01.detach().float()
    _, h, w = x.shape
    ch, cw = max(8, int(round(h * 0.875))), max(8, int(round(w * 0.875)))
    crops = [
        x,
        torch.flip(x, dims=[-1]),
        x[:, :ch, :cw],
        x[:, h - ch :, w - cw :],
    ][: max(1, int(num_crops))]
    logits_list = []
    for c in crops:
        comp = adapter.extract_vision_components(c.unsqueeze(0), return_grad=False)
        logits_list.append(adapter.compute_logits(comp.global_embed, text_embeds)[0])
    mean_logits = torch.stack(logits_list, dim=0).mean(dim=0, keepdim=True)
    probs = adapter.score_concepts(mean_logits, norm_mode=norm_mode)[0]
    return mean_logits[0].cpu().numpy(), probs.cpu().numpy()
