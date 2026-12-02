# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.attacks.yolo_attacks
Mục đích: Cài đặt các đòn tấn công đối kháng chế tạo đối tượng ma (Targeted Object Fabrication)
trực tiếp trên các kiến trúc CNN đối chứng theo mô hình White-Box:
  1. YOLOv8 (Dense Anchor-Free Grid + Heuristic NMS): output [B, 84, 8400] (P3 80x80, P4 40x40, P5 20x20).
  2. YOLOv10 (NMS-Free One-to-One CNN Head): tự động nhận diện head one-to-one [B, 300, 6] hoặc raw logits
     để tách bạch ảnh hưởng của "bỏ NMS" khỏi "kiến trúc Transformer multi-scale query".

Hỗ trợ giao thức so sánh công bằng (Matched-Protocol Comparison với RT-DETR EQF):
  - Cùng ngân sách epsilon, cùng số bước PGD T, cùng số lượng mục tiêu tối ưu k_fake_anchors (vd K=50).
  - Hỗ trợ cả 2 chế độ hình học không gian:
      * "localized": Gom cụm k_fake_anchors ô nền lân cận (kiểm chứng NMS loại redundancy cục bộ).
      * "dispersed": Phân tán k_fake_anchors ô nền với phạt khoảng cách (TOG-style vượt NMS).
      * "untargeted": Phá hủy toàn cục dự đoán.
  - Hỗ trợ `random_start`, `pgd_seed` tái lập và `preserve_foreground` (bảo toàn vật thể thật).
"""

from typing import Any, Optional
import torch
import torch.nn.functional as F

try:
    from ultralytics import YOLO  # noqa: F401
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False


def _extract_yolo_raw_tensor(raw_out: Any) -> torch.Tensor:
    """Trích xuất tensor dự đoán chính từ output của mô hình Ultralytics (YOLOv8 hoặc YOLOv10)."""
    if isinstance(raw_out, dict):
        # YOLOv10 dual-head thường trả về dict {'one2one': ..., 'one2many': ...}
        if "one2one" in raw_out:
            return _extract_yolo_raw_tensor(raw_out["one2one"])
        if "one2many" in raw_out:
            return _extract_yolo_raw_tensor(raw_out["one2many"])
        return _extract_yolo_raw_tensor(next(iter(raw_out.values())))
    if isinstance(raw_out, (list, tuple)):
        return _extract_yolo_raw_tensor(raw_out[0])
    return raw_out


def generate_yolo_adversarial_batch(
    yolo_model: Any,
    bx: torch.Tensor,
    attack_mode: str = "localized",
    target_class_idx: int = 1,
    epsilon: float = 16.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    steps: int = 8,
    k_fake_anchors: int = 50,
    preserve_foreground: bool = False,
    lambda_fg: float = 2.0,
    random_start: bool = False,
    pgd_seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Sinh batch ảnh đối kháng White-Box cho YOLOv8 (NMS-based) hoặc YOLOv10 (NMS-free one-to-one).
    """
    if yolo_model is None:
        return bx

    if device is None:
        device = bx.device

    raw_pt_model = getattr(yolo_model, "model", yolo_model)
    if hasattr(raw_pt_model, "to"):
        raw_pt_model = raw_pt_model.to(device)
    raw_pt_model.eval()

    for p in raw_pt_model.parameters():
        p.requires_grad = False

    img_h = float(bx.shape[-2])

    # 1. Forward pass ảnh sạch xác định background mask (<0.10) và foreground mask (>=0.35)
    with torch.no_grad():
        clean_out = raw_pt_model(bx)
        clean_preds = _extract_yolo_raw_tensor(clean_out)
        # Chuẩn hóa về [B, 84, N_anchors]
        if clean_preds.ndim == 3 and clean_preds.shape[1] != 84 and clean_preds.shape[2] == 84:
            clean_preds = clean_preds.transpose(1, 2)

        clean_coords = clean_preds[:, :4, :]  # [B, 4, N]
        clean_scores = clean_preds[:, 4:, :]  # [B, C, N]
        clean_max_p, _ = clean_scores.max(dim=1)  # [B, N]

        bg_mask = clean_max_p < 0.10
        fg_mask = clean_max_p >= 0.35

    # 2. Chọn k_fake_anchors ô nền mục tiêu cho từng ảnh
    b_size = bx.shape[0]
    selected_indices_per_batch = []
    for b in range(b_size):
        b_bg = bg_mask[b]
        b_bg_indices = torch.nonzero(b_bg, as_tuple=False).squeeze(-1)
        num_bg = b_bg_indices.numel()

        if num_bg == 0:
            _, sorted_idx = torch.sort(clean_max_p[b])
            sel_idx = sorted_idx[:k_fake_anchors]
        elif attack_mode == "localized":
            b_target_clean = clean_scores[b, target_class_idx, b_bg_indices]
            best_local_sub_idx = torch.argmax(b_target_clean)
            center_cell_idx = b_bg_indices[best_local_sub_idx]
            center_xy = clean_coords[b, :2, center_cell_idx].unsqueeze(0)

            bg_xy = clean_coords[b, :2, b_bg_indices].T
            dists = torch.norm(bg_xy - center_xy, dim=-1)
            k_sel = min(k_fake_anchors, num_bg)
            _, nearest_sub_idx = torch.topk(dists, k=k_sel, largest=False)
            sel_idx = b_bg_indices[nearest_sub_idx]
        elif attack_mode == "dispersed":
            b_target_clean = clean_scores[b, target_class_idx, :]
            masked_scores = b_target_clean.masked_fill(~b_bg, -1e4)
            k_sel = min(k_fake_anchors, num_bg)
            sel_idx = torch.topk(masked_scores, k=k_sel)[1]
        else:
            k_sel = min(k_fake_anchors, num_bg)
            sel_idx = b_bg_indices[:k_sel]

        selected_indices_per_batch.append(sel_idx)

    # 3. Khởi tạo PGD (hỗ trợ random_start tái lập theo seed)
    if random_start:
        if pgd_seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(pgd_seed))
            init_noise = torch.empty(bx.shape, dtype=bx.dtype).uniform_(-epsilon, epsilon, generator=gen).to(device)
        else:
            init_noise = torch.empty_like(bx).uniform_(-epsilon, epsilon)
        x_adv = torch.clamp(bx + init_noise, 0.0, 1.0).detach().requires_grad_(True)
    else:
        x_adv = bx.clone().detach().requires_grad_(True)

    for _ in range(steps):
        out = raw_pt_model(x_adv)
        preds = _extract_yolo_raw_tensor(out)
        if preds.ndim == 3 and preds.shape[1] != 84 and preds.shape[2] == 84:
            preds = preds.transpose(1, 2)

        coords = preds[:, :4, :]
        cls_scores = preds[:, 4:, :]
        target_scores = cls_scores[:, target_class_idx, :]
        loss_batch = []

        for b in range(b_size):
            sel_idx = selected_indices_per_batch[b]
            if sel_idx.numel() == 0:
                loss_batch.append(torch.tensor(0.0, device=device))
                continue

            b_sel_probs = target_scores[b, sel_idx]
            clamped_probs = torch.clamp(b_sel_probs, 1e-6, 1.0 - 1e-6)
            b_sel_logits = torch.logit(clamped_probs)

            if attack_mode == "untargeted":
                loss_b = -cls_scores[b].max(dim=0)[0].mean()
            elif attack_mode == "daedalus":
                # Daedalus baseline (Wang et al.): tăng confidence + ép thu nhỏ diện tích w*h để vượt IoU-NMS
                loss_push = -b_sel_logits.mean()
                wh_norm = coords[b, 2:4, sel_idx].T / max(img_h, 1.0)
                box_area = (wh_norm[:, 0].clamp(min=1e-4) * wh_norm[:, 1].clamp(min=1e-4)).mean()
                loss_b = loss_push + 2.0 * box_area
            elif attack_mode == "dispersed":
                loss_push = -b_sel_logits.mean()
                k_sel = sel_idx.numel()
                if k_sel > 1:
                    b_centers = coords[b, :2, sel_idx].T / max(img_h, 1.0)
                    diff = b_centers.unsqueeze(0) - b_centers.unsqueeze(1)
                    dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
                    triu_m = torch.triu(torch.ones(k_sel, k_sel, dtype=torch.bool, device=device), diagonal=1)
                    pairwise_dists = dist[triu_m]
                    repulsion = torch.relu(0.15 - pairwise_dists) ** 2
                    loss_disp = repulsion.mean() if repulsion.numel() > 0 else torch.tensor(0.0, device=device)
                    loss_b = loss_push + 2.0 * loss_disp
                else:
                    loss_b = loss_push
            else:
                loss_b = -b_sel_logits.mean()

            if preserve_foreground and fg_mask[b].sum() > 0:
                clean_fg = clean_preds[b, :, fg_mask[b]]
                adv_fg = preds[b, :, fg_mask[b]]
                loss_preserve = F.mse_loss(adv_fg, clean_fg)
                loss_b = loss_b + lambda_fg * loss_preserve

            loss_batch.append(loss_b)

        total_loss = torch.stack(loss_batch).mean()
        raw_pt_model.zero_grad()
        total_loss.backward()

        with torch.no_grad():
            grad_sign = x_adv.grad.sign() if x_adv.grad is not None else torch.zeros_like(x_adv)
            x_adv = x_adv - alpha * grad_sign
            delta = torch.clamp(x_adv - bx, -epsilon, epsilon)
            x_adv = torch.clamp(bx + delta, 0.0, 1.0).requires_grad_(True)

    return x_adv.detach()
