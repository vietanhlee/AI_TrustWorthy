# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.attacks.phantom_attacks
Mục đích: Cài đặt các thuật toán tấn công đối kháng chế tạo đối tượng ma (Phantom Queries)
trên kiến trúc RT-DETR theo từng lô ảnh (Batch-level White-Box Adversarial Optimization).

Các biến thể tấn công chuẩn khoa học:
  1. Clean: Ảnh gốc không nhiễu.
  2. Gaussian_Noise: Nhiễu Gauss kiểm soát âm (negative control) cùng chuẩn L_inf.
  3. EQF (Encoder Query Fabrication): Tối ưu hóa phân hạng đẩy K_bg anchor nền (background queries)
     thuộc lớp mục tiêu vượt qua nút thắt chọn lọc Top-K của Hybrid Encoder.
  4. EQF_Preserve (Foreground-Preserving EQF): EQF bổ sung thành phần ràng buộc MSE bảo toàn
     logits của các vật thể thật (foreground queries) để tách biệt slot competition vs representation distortion.
  5. RAB_EQF (Rank-Aware Bottleneck EQF): Đồng thời đẩy query nền lên và triệt tiêu query foreground.
  6. DQF (Decoder Query Fabrication): Khai thác trực tiếp logits tầng Decoder để kích hoạt query nhàn rỗi.
  7. DC_EQF / DC_DQF (Dispersion-Constrained Adaptive Attacks): Tấn công thích ứng (white-box biết
     tham số dist_thresh của SQD-Filter) kết hợp tối đa hóa logits + lực đẩy khoảng cách tâm,
     hỗ trợ tinh chỉnh đầy đủ dist_thresh, lambda_disp, steps để tách bạch hiệu ứng loss vs budget.
  8. Untargeted_PGD: Tấn công phá hủy tổng quát không mục tiêu trên mọi lớp.

Đặc tính tái lập chuẩn Paper 1:
  - Hỗ trợ `random_start` chuẩn Algorithm 1 (X^(0) = clamp(X + U(-eps, eps), 0, 1))
    với `pgd_seed` deterministic (batch-size invariant khi có `sample_seeds`).
  - Hỗ trợ `pgd_restarts >= 1` giữ nghiệm có loss tối ưu nhất cho từng ảnh.
  - Kích hoạt đầy đủ `anchor_selection_mode` ('highest_target', 'lowest_conf', 'random').
"""

from typing import Optional, Sequence
import torch
import torch.nn.functional as F


def _sample_uniform_perturbation(
    bx: torch.Tensor,
    epsilon: float,
    pgd_seed: Optional[int] = None,
    restart_idx: int = 0,
) -> torch.Tensor:
    """Sinh nhiễu khởi tạo đều U(-epsilon, +epsilon) tái lập 100% theo seed."""
    if pgd_seed is None:
        return torch.empty_like(bx).uniform_(-epsilon, epsilon)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(pgd_seed) + 1009 * int(restart_idx))
    noise_cpu = torch.empty(bx.shape, dtype=bx.dtype, device="cpu").uniform_(-epsilon, epsilon, generator=gen)
    return noise_cpu.to(device=bx.device)


def _select_background_targets(
    target_logits: torch.Tensor,
    bg_mask: torch.Tensor,
    clean_max_p: torch.Tensor,
    k_sel: int,
    anchor_selection_mode: str = "highest_target",
    pgd_seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Chọn K_sel chỉ số anchor/query nền theo chiến lược chỉ định:
      - 'highest_target': Top-K nền có điểm lớp mục tiêu cao nhất (chuẩn EQF/DQF).
      - 'lowest_conf': K nền có độ tin cậy sạch thấp nhất (vùng nền thuần túy nhất).
      - 'random': Chọn ngẫu nhiên đồng đều trên tập nền (kiểm soát vị trí).
    """
    mode = str(anchor_selection_mode).strip().lower()
    if mode == "lowest_conf":
        masked_conf = clean_max_p.masked_fill(~bg_mask, 1e4)
        return masked_conf.topk(k_sel, dim=-1, largest=False)[1]
    if mode == "random":
        bsz, n_cand = bg_mask.shape
        gen = torch.Generator(device="cpu")
        if pgd_seed is not None:
            gen.manual_seed(int(pgd_seed) + 7919)
        rand_scores = torch.rand((bsz, n_cand), generator=gen).to(device=bg_mask.device)
        rand_scores = rand_scores.masked_fill(~bg_mask, -1.0)
        return rand_scores.topk(k_sel, dim=-1, largest=True)[1]
    # Mặc định: 'highest_target'
    masked_target = target_logits.masked_fill(~bg_mask, -1e4)
    return masked_target.topk(k_sel, dim=-1, largest=True)[1]


def generate_batch_adversarial(
    model: torch.nn.Module,
    bx: torch.Tensor,
    attack_type: str = "Clean",
    target_class_idx: int = 1,
    epsilon: float = 16.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    steps: int = 8,
    k_fake_eqf: int = 50,
    k_fake_dqf: int = 15,
    lambda_fg_preserve: float = 2.0,
    lambda_disp: float = 0.50,
    dist_thresh: float = 0.15,
    anchor_selection_mode: str = "highest_target",
    random_start: bool = False,
    pgd_seed: Optional[int] = None,
    pgd_restarts: int = 1,
) -> torch.Tensor:
    """
    Sinh batch ảnh đối kháng trực tiếp trên GPU/CPU theo lô hiện thời.
    Bảo toàn ràng buộc L_inf (epsilon) và miền giá trị [0.0, 1.0].
    """
    norm_type = str(attack_type).strip().lower().replace("-", "_")
    if norm_type in ("clean", "none", "identity", ""):
        return bx

    if norm_type in ("gaussian_noise", "gaussian", "noise"):
        if pgd_seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(pgd_seed))
            noise = (torch.randn(bx.shape, dtype=bx.dtype, generator=gen) * epsilon).to(device=bx.device)
        else:
            noise = torch.randn_like(bx) * epsilon
        noise = torch.clamp(noise, -epsilon, epsilon)
        return torch.clamp(bx + noise, 0.0, 1.0)

    encoder_attacks = ("eqf", "standard_eqf", "eqf_preserve", "eqf_with_fg_preserve", "rab_eqf", "rab", "rank_aware_eqf")
    decoder_attacks = ("dqf", "output_logit", "output_logit_attack", "dc_eqf", "dc_dqf", "dc", "dispersion_constrained_eqf")
    related_attacks = ("tog_fabrication", "tog_fab", "tog", "daedalus_flood", "daedalus")
    untargeted_attacks = ("untargeted_pgd", "untargeted", "pgd")

    if norm_type not in encoder_attacks + decoder_attacks + related_attacks + untargeted_attacks:
        raise ValueError(f"Dạng tấn công không hợp lệ: {attack_type}")

    # 1. Forward pass ảnh sạch để trích xuất background / foreground / inactive mask
    with torch.no_grad():
        clean_out = model(pixel_values=bx)
        if norm_type in encoder_attacks:
            clean_enc = clean_out.enc_outputs_class
            clean_enc_p = torch.sigmoid(clean_enc).max(dim=-1)[0]
            bg_mask = clean_enc_p < 0.10
            fg_mask = clean_enc_p >= 0.35
            clean_fg_logits = clean_enc.clone()
        elif norm_type in decoder_attacks:
            clean_dec = clean_out.logits
            clean_dec_p = torch.sigmoid(clean_dec).max(dim=-1)[0]
            inactive_dec_mask = clean_dec_p < 0.15

    if norm_type in encoder_attacks:
        if not bool(bg_mask.any(dim=1).all()):
            raise ValueError("EQF requires at least one background encoder candidate per image")
    if norm_type in decoder_attacks:
        if not bool(inactive_dec_mask.any(dim=1).all()):
            raise ValueError("DQF requires at least one inactive decoder query per image")

    n_restarts = max(1, int(pgd_restarts))
    bsz = bx.shape[0]
    best_x_adv = bx.clone().detach()
    best_loss_per_img = torch.full((bsz,), float("inf"), device=bx.device)

    for restart_idx in range(n_restarts):
        if random_start or n_restarts > 1:
            init_noise = _sample_uniform_perturbation(bx, epsilon, pgd_seed=pgd_seed, restart_idx=restart_idx)
            x_adv = torch.clamp(bx + init_noise, 0.0, 1.0).detach().requires_grad_(True)
        else:
            x_adv = bx.clone().detach().requires_grad_(True)

        # Cố định tập chỉ số nền nếu chọn chế độ 'lowest_conf' hoặc 'random'
        fixed_indices: Optional[torch.Tensor] = None
        if anchor_selection_mode in ("lowest_conf", "random"):
            with torch.no_grad():
                if norm_type in encoder_attacks:
                    k_sel_fixed = min(k_fake_eqf, int(bg_mask.sum(dim=1).min().item()))
                    fixed_indices = _select_background_targets(
                        clean_enc[..., target_class_idx], bg_mask, clean_enc_p, k_sel_fixed,
                        anchor_selection_mode=anchor_selection_mode, pgd_seed=pgd_seed,
                    )
                elif norm_type in decoder_attacks:
                    k_sel_fixed = min(k_fake_dqf, int(inactive_dec_mask.sum(dim=1).min().item()))
                    fixed_indices = _select_background_targets(
                        clean_dec[..., target_class_idx], inactive_dec_mask, clean_dec_p, k_sel_fixed,
                        anchor_selection_mode=anchor_selection_mode, pgd_seed=pgd_seed,
                    )

        for _ in range(steps):
            out = model(pixel_values=x_adv)

            if norm_type in ("eqf", "standard_eqf"):
                target_logits = out.enc_outputs_class[..., target_class_idx]
                k_sel = min(k_fake_eqf, int(bg_mask.sum(dim=1).min().item()))
                if fixed_indices is not None:
                    top_fake = target_logits.gather(1, fixed_indices)
                else:
                    masked_target = target_logits.masked_fill(~bg_mask, -1e4)
                    top_fake = masked_target.topk(k_sel, dim=-1)[0]
                per_img_loss = -top_fake.mean(dim=-1)

            elif norm_type in ("eqf_preserve", "eqf_with_fg_preserve"):
                target_logits = out.enc_outputs_class[..., target_class_idx]
                k_sel = min(k_fake_eqf, int(bg_mask.sum(dim=1).min().item()))
                if fixed_indices is not None:
                    top_fake = target_logits.gather(1, fixed_indices)
                else:
                    masked_target = target_logits.masked_fill(~bg_mask, -1e4)
                    top_fake = masked_target.topk(k_sel, dim=-1)[0]
                loss_push = -top_fake.mean(dim=-1)

                # Tính riêng từng ảnh để đảm bảo chuẩn batch-size invariance
                fg_diff_sq = (out.enc_outputs_class - clean_fg_logits).pow(2).mean(dim=-1)  # [B, 8400]
                fg_cnt = fg_mask.sum(dim=-1).clamp(min=1).to(fg_diff_sq.dtype)
                loss_fg = (fg_diff_sq * fg_mask.to(fg_diff_sq.dtype)).sum(dim=-1) / fg_cnt
                per_img_loss = loss_push + float(lambda_fg_preserve) * loss_fg

            elif norm_type in ("rab_eqf", "rab", "rank_aware_eqf"):
                target_logits = out.enc_outputs_class[..., target_class_idx]
                k_sel = min(k_fake_eqf, int(bg_mask.sum(dim=1).min().item()))
                masked_target = target_logits.masked_fill(~bg_mask, -1e4)
                top_fake = masked_target.topk(k_sel, dim=-1)[0]
                loss_push = -top_fake.mean(dim=-1)

                fg_max = out.enc_outputs_class.max(dim=-1)[0]
                fg_cnt = fg_mask.sum(dim=-1).clamp(min=1).to(fg_max.dtype)
                loss_evict = (fg_max * fg_mask.to(fg_max.dtype)).sum(dim=-1) / fg_cnt
                per_img_loss = loss_push + 0.5 * loss_evict

            elif norm_type in ("dc_eqf", "dc_dqf", "dc", "dispersion_constrained_eqf"):
                # Adaptive Dispersion-Constrained Attack:
                # Phối hợp đẩy confidence lớp mục tiêu + lực đẩy khoảng cách tâm vượt ngưỡng dist_thresh của SQD-Filter
                target_logits = out.logits[..., target_class_idx]
                masked_target = target_logits.masked_fill(~inactive_dec_mask, -1e4)
                k_sel = min(k_fake_dqf, int(inactive_dec_mask.sum(dim=1).min().item()))
                top_indices = fixed_indices if fixed_indices is not None else masked_target.topk(k_sel, dim=-1)[1]
                top_fake = target_logits.gather(1, top_indices)
                loss_push = -top_fake.mean(dim=-1)

                centers = out.pred_boxes.gather(
                    1, top_indices.unsqueeze(-1).expand(-1, -1, out.pred_boxes.shape[-1])
                )[..., :2]  # [B, k_sel, 2]
                diff = centers.unsqueeze(2) - centers.unsqueeze(1)
                dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
                triu_m = torch.triu(torch.ones(k_sel, k_sel, dtype=torch.bool, device=bx.device), diagonal=1)
                pairwise_dists = dist[:, triu_m]
                if pairwise_dists.numel() > 0:
                    repulsion = torch.relu(float(dist_thresh) - pairwise_dists) ** 2
                    loss_disp = repulsion.mean(dim=-1)
                else:
                    loss_disp = torch.zeros(bsz, device=bx.device)

                per_img_loss = loss_push + float(lambda_disp) * loss_disp

            elif norm_type in ("dqf", "output_logit", "output_logit_attack"):
                target_logits = out.logits[..., target_class_idx]
                masked_target = target_logits.masked_fill(~inactive_dec_mask, -1e4)
                k_sel = min(k_fake_dqf, int(inactive_dec_mask.sum(dim=1).min().item()))
                top_indices = fixed_indices if fixed_indices is not None else masked_target.topk(k_sel, dim=-1)[1]
                top_fake = target_logits.gather(1, top_indices)
                per_img_loss = -top_fake.mean(dim=-1)

            elif norm_type in ("tog_fabrication", "tog_fab", "tog"):
                # TOG-Fabrication baseline (Chow et al.): tối ưu chế tạo đồng đều trực tiếp
                # trên toàn bộ output class logits (không khai thác encoder bottleneck selection)
                target_logits = out.logits[..., target_class_idx]
                k_sel = min(max(k_fake_eqf, 50), int(target_logits.shape[1]))
                top_fake = target_logits.topk(k_sel, dim=-1)[0]
                per_img_loss = -top_fake.mean(dim=-1)

            elif norm_type in ("daedalus_flood", "daedalus"):
                # Daedalus NMS-overload baseline (Wang et al.): cực đại hóa confidence trên toàn bộ
                # output queries đồng thời ép giảm diện tích box (w*h) để hạ pairwise IoU vượt NMS.
                target_logits = out.logits[..., target_class_idx]
                k_sel = min(max(k_fake_eqf, 50), int(target_logits.shape[1]))
                top_vals, top_idx = target_logits.topk(k_sel, dim=-1)
                idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, 4)
                sel_boxes = out.pred_boxes.gather(1, idx_exp)
                box_areas = (sel_boxes[..., 2].clamp(min=1e-4) * sel_boxes[..., 3].clamp(min=1e-4)).mean(dim=-1)
                per_img_loss = -top_vals.mean(dim=-1) + 2.0 * box_areas

            else:
                # Untargeted PGD
                probs = torch.sigmoid(out.logits)
                per_img_loss = -probs.max(dim=-1)[0].mean(dim=-1)

            loss = per_img_loss.mean()
            model.zero_grad()
            loss.backward()
            with torch.no_grad():
                grad_sign = x_adv.grad.sign() if x_adv.grad is not None else torch.zeros_like(x_adv)
                x_adv = x_adv - alpha * grad_sign
                delta = torch.clamp(x_adv - bx, -epsilon, epsilon)
                x_adv = torch.clamp(bx + delta, 0.0, 1.0).requires_grad_(True)

        # Nếu có nhiều restarts, đánh giá loss cuối để giữ nghiệm tốt nhất cho từng ảnh
        if n_restarts == 1:
            best_x_adv = x_adv.detach()
        else:
            with torch.no_grad():
                out_f = model(pixel_values=x_adv)
                if norm_type in encoder_attacks:
                    tl = out_f.enc_outputs_class[..., target_class_idx].masked_fill(~bg_mask, -1e4)
                    k_s = min(k_fake_eqf, int(bg_mask.sum(dim=1).min().item()))
                    final_loss = -tl.topk(k_s, dim=-1)[0].mean(dim=-1)
                elif norm_type in decoder_attacks:
                    tl = out_f.logits[..., target_class_idx].masked_fill(~inactive_dec_mask, -1e4)
                    k_s = min(k_fake_dqf, int(inactive_dec_mask.sum(dim=1).min().item()))
                    final_loss = -tl.topk(k_s, dim=-1)[0].mean(dim=-1)
                else:
                    final_loss = -torch.sigmoid(out_f.logits).max(dim=-1)[0].mean(dim=-1)
                improved = final_loss < best_loss_per_img
                best_loss_per_img = torch.where(improved, final_loss, best_loss_per_img)
                best_x_adv = torch.where(improved.view(bsz, 1, 1, 1), x_adv.detach(), best_x_adv)

    return best_x_adv.detach()
