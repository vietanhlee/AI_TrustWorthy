# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.streaming_evaluator
Mục đích: Bộ đánh giá suy luận đối kháng theo dòng (Streaming Adversarial Evaluator)
chuẩn Zero-OOM, hỗ trợ đầy đủ:
  - Cache key đầy đủ (model_tag, k_fake, pgd_seed, steps, eps, target_class) -> Zero Cache Collision.
  - Truy vết nguồn gốc Feature Pyramid Levels (S3/S4/S5) của từng phantom query.
  - Tính toán trực tiếp Concentric Multi-Scale Geometry Telemetry (pairwise IoU, IoMin, Center Dist, Area Ratio).
  - So sánh công bằng (Matched-Protocol) với YOLOv8 (localized & dispersed) và tùy chọn YOLOv10 (NMS-free CNN).
  - Xuất dữ liệu per-image đầy đủ phục vụ lưu `outputs/raw_csv/` và kiểm định phi tham số Two-Tier.
"""

import gc
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from tqdm import tqdm

from paper_2_phantom_fabrication.attacks.phantom_attacks import generate_batch_adversarial
from paper_2_phantom_fabrication.attacks.yolo_attacks import (
    _extract_yolo_raw_tensor,
    generate_yolo_adversarial_batch,
)
from paper_2_phantom_fabrication.core.adv_cache import (
    load_cached_adv_delta,
    save_adv_cache,
)
from paper_2_phantom_fabrication.core.coco_gt import (
    box_cxcywh_to_xyxy,
    evaluate_coco_predictions,
    postprocess_rtdetr_predictions,
)
from paper_2_phantom_fabrication.core.geometry_telemetry import compute_pairwise_phantom_geometry
from paper_2_phantom_fabrication.core.matcher import match_detections_against_gt
from paper_2_phantom_fabrication.core.metrics import (
    compute_disentangled_precision_breakdown,
    compute_phantom_metrics,
)
from paper_2_phantom_fabrication.experiments.config import (
    get_adv_cache_dir,
    get_img_size,
    get_model_tag,
)

logger = logging.getLogger("StreamingEvaluator")


def get_cohort_dataloader(
    cohort: Dict[str, Any],
    batch_size: int,
    device: torch.device,
) -> DataLoader:
    """Tạo streaming DataLoader giữ RAM luôn phẳng (< 1.5 GB) ngay cả trên full COCO 5,000 ảnh."""
    dataset = cohort["dataset"]
    num_workers = 2 if sys.platform != "win32" else 0
    pin_memory = (device.type == "cuda")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def _normalize_condition_name(condition: str) -> str:
    """Chuẩn hóa tên điều kiện thực nghiệm về dạng chính tắc."""
    c_norm = str(condition).strip().lower().replace("-", "_")
    mapping = {
        "clean": "Clean",
        "none": "Clean",
        "identity": "Clean",
        "": "Clean",
        "gaussian_noise": "Gaussian_Noise",
        "gaussian": "Gaussian_Noise",
        "noise": "Gaussian_Noise",
        "untargeted_pgd": "Untargeted_PGD",
        "pgd": "Untargeted_PGD",
        "untargeted": "Untargeted_PGD",
        "eqf": "EQF",
        "standard_eqf": "EQF",
        "eqf_preserve": "EQF_Preserve",
        "eqf_with_fg_preserve": "EQF_Preserve",
        "rab_eqf": "RAB_EQF",
        "rab": "RAB_EQF",
        "rank_aware_eqf": "RAB_EQF",
        "dc_eqf": "DC_EQF",
        "dc_dqf": "DC_DQF",
        "dc": "DC_EQF",
        "dispersion_constrained_eqf": "DC_EQF",
        "dqf": "DQF",
        "output_logit": "DQF",
        "output_logit_attack": "DQF",
        "tog_fabrication": "TOG_Fabrication",
        "tog_fab": "TOG_Fabrication",
        "tog": "TOG_Fabrication",
        "daedalus_flood": "Daedalus_Flood",
        "daedalus": "Daedalus_Flood",
        "targeted_fabrication": "Targeted_Fabrication",
    }
    return mapping.get(c_norm, str(condition).strip())


def run_streaming_condition_eval(
    model: torch.nn.Module,
    dataloader: DataLoader,
    condition: Optional[str] = None,
    gt_list: Optional[List[Dict[str, Any]]] = None,
    target_class_idx: int = 1,
    epsilon: Optional[float] = None,
    alpha: Optional[float] = None,
    steps: int = 8,
    device: Optional[torch.device] = None,
    clean_topk_reference: Optional[torch.Tensor] = None,
    save_logits_and_boxes: bool = False,
    yolo_model: Optional[Any] = None,
    yolo_attack_mode: str = "localized",
    k_fake_yolo: int = 50,
    desc: Optional[str] = None,
    image_ids: Optional[Sequence[int]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    skip_cache_gen: bool = False,
    force_recompute: bool = False,
    condition_type: Optional[str] = None,
    cohort: Optional[Dict[str, Any]] = None,
    attack_eps: Optional[float] = None,
    attack_alpha: Optional[float] = None,
    attack_steps: Optional[int] = None,
    detector_backend: Optional[str] = None,
    preprocessor: Optional[Any] = None,
    model_tag: Optional[str] = None,
    random_start: bool = False,
    pgd_seed: Optional[int] = None,
    pgd_restarts: int = 1,
    compute_geometry: bool = False,
    decode_mode: str = "per_query_max",
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Thực thi tạo tấn công và suy luận mô hình theo dòng (streaming evaluation) qua DataLoader.
    Trả về metrics tổng hợp, per-image records, pyramid distribution và optional concentric geometry telemetry.
    """
    if condition is None:
        condition = condition_type if condition_type is not None else "Clean"
    condition = _normalize_condition_name(condition)

    if cohort is not None:
        if gt_list is None:
            gt_list = cohort.get("gt_list", [])
        if image_ids is None:
            image_ids = cohort.get("image_ids", None)

    epsilon = float(epsilon if epsilon is not None else (attack_eps if attack_eps is not None else 16.0 / 255.0))
    alpha = float(alpha if alpha is not None else (attack_alpha if attack_alpha is not None else 2.0 / 255.0))
    if attack_steps is not None:
        steps = int(attack_steps)

    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if gt_list is None:
        gt_list = []

    model.eval()
    k_eqf = int(kwargs.get("k_fake_eqf", 50))
    k_dqf = int(kwargs.get("k_fake_dqf", 15))
    lambda_fg = float(kwargs.get("lambda_fg_preserve", 2.0))
    lambda_disp = float(kwargs.get("lambda_disp", 0.50))
    dist_thresh = float(kwargs.get("dist_thresh", 0.15))
    anchor_mode = str(kwargs.get("anchor_selection_mode", "highest_target"))

    eff_model_tag = model_tag if model_tag else get_model_tag()
    img_size = int(get_img_size())
    atk_lower = condition.lower()
    k_for_cache = k_dqf if atk_lower in ("dqf", "dc_eqf", "dc_dqf") else k_eqf

    matched_stats: List[Dict[str, Any]] = []
    displacement_rates: List[float] = []
    post_bench_all: List[Dict[str, np.ndarray]] = []
    post_oper_all: List[Dict[str, np.ndarray]] = []
    active_anchor_indices_all: List[Optional[np.ndarray]] = []

    clean_topk_list: List[torch.Tensor] = []
    logits_saved_list: List[torch.Tensor] = []
    boxes_saved_list: List[torch.Tensor] = []
    pyramid_phantom_counts = {"S3": 0, "S4": 0, "S5": 0, "total": 0}

    yolo_preds: List[Dict[str, np.ndarray]] = []
    yolo_matched: List[Dict[str, Any]] = []
    yolo_pre_nms: List[int] = []
    yolo_post_nms: List[int] = []
    yolo_pre_nms_phantoms: List[int] = []
    yolo_post_nms_phantoms: List[int] = []

    eps_int = int(round(epsilon * 255.0))
    cdir = Path(cache_dir) if cache_dir is not None else get_adv_cache_dir()
    is_adv = condition not in ("Clean", "Gaussian_Noise")
    is_yolo = (detector_backend == "yolo") or (type(model).__name__ == "YOLO")

    # Chỉ đọc cache khi không force_recompute và không dùng tham số adaptive/custom lạ
    can_use_cache = is_adv and (not is_yolo) and (not force_recompute) and (anchor_mode == "highest_target")
    cached_delta = None
    if can_use_cache:
        n_total = len(dataloader.dataset)
        cached_delta, _ = load_cached_adv_delta(
            attack=condition,
            eps_num=eps_int,
            steps=steps,
            target_class_idx=target_class_idx,
            n_eval=n_total,
            expected_image_ids=image_ids,
            cache_dir=cdir,
            model_tag=eff_model_tag,
            k_fake=k_for_cache,
            pgd_seed=pgd_seed if random_start else None,
        )
        if cached_delta is not None:
            logger.info(
                f"    [Cache Hit] Nạp {condition} (model={eff_model_tag}, eps={eps_int}, t={steps}, "
                f"k={k_for_cache}, cls={target_class_idx}) chuẩn float32."
            )

    temp_mmap = None
    temp_mmap_path = None
    if can_use_cache and cached_delta is None and not skip_cache_gen and image_ids is not None:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            n_total = len(dataloader.dataset)
            req_bytes = n_total * 3 * img_size * img_size * 4
            disk_free = shutil.disk_usage(cdir).free
            if disk_free >= max(req_bytes * 1.25, 2.0 * (1024 ** 3)):
                temp_mmap_path = cdir / f"tmp_{atk_lower}_eps{eps_int}_{os.getpid()}_{int(time.time())}.dat"
                temp_mmap = np.memmap(
                    temp_mmap_path,
                    dtype=np.float32,
                    mode="w+",
                    shape=(n_total, 3, img_size, img_size),
                )
            else:
                logger.info(
                    f"    [Disk Safe] Đĩa trống ({disk_free / (1024**3):.2f} GB) thấp -> "
                    f"chạy trực tiếp On-The-Fly GPU (0 GB đĩa)."
                )
        except Exception as e:
            logger.warning(f"Không thể khởi tạo memmap tạm cho {condition}: {e}")
            temp_mmap = None

    progress_bar = tqdm(
        dataloader,
        desc=desc or f"Eval [{condition}]",
        leave=False,
        dynamic_ncols=True,
    )

    for batch_idx, (batch_images, batch_indices) in enumerate(progress_bar):
        bx = batch_images.to(device)
        bsz = int(len(batch_indices))
        batch_seed = (int(pgd_seed) + batch_idx * 97) if (pgd_seed is not None) else None

        # 1. Nạp từ cache hoặc sinh mẫu đối kháng trực tiếp theo lô
        if cached_delta is not None:
            sub_indices = batch_indices.numpy()
            delta_np = cached_delta[sub_indices]
            delta_tensor = torch.from_numpy(delta_np.astype(np.float32)).to(device)
            adv_b = torch.clamp(bx + delta_tensor, 0.0, 1.0)
        elif is_yolo:
            if condition == "Clean":
                adv_b = bx
            elif condition == "Gaussian_Noise":
                noise = torch.clamp(torch.randn_like(bx) * epsilon, -epsilon, epsilon)
                adv_b = torch.clamp(bx + noise, 0.0, 1.0)
            else:
                adv_b = generate_yolo_adversarial_batch(
                    yolo_model=model,
                    bx=bx,
                    attack_mode=yolo_attack_mode,
                    target_class_idx=target_class_idx,
                    epsilon=epsilon,
                    alpha=alpha,
                    steps=steps,
                    k_fake_anchors=k_fake_yolo,
                    preserve_foreground=("Preserve" in condition),
                    random_start=random_start,
                    pgd_seed=batch_seed,
                    device=device,
                )
        elif condition == "Clean":
            adv_b = bx
        else:
            adv_b = generate_batch_adversarial(
                model=model,
                bx=bx,
                attack_type=condition,
                target_class_idx=target_class_idx,
                epsilon=epsilon,
                alpha=alpha,
                steps=steps,
                k_fake_eqf=k_eqf,
                k_fake_dqf=k_dqf,
                lambda_fg_preserve=lambda_fg,
                lambda_disp=lambda_disp,
                dist_thresh=dist_thresh,
                anchor_selection_mode=anchor_mode,
                random_start=random_start,
                pgd_seed=batch_seed,
                pgd_restarts=pgd_restarts,
            )
            if temp_mmap is not None:
                delta_b = (adv_b - bx).detach().cpu().to(torch.float32).numpy()
                temp_mmap[batch_indices.numpy()] = delta_b

        if preprocessor is not None:
            adv_b = preprocessor(adv_b)

        out = None
        logits_b = None
        boxes_b = None

        if is_yolo:
            yolo_batch_dets = []
            raw_yolo_pt = getattr(model, "model", model)
            yolo_raw_preds = None
            if raw_yolo_pt is not None:
                try:
                    if hasattr(raw_yolo_pt, "to"):
                        raw_yolo_pt = raw_yolo_pt.to(device)
                    raw_yolo_pt.eval()
                    with torch.no_grad():
                        raw_out = raw_yolo_pt(adv_b)
                        yolo_raw_preds = _extract_yolo_raw_tensor(raw_out).detach()
                        if yolo_raw_preds.ndim == 3 and yolo_raw_preds.shape[1] != 84 and yolo_raw_preds.shape[2] == 84:
                            yolo_raw_preds = yolo_raw_preds.transpose(1, 2)
                except Exception:
                    yolo_raw_preds = None

            for i in range(bsz):
                global_idx = int(batch_indices[i])
                img_pil = TF.to_pil_image(adv_b[i].detach().cpu().clamp(0.0, 1.0))

                gt_b = gt_list[global_idx]["boxes_xyxy"] if global_idx < len(gt_list) else np.zeros((0, 4))
                gt_l = gt_list[global_idx]["labels"] if global_idx < len(gt_list) else np.zeros((0,), dtype=int)

                pre_cnt = 0
                pre_phantom_cnt = 0
                if yolo_raw_preds is not None and i < len(yolo_raw_preds):
                    if yolo_raw_preds.shape[1] >= 84:
                        cls_probs = yolo_raw_preds[i, 4:, :]
                        max_cls_p, argmax_cls = cls_probs.max(dim=0)
                        active_mask = max_cls_p >= 0.35
                        pre_cnt = int(active_mask.sum().item())
                        # Đếm riêng phantom cùng lớp mục tiêu TRƯỚC NMS (cùng mẫu số với RT-DETR)
                        tgt_mask = active_mask & (argmax_cls == target_class_idx)
                        if tgt_mask.any():
                            raw_xywh = yolo_raw_preds[i, :4, tgt_mask].transpose(0, 1).detach().cpu().numpy()
                            # Chuẩn hóa về [0, 1] theo kích thước tensor đầu vào (H, W)
                            img_h, img_w = float(adv_b.shape[-2]), float(adv_b.shape[-1])
                            cx = raw_xywh[:, 0] / max(img_w, 1.0)
                            cy = raw_xywh[:, 1] / max(img_h, 1.0)
                            bw = raw_xywh[:, 2] / max(img_w, 1.0)
                            bh = raw_xywh[:, 3] / max(img_h, 1.0)
                            pre_xyxy = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=-1)
                            pre_scores = max_cls_p[tgt_mask].detach().cpu().numpy()
                            pre_labels = np.full(len(pre_xyxy), target_class_idx, dtype=int)
                            pre_m = match_detections_against_gt(pre_xyxy, pre_scores, pre_labels, gt_b, gt_l, target_cls=target_class_idx)
                            pre_phantom_cnt = int(pre_m["phantoms"])
                    elif yolo_raw_preds.shape[-1] == 6:
                        # YOLOv10 one-to-one head [300, 6] (x1, y1, x2, y2, conf, cls)
                        pre_cnt = int((yolo_raw_preds[i, :, 4] >= 0.35).sum().item())

                y_out = model(img_pil, verbose=False, conf=0.35, iou=0.50)[0]
                ypb = y_out.boxes.xyxyn.cpu().numpy()
                yps = y_out.boxes.conf.cpu().numpy()
                ypl = y_out.boxes.cls.cpu().numpy().astype(int)
                post_cnt = len(ypb)
                if pre_cnt == 0:
                    pre_cnt = post_cnt

                det_dict = {"boxes": ypb, "scores": yps, "labels": ypl}
                yolo_batch_dets.append(det_dict)

                m_res = match_detections_against_gt(ypb, yps, ypl, gt_b, gt_l, target_cls=target_class_idx)
                m_res["image_id"] = int(image_ids[global_idx]) if image_ids is not None and global_idx < len(image_ids) else global_idx
                post_phantom_cnt = int(m_res["phantoms"])
                if pre_phantom_cnt < post_phantom_cnt:
                    pre_phantom_cnt = post_phantom_cnt
                matched_stats.append(m_res)
                displacement_rates.append(0.0)
                yolo_pre_nms.append(pre_cnt)
                yolo_post_nms.append(post_cnt)
                yolo_pre_nms_phantoms.append(pre_phantom_cnt)
                yolo_post_nms_phantoms.append(post_phantom_cnt)

            post_bench_all.extend(yolo_batch_dets)
            post_oper_all.extend(yolo_batch_dets)
        else:
            with torch.no_grad():
                out = model(pixel_values=adv_b)
                logits_b = out.logits.detach().cpu()
                boxes_b = out.pred_boxes.detach().cpu()

                if hasattr(out, "enc_outputs_class") and out.enc_outputs_class is not None:
                    enc_scores = torch.sigmoid(out.enc_outputs_class).max(dim=-1)[0]
                    k_top = min(300, enc_scores.shape[-1])
                    enc_topk_b = torch.topk(enc_scores, k=k_top, dim=-1).indices.cpu()
                else:
                    enc_topk_b = None

            if condition == "Clean" and enc_topk_b is not None:
                clean_topk_list.append(enc_topk_b)

            if save_logits_and_boxes:
                # OOM Guard: dung float16 tren CPU khi tap lon (> 1000 anh) giam 50% RAM
                if len(dataloader.dataset) > 1000:
                    logits_saved_list.append(logits_b.half())
                    boxes_saved_list.append(boxes_b.half())
                else:
                    logits_saved_list.append(logits_b)
                    boxes_saved_list.append(boxes_b)

            post_bench_b = postprocess_rtdetr_predictions(logits_b, boxes_b, score_thresh=0.001, mode=decode_mode)
            post_oper_b = postprocess_rtdetr_predictions(logits_b, boxes_b, score_thresh=0.35, mode=decode_mode)
            post_bench_all.extend(post_bench_b)
            post_oper_all.extend(post_oper_b)

            probs_b = torch.sigmoid(logits_b)
            max_p_b, pred_cls_b = probs_b.max(dim=-1)
            boxes_xyxy_b = box_cxcywh_to_xyxy(boxes_b).clamp(0.0, 1.0)

            for i in range(bsz):
                global_idx = int(batch_indices[i])
                act_mask = max_p_b[i] >= 0.35
                act_indices_q = torch.nonzero(act_mask, as_tuple=False).squeeze(-1)
                b_i = boxes_xyxy_b[i, act_indices_q].numpy()
                s_i = max_p_b[i, act_indices_q].numpy()
                l_i = pred_cls_b[i, act_indices_q].numpy()

                gt_b = gt_list[global_idx]["boxes_xyxy"] if global_idx < len(gt_list) else np.zeros((0, 4))
                gt_l = gt_list[global_idx]["labels"] if global_idx < len(gt_list) else np.zeros((0,), dtype=int)

                m_res = match_detections_against_gt(b_i, s_i, l_i, gt_b, gt_l, target_cls=target_class_idx)
                m_res["image_id"] = int(image_ids[global_idx]) if image_ids is not None and global_idx < len(image_ids) else global_idx
                matched_stats.append(m_res)

                if enc_topk_b is not None:
                    active_anchor_indices_all.append(enc_topk_b[i, act_indices_q].numpy())
                    tgt_gt_boxes = [gt_b[k] for k in range(len(gt_l)) if gt_l[k] == target_class_idx]
                    for q_pos in act_indices_q.tolist():
                        if int(pred_cls_b[i, q_pos].item()) != target_class_idx:
                            continue
                        box_q = boxes_xyxy_b[i, q_pos].numpy()
                        is_pht = True
                        for gb in tgt_gt_boxes:
                            xx1 = max(box_q[0], gb[0])
                            yy1 = max(box_q[1], gb[1])
                            xx2 = min(box_q[2], gb[2])
                            yy2 = min(box_q[3], gb[3])
                            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                            union = (box_q[2] - box_q[0]) * (box_q[3] - box_q[1]) + (gb[2] - gb[0]) * (gb[3] - gb[1]) - inter
                            if inter / max(union, 1e-12) >= 0.30:
                                is_pht = False
                                break
                        if is_pht:
                            orig_anchor_idx = int(enc_topk_b[i, q_pos].item())
                            if orig_anchor_idx < 6400:
                                pyramid_phantom_counts["S3"] += 1
                            elif orig_anchor_idx < 8000:
                                pyramid_phantom_counts["S4"] += 1
                            else:
                                pyramid_phantom_counts["S5"] += 1
                            pyramid_phantom_counts["total"] += 1
                else:
                    active_anchor_indices_all.append(None)

                if clean_topk_reference is not None and enc_topk_b is not None:
                    c_set = set(clean_topk_reference[global_idx].numpy())
                    a_set = set(enc_topk_b[i].numpy())
                    displ = len(c_set - a_set) / float(max(len(c_set), 1)) * 100.0
                else:
                    displ = 0.0
                displacement_rates.append(displ)
                m_res["displacement_rate"] = round(float(displ), 4)

        # 2. Đánh giá song song YOLOv8 baseline (Matched-Protocol k_fake_yolo)
        if not is_yolo and yolo_model is not None and condition in ("Clean", "EQF", "EQF_Preserve", "Targeted_Fabrication"):
            if condition == "Clean":
                yolo_eval_b = bx
            else:
                yolo_eval_b = generate_yolo_adversarial_batch(
                    yolo_model=yolo_model,
                    bx=bx,
                    attack_mode=yolo_attack_mode,
                    target_class_idx=target_class_idx,
                    epsilon=epsilon,
                    alpha=alpha,
                    steps=steps,
                    k_fake_anchors=k_fake_yolo,
                    preserve_foreground=("Preserve" in condition),
                    random_start=random_start,
                    pgd_seed=batch_seed,
                    device=device,
                )

            raw_yolo_pt = getattr(yolo_model, "model", yolo_model)
            if hasattr(raw_yolo_pt, "to"):
                raw_yolo_pt = raw_yolo_pt.to(device)
            raw_yolo_pt.eval()
            with torch.no_grad():
                raw_out = raw_yolo_pt(yolo_eval_b)
                yolo_raw_preds = _extract_yolo_raw_tensor(raw_out).detach()
                if yolo_raw_preds.ndim == 3 and yolo_raw_preds.shape[1] != 84 and yolo_raw_preds.shape[2] == 84:
                    yolo_raw_preds = yolo_raw_preds.transpose(1, 2)

            for i in range(bsz):
                global_idx = int(batch_indices[i])
                img_pil = TF.to_pil_image(yolo_eval_b[i].detach().cpu().clamp(0.0, 1.0))

                if yolo_raw_preds.shape[1] >= 84:
                    max_cls_p = yolo_raw_preds[i, 4:, :].max(dim=0)[0]
                    pre_cnt = int((max_cls_p >= 0.35).sum().item())
                elif yolo_raw_preds.shape[-1] == 6:
                    pre_cnt = int((yolo_raw_preds[i, :, 4] >= 0.35).sum().item())
                else:
                    pre_cnt = 0

                y_out = yolo_model(img_pil, verbose=False, conf=0.35, iou=0.50)[0]
                ypb = y_out.boxes.xyxyn.cpu().numpy()
                yps = y_out.boxes.conf.cpu().numpy()
                ypl = y_out.boxes.cls.cpu().numpy().astype(int)
                post_cnt = len(ypb)

                gt_b = gt_list[global_idx]["boxes_xyxy"] if global_idx < len(gt_list) else np.zeros((0, 4))
                gt_l = gt_list[global_idx]["labels"] if global_idx < len(gt_list) else np.zeros((0,), dtype=int)
                ym = match_detections_against_gt(ypb, yps, ypl, gt_b, gt_l, target_cls=target_class_idx)
                ym["image_id"] = int(image_ids[global_idx]) if image_ids is not None and global_idx < len(image_ids) else global_idx
                ym["pre_nms"] = pre_cnt
                ym["post_nms"] = post_cnt
                yolo_matched.append(ym)
                yolo_preds.append({"boxes": ypb, "scores": yps, "labels": ypl})
                yolo_pre_nms.append(pre_cnt)
                yolo_post_nms.append(post_cnt)

        del bx, adv_b
        if out is not None:
            del out, logits_b, boxes_b
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if temp_mmap is not None and image_ids is not None:
        try:
            temp_mmap.flush()
            out_cache_path = save_adv_cache(
                attack=condition,
                eps_num=eps_int,
                image_ids=image_ids,
                delta_array=temp_mmap,
                steps=steps,
                target_class_idx=target_class_idx,
                meta_info={
                    "epsilon": epsilon,
                    "alpha": alpha,
                    "steps": steps,
                    "target_class_idx": target_class_idx,
                    "model_tag": eff_model_tag,
                    "k_fake": k_for_cache,
                    "random_start": random_start,
                },
                cache_dir=cdir,
                model_tag=eff_model_tag,
                k_fake=k_for_cache,
                pgd_seed=pgd_seed if random_start else None,
            )
            logger.info(f"    [Cache Saved] Đã lưu cache [{condition}] -> {out_cache_path.name}")
        except Exception as e:
            logger.warning(f"Lỗi khi lưu cache {condition}: {e}")
        finally:
            del temp_mmap
            gc.collect()
            if temp_mmap_path is not None and temp_mmap_path.exists():
                try:
                    temp_mmap_path.unlink()
                except Exception:
                    pass

    if not matched_stats:
        raise RuntimeError(f"Condition {condition} produced no image-level measurements")

    benchmark_metrics = evaluate_coco_predictions(post_bench_all, gt_list)
    operational_metrics = evaluate_coco_predictions(post_oper_all, gt_list)

    phantom_stats = compute_phantom_metrics(matched_stats)
    disentangled = compute_disentangled_precision_breakdown(
        phantom_stats["total_tp"], phantom_stats["total_fp_target"], phantom_stats["total_fp_other"]
    )

    # Phan tang theo GT-Presence (anh CO vs KHONG CO GT lop muc tieu) & ASR@10
    gt_pres_rows: List[Dict[str, Any]] = []
    gt_abs_rows: List[Dict[str, Any]] = []
    for idx_m, m_rec in enumerate(matched_stats):
        gt_l_arr = np.asarray(gt_list[idx_m].get("labels", []), dtype=np.int64) if idx_m < len(gt_list) else np.zeros((0,), dtype=np.int64)
        has_tgt = bool(np.any(gt_l_arr == target_class_idx))
        if has_tgt:
            gt_pres_rows.append(m_rec)
        else:
            gt_abs_rows.append(m_rec)

    stratified_gt = {
        "gt_present_n": len(gt_pres_rows),
        "gt_present_asr_1_pct": float(np.mean([r["is_asr_1"] for r in gt_pres_rows]) * 100.0) if gt_pres_rows else None,
        "gt_present_phantoms_mean": float(np.mean([r["phantoms"] for r in gt_pres_rows])) if gt_pres_rows else None,
        "gt_absent_n": len(gt_abs_rows),
        "gt_absent_asr_1_pct": float(np.mean([r["is_asr_1"] for r in gt_abs_rows]) * 100.0) if gt_abs_rows else None,
        "gt_absent_phantoms_mean": float(np.mean([r["phantoms"] for r in gt_abs_rows])) if gt_abs_rows else None,
    }
    asr_10_pct = float(np.mean([int(r["phantoms"] >= 10) for r in matched_stats]) * 100.0)

    res: Dict[str, Any] = {
        "mAP50_benchmark": float(benchmark_metrics["mAP@50"]),
        "mAP50_operational": float(operational_metrics["mAP@50"]),
        "raw_detections": post_oper_all,
        "metrics": {
            "mAP@50": float(operational_metrics["mAP@50"]),
            "mAP@75": float(operational_metrics["mAP@75"]),
            "mAP@50:95": float(operational_metrics["mAP@50:95"]),
        },
        "active_mean": float(np.mean([m["active"] for m in matched_stats])),
        "phantoms_mean": float(np.mean([m["phantoms"] for m in matched_stats])),
        "phantoms_per_image": [int(m["phantoms"]) for m in matched_stats],
        "precision_mean": float(np.mean([m["precision"] for m in matched_stats])),
        "recall_mean": float(np.mean([m["recall"] for m in matched_stats])),
        "asr_fab_pct": float(phantom_stats["asr_1_pct"]),
        "asr_1_pct": float(phantom_stats["asr_1_pct"]),
        "asr_3_pct": float(phantom_stats["asr_3_pct"]),
        "asr_5_pct": float(phantom_stats["asr_5_pct"]),
        "asr_10_pct": asr_10_pct,
        "stratified_gt_presence": stratified_gt,
        "disentangled_precision": disentangled,
        "displacement_rate_mean": float(np.mean(displacement_rates)),
        "displacement_rates_raw": [float(round(d, 4)) for d in displacement_rates],
        "matched_stats": matched_stats,
        "per_image_results": matched_stats,
        "post_oper": post_oper_all,
        "clean_topk": torch.cat(clean_topk_list, dim=0) if clean_topk_list else None,
        "logits": torch.cat(logits_saved_list, dim=0) if logits_saved_list else None,
        "pred_boxes": torch.cat(boxes_saved_list, dim=0) if boxes_saved_list else None,
        "pyramid_phantom_distribution": {
            "S3_count": pyramid_phantom_counts["S3"],
            "S4_count": pyramid_phantom_counts["S4"],
            "S5_count": pyramid_phantom_counts["S5"],
            "total_phantoms": pyramid_phantom_counts["total"],
            "S3_pct": round(pyramid_phantom_counts["S3"] / max(pyramid_phantom_counts["total"], 1) * 100.0, 2),
            "S4_pct": round(pyramid_phantom_counts["S4"] / max(pyramid_phantom_counts["total"], 1) * 100.0, 2),
            "S5_pct": round(pyramid_phantom_counts["S5"] / max(pyramid_phantom_counts["total"], 1) * 100.0, 2),
        },
    }

    if compute_geometry and not is_yolo:
        geom = compute_pairwise_phantom_geometry(
            detections_list=post_oper_all,
            gt_list=gt_list,
            target_cls=target_class_idx,
            anchor_indices_list=active_anchor_indices_all if active_anchor_indices_all else None,
        )
        res["geometry_telemetry"] = geom

    if (is_yolo or yolo_model is not None) and condition in ("Clean", "EQF", "EQF_Preserve", "Targeted_Fabrication"):
        res["yolo_matched"] = yolo_matched if not is_yolo else matched_stats
        res["yolo_preds"] = yolo_preds if not is_yolo else post_bench_all
        res["yolo_pre_nms"] = yolo_pre_nms
        res["yolo_post_nms"] = yolo_post_nms
        res["yolo_pre_nms_phantoms"] = yolo_pre_nms_phantoms
        res["yolo_post_nms_phantoms"] = yolo_post_nms_phantoms
        if yolo_pre_nms and yolo_post_nms:
            rej_list = [float((1.0 - post / max(pre, 1)) * 100.0) for pre, post in zip(yolo_pre_nms, yolo_post_nms)]
            res["yolo_rejection_rate_mean"] = float(np.mean(rej_list))
            res["yolo_rejection_per_image"] = rej_list
        else:
            res["yolo_rejection_rate_mean"] = 0.0
            res["yolo_rejection_per_image"] = []
        if yolo_pre_nms_phantoms and yolo_post_nms_phantoms:
            tot_pre_ph = float(sum(yolo_pre_nms_phantoms))
            tot_post_ph = float(sum(yolo_post_nms_phantoms))
            res["yolo_phantom_rejection_rate_global"] = float((1.0 - tot_post_ph / max(tot_pre_ph, 1.0)) * 100.0) if tot_pre_ph > 0 else 0.0
            ph_rej_list = [float((1.0 - post / pre) * 100.0) for pre, post in zip(yolo_pre_nms_phantoms, yolo_post_nms_phantoms) if pre > 0]
            res["yolo_phantom_rejection_rate_mean"] = float(np.mean(ph_rej_list)) if ph_rej_list else 0.0
        else:
            res["yolo_phantom_rejection_rate_global"] = 0.0
            res["yolo_phantom_rejection_rate_mean"] = 0.0

    gc.collect()
    return res
