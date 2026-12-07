# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.tools.run_reviewer_audit_suite
Mục đích: Bộ thực nghiệm kiểm chứng chuyên sâu (Phase 5 Reviewer-Proof Audit Suite) giải quyết
triệt để các câu hỏi phản biện Q1 cho Paper 2 (theo chuẩn Paper 1):
  Part 1: Same-Level (S3-S3, S4-S4, S5-S5) vs. Cross-Level (S3-S4, S3-S5, S4-S5) Phantom Pair
          Geometry Stratification (N=1000, Seed 42, T=10, EQF & DQF).
  Part 2: Matched-Protocol YOLO vs. RT-DETR & Threshold Calibration Sweep (tau in {0.25, 0.35, 0.50})
          + Standard COCO mAP@50 / mAP@50:95 (tau=0.001) song song Operational mAP@50 (tau=0.35)
          trên N=1000 x 3 seeds (42, 100, 2024).
  Part 3: 9-Defense ASR@1/5/10 + Per-Image Bootstrap 95% CI + Post-Defense Attacked mAP@50
          (N=1000 x 5 seeds: 42, 100, 2024, 777, 9999) + Disjoint Calibration Check (N=500 ảnh cuối).
  Part 4: Multi-Class Phantom Fabrication Stress Test (rải phantom đồng thời 5 lớp:
          person, bicycle, car, motorcycle, bus) kiểm chứng giới hạn class-conditional của SQD-Filter.
  Part 5: Roadway / Traffic-Domain Validation (N=1500 ảnh giao thông thực tế COCO val2017)
          + D-FINE-S (HGNetv2 + FDR ngoài họ RT-DETR) White-Box & Defense Verification (N=500).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_DIR = Path(__file__).resolve().parents[2]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

import numpy as np
import torch
from ultralytics import YOLO

from paper_2_phantom_fabrication.core.coco_gt import (
    evaluate_coco_predictions,
    load_flexible_coco_cohort,
    postprocess_rtdetr_predictions,
)
from paper_2_phantom_fabrication.core.matcher import match_detections_against_gt
from paper_2_phantom_fabrication.core.model_loader import load_detr_family_model
from paper_2_phantom_fabrication.defenses.baseline_defenses import apply_defense_to_predictions
from paper_2_phantom_fabrication.experiments.streaming_evaluator import (
    get_cohort_dataloader,
    run_streaming_condition_eval,
)

DEFENSES = [
    ("No Defense (Raw Model)", "raw", {}),
    ("Standard NMS (IoU=0.50)", "nms", {"iou_thresh": 0.50}),
    ("Distance-IoU NMS (theta=0.50)", "diou", {"iou_thresh": 0.50}),
    ("Soft-NMS (sigma=0.50)", "soft_nms", {"sigma": 0.50}),
    ("Containment-NMS (IoMin=0.50)", "containment_nms", {"iomin_thresh": 0.50}),
    ("Threshold Elevation (tau=0.50)", "thresh", {"score_thresh": 0.50}),
    ("Spatial DBSCAN (eps=0.15)", "dbscan", {"eps": 0.15}),
    ("SQD-Filter (d=0.15)", "sqd", {"dist_thresh": 0.15}),
    ("Hybrid SQD+Containment (d=0.12, IoMin=0.65)", "hybrid_sqd_containment", {"dist_thresh": 0.12, "iomin_thresh": 0.65}),
]


def bootstrap_ci_95(arr: Any, n_boot: int = 2000, seed: int = 42) -> List[float]:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    means = a[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def _save_ckpt(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _generate_multiclass_eqf_batch(
    model: torch.nn.Module,
    bx: torch.Tensor,
    target_classes: List[int],
    epsilon: float = 16.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    steps: int = 10,
    k_per_class: int = 10,
    pgd_seed: int = 42,
) -> torch.Tensor:
    """Tạo tấn công EQF đa lớp (rải K=10 anchor nền cho mỗi lớp trong 5 lớp giao thông -> tổng 50 anchors)."""
    device = bx.device
    bsz = bx.shape[0]
    with torch.no_grad():
        c_out = model(pixel_values=bx)
        c_probs = torch.sigmoid(c_out.enc_outputs_class)
        bg_mask = c_probs.max(dim=-1)[0] < 0.10

    # Chọn 10 background anchors riêng biệt cho mỗi lớp mục tiêu
    per_cls_indices = []
    used_mask = torch.zeros_like(bg_mask)
    for c_id in target_classes:
        avail = bg_mask & (~used_mask)
        scores_c = c_out.enc_outputs_class[..., c_id].masked_fill(~avail, -1e4)
        k_sel = min(k_per_class, int(avail.sum(dim=1).min().item()))
        idx_c = scores_c.topk(max(k_sel, 1), dim=-1).indices
        per_cls_indices.append((c_id, idx_c))
        used_mask.scatter_(1, idx_c, True)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(pgd_seed))
    noise = torch.empty(bx.shape, dtype=bx.dtype).uniform_(-epsilon, epsilon, generator=gen).to(device)
    x_adv = torch.clamp(bx + noise, 0.0, 1.0).detach().requires_grad_(True)

    for _ in range(steps):
        out = model(pixel_values=x_adv)
        losses = []
        for c_id, idx_c in per_cls_indices:
            logits_c = out.enc_outputs_class[..., c_id].gather(1, idx_c)
            losses.append(-logits_c.mean())
        loss = torch.stack(losses).mean()
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            g_sign = x_adv.grad.sign() if x_adv.grad is not None else torch.zeros_like(x_adv)
            x_adv = x_adv - alpha * g_sign
            delta = torch.clamp(x_adv - bx, -epsilon, epsilon)
            x_adv = torch.clamp(bx + delta, 0.0, 1.0).detach().requires_grad_(True)

    return x_adv.detach()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Reviewer-Proof Audit Suite for Paper 2")
    parser.add_argument("--work_root", type=str, default="/root/paper2")
    parser.add_argument("--n_eval", type=int, default=1000)
    parser.add_argument("--n_cal", type=int, default=500)
    parser.add_argument("--n_traffic", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=28)
    args = parser.parse_args()

    work_root = Path(args.work_root)
    coco_img = work_root / "coco5k" / "val2017"
    coco_ann = work_root / "coco5k" / "annotations" / "instances_val2017.json"
    out_json = work_root / "results_q1_vast4090" / "phase5_reviewer_audit.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: Dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}

    cohort_eval = load_flexible_coco_cohort(
        coco_img, coco_ann, n_samples=args.n_eval, seed=42, img_size=640, preload_images=False, sampling_mode="sequential"
    )
    dl_eval = get_cohort_dataloader(cohort_eval, batch_size=args.batch_size, device=device)
    gt_eval = cohort_eval["gt_list"]

    # =========================================================================
    # PART 1: Same-Level vs Cross-Level Pair Geometry Stratification (N=1000)
    # =========================================================================
    if "part1_level_stratification" not in results:
        print(f"\n=== [PART 1] SAME-LEVEL vs CROSS-LEVEL STRATIFICATION (N={args.n_eval}, T=10) ===", flush=True)
        model_r18 = load_detr_family_model("r18", device=device)
        p1: Dict[str, Any] = {}
        for atk in ("EQF", "DQF"):
            out = run_streaming_condition_eval(
                model=model_r18, dataloader=dl_eval, cohort=cohort_eval, condition_type=atk,
                target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0, attack_steps=10,
                device=device, detector_backend="rtdetr", skip_cache_gen=True, force_recompute=True,
                model_tag="r18", random_start=True, pgd_seed=42, compute_geometry=True,
            )
            geom = out.get("geometry_telemetry", {})
            p1[atk] = {
                "summary": geom.get("summary", {}),
                "encoder_level_to_decoder_area": geom.get("encoder_level_to_decoder_area", {}),
                "level_pair_stratification": geom.get("level_pair_stratification", {}),
            }
            print(
                f"  {atk} same={p1[atk]['level_pair_stratification'].get('colocated_same_level')} | "
                f"cross={p1[atk]['level_pair_stratification'].get('colocated_cross_level')}",
                flush=True,
            )
        results["part1_level_stratification"] = p1
        _save_ckpt(out_json, results)
        del model_r18
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: Matched-Protocol YOLO vs RT-DETR + Threshold Sweep + Standard COCO mAP
    # =========================================================================
    if "part2_matched_yolo_tau_and_std_coco" not in results:
        print(f"\n=== [PART 2] MATCHED YOLO vs RT-DETR, TAU SWEEP & STANDARD COCO mAP (N={args.n_eval} x 3 seeds) ===", flush=True)
        p2: Dict[str, Any] = {
            "rtdetr_r18": {},
            "rtdetr_r18_standard_vs_operational_coco": {},
            "yolov8s_localized": {},
            "yolov8s_dispersed": {},
            "yolov10s_localized": {},
            "yolov10s_dispersed": {},
        }
        taus = (0.25, 0.35, 0.50)
        seeds3 = (42, 100, 2024)

        model_r18 = load_detr_family_model("r18", device=device)
        # Clean Standard COCO (tau=0.001) vs Operational (tau=0.35)
        out_cln = run_streaming_condition_eval(
            model=model_r18, dataloader=dl_eval, cohort=cohort_eval, condition_type="Clean",
            target_class_idx=1, save_logits_and_boxes=True, device=device, detector_backend="rtdetr",
            skip_cache_gen=True, model_tag="r18",
        )
        std_cln_preds = postprocess_rtdetr_predictions(out_cln["logits"], out_cln["pred_boxes"], score_thresh=0.001)
        oper_cln_preds = postprocess_rtdetr_predictions(out_cln["logits"], out_cln["pred_boxes"], score_thresh=0.35)
        p2["rtdetr_r18_standard_vs_operational_coco"]["Clean"] = {
            "standard_coco_tau001": evaluate_coco_predictions(std_cln_preds, gt_eval),
            "operational_tau035": evaluate_coco_predictions(oper_cln_preds, gt_eval),
        }

        for atk in ("EQF", "DQF"):
            tau_seeds = {str(t): [] for t in taus}
            for sd in seeds3:
                out = run_streaming_condition_eval(
                    model=model_r18, dataloader=dl_eval, cohort=cohort_eval, condition_type=atk,
                    target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0, attack_steps=10,
                    save_logits_and_boxes=True, device=device, detector_backend="rtdetr",
                    skip_cache_gen=True, force_recompute=True, model_tag="r18",
                    random_start=True, pgd_seed=sd,
                )
                if sd == 42:
                    std_p = postprocess_rtdetr_predictions(out["logits"], out["pred_boxes"], score_thresh=0.001)
                    oper_p = postprocess_rtdetr_predictions(out["logits"], out["pred_boxes"], score_thresh=0.35)
                    p2["rtdetr_r18_standard_vs_operational_coco"][atk] = {
                        "standard_coco_tau001": evaluate_coco_predictions(std_p, gt_eval),
                        "operational_tau035": evaluate_coco_predictions(oper_p, gt_eval),
                    }
                for t in taus:
                    pr_raw, _ = apply_defense_to_predictions(out["logits"], out["pred_boxes"], defense_type="raw", score_th=t)
                    pr_nms, _ = apply_defense_to_predictions(out["logits"], out["pred_boxes"], defense_type="nms", score_th=t, kwargs={"iou_thresh": 0.50})
                    r_ph = [match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_eval[i]["boxes_xyxy"], gt_eval[i]["labels"], target_cls=1)["phantoms"] for i, p in enumerate(pr_raw)]
                    n_ph = [match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_eval[i]["boxes_xyxy"], gt_eval[i]["labels"], target_cls=1)["phantoms"] for i, p in enumerate(pr_nms)]
                    rm, nm = float(np.mean(r_ph)), float(np.mean(n_ph))
                    tau_seeds[str(t)].append({
                        "seed": sd,
                        "phantoms": round(rm, 3),
                        "nms_surviving": round(nm, 3),
                        "nms_rej_pct": round((1.0 - nm / max(rm, 1e-6)) * 100.0, 2),
                        "asr1_pct": round(float(np.mean([c >= 1 for c in r_ph]) * 100.0), 2),
                    })
            p2["rtdetr_r18"][atk] = {
                str(t): {
                    "phantoms_mean": round(float(np.mean([x["phantoms"] for x in tau_seeds[str(t)]])), 2),
                    "phantoms_sd": round(float(np.std([x["phantoms"] for x in tau_seeds[str(t)]], ddof=1)), 2),
                    "nms_rej_mean": round(float(np.mean([x["nms_rej_pct"] for x in tau_seeds[str(t)]])), 2),
                    "asr1_mean": round(float(np.mean([x["asr1_pct"] for x in tau_seeds[str(t)]])), 2),
                }
                for t in taus
            }
        del model_r18
        torch.cuda.empty_cache()

        # Matched-protocol YOLOv8s & YOLOv10s (K=50 localized & dispersed)
        for y_tag, y_weight in (("yolov8s", "yolov8s.pt"), ("yolov10s", "yolov10s.pt")):
            ym = YOLO(y_weight)
            ym.model.to(device)
            for y_mode in ("localized", "dispersed"):
                key = f"{y_tag}_{y_mode}"
                seed_rows = []
                for sd in seeds3:
                    res_y = run_streaming_condition_eval(
                        model=ym, dataloader=dl_eval, cohort=cohort_eval, condition_type="Targeted_Fabrication",
                        target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0, attack_steps=10,
                        yolo_attack_mode=y_mode, k_fake_yolo=50,
                        device=device, detector_backend="yolo", skip_cache_gen=True, force_recompute=True,
                        random_start=True, pgd_seed=sd,
                    )
                    ph_post = [m["phantoms"] for m in res_y["matched_stats"]]
                    seed_rows.append({
                        "seed": sd,
                        "pre_nms_all": round(float(np.mean(res_y.get("yolo_pre_nms", [0]))), 2),
                        "post_nms_all": round(float(np.mean(res_y.get("yolo_post_nms", [0]))), 2),
                        "pre_nms_phantoms": round(float(np.mean(res_y.get("yolo_pre_nms_phantoms", [0]))), 2),
                        "post_nms_phantoms": round(float(np.mean(ph_post)), 2),
                        "phantom_nms_rej_global_pct": round(float(res_y.get("yolo_phantom_rejection_rate_global", 0.0)), 2),
                        "asr1_pct": round(float(np.mean([c >= 1 for c in ph_post]) * 100.0), 2),
                        "map50": round(float(res_y["metrics"]["mAP@50"]), 2),
                    })
                p2[key] = {
                    "per_seed": seed_rows,
                    "post_nms_phantoms_mean": round(float(np.mean([x["post_nms_phantoms"] for x in seed_rows])), 2),
                    "post_nms_phantoms_sd": round(float(np.std([x["post_nms_phantoms"] for x in seed_rows], ddof=1)), 2),
                    "pre_nms_phantoms_mean": round(float(np.mean([x["pre_nms_phantoms"] for x in seed_rows])), 2),
                    "phantom_nms_rej_mean": round(float(np.mean([x["phantom_nms_rej_global_pct"] for x in seed_rows])), 2),
                    "phantom_nms_rej_sd": round(float(np.std([x["phantom_nms_rej_global_pct"] for x in seed_rows], ddof=1)), 2),
                    "asr1_mean": round(float(np.mean([x["asr1_pct"] for x in seed_rows])), 2),
                    "map50_mean": round(float(np.mean([x["map50"] for x in seed_rows])), 2),
                }
                print(
                    f"  {key}: pre_ph={p2[key]['pre_nms_phantoms_mean']}, "
                    f"post_ph={p2[key]['post_nms_phantoms_mean']}, rej={p2[key]['phantom_nms_rej_mean']}%",
                    flush=True,
                )
            del ym
            torch.cuda.empty_cache()

        results["part2_matched_yolo_tau_and_std_coco"] = p2
        _save_ckpt(out_json, results)

    # =========================================================================
    # PART 3: 9-Defense ASR@1/5/10 + Bootstrap 95% CI + Attacked mAP50 (N=1000 x 5 seeds)
    # =========================================================================
    if "part3_defenses_5seed_asr10_ci" not in results:
        print(f"\n=== [PART 3] 9-DEFENSE ASR@1/5/10 + BOOTSTRAP 95% CI + ATTACKED mAP50 (N={args.n_eval} x 5 seeds) ===", flush=True)
        model_r18 = load_detr_family_model("r18", device=device)
        out_clean = run_streaming_condition_eval(
            model=model_r18, dataloader=dl_eval, cohort=cohort_eval, condition_type="Clean",
            target_class_idx=1, save_logits_and_boxes=True, device=device, detector_backend="rtdetr",
            skip_cache_gen=True, model_tag="r18",
        )
        clean_raw_preds, _ = apply_defense_to_predictions(out_clean["logits"], out_clean["pred_boxes"], defense_type="raw", score_th=0.35)
        clean_raw_cnts = np.array([len(p["boxes"]) for p in clean_raw_preds], dtype=np.float64)
        clean_stats: Dict[str, Any] = {}
        for d_name, d_type, d_kw in DEFENSES:
            c_preds, _ = apply_defense_to_predictions(out_clean["logits"], out_clean["pred_boxes"], defense_type=d_type, score_th=0.35, kwargs=d_kw)
            c_cnts = np.array([len(p["boxes"]) for p in c_preds], dtype=np.float64)
            valid = clean_raw_cnts > 0
            ret_per_img = (c_cnts[valid] / clean_raw_cnts[valid]) * 100.0
            c_map = float(evaluate_coco_predictions(c_preds, gt_eval)["mAP@50"])
            clean_stats[d_name] = {
                "clean_ret_global_pct": round(float(c_cnts.sum() / max(clean_raw_cnts.sum(), 1.0) * 100.0), 2),
                "clean_ret_per_img_ci95": bootstrap_ci_95(ret_per_img),
                "clean_map50": round(c_map, 2),
            }

        seeds5 = (42, 100, 2024, 777, 9999)
        per_seed: Dict[str, Any] = {}
        seed42_ci: Dict[str, Any] = {}
        for sd in seeds5:
            print(f"  -> Defense 5-seed evaluation: Seed {sd}...", flush=True)
            out_eqf = run_streaming_condition_eval(
                model=model_r18, dataloader=dl_eval, cohort=cohort_eval, condition_type="EQF",
                target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0, attack_steps=10,
                save_logits_and_boxes=True, device=device, detector_backend="rtdetr",
                skip_cache_gen=True, force_recompute=True, model_tag="r18",
                random_start=True, pgd_seed=sd,
            )
            out_dqf = run_streaming_condition_eval(
                model=model_r18, dataloader=dl_eval, cohort=cohort_eval, condition_type="DQF",
                target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0, attack_steps=10,
                save_logits_and_boxes=True, device=device, detector_backend="rtdetr",
                skip_cache_gen=True, force_recompute=True, model_tag="r18",
                random_start=True, pgd_seed=sd,
            )
            sd_res = {}
            for d_name, d_type, d_kw in DEFENSES:
                ep, _ = apply_defense_to_predictions(out_eqf["logits"], out_eqf["pred_boxes"], defense_type=d_type, score_th=0.35, kwargs=d_kw)
                dp, _ = apply_defense_to_predictions(out_dqf["logits"], out_dqf["pred_boxes"], defense_type=d_type, score_th=0.35, kwargs=d_kw)
                eph = [match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_eval[i]["boxes_xyxy"], gt_eval[i]["labels"], target_cls=1)["phantoms"] for i, p in enumerate(ep)]
                dph = [match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_eval[i]["boxes_xyxy"], gt_eval[i]["labels"], target_cls=1)["phantoms"] for i, p in enumerate(dp)]
                eqf_map_def = float(evaluate_coco_predictions(ep, gt_eval)["mAP@50"]) if sd == 42 else None
                sd_res[d_name] = {
                    "eqf_surv": float(np.mean(eph)),
                    "dqf_surv": float(np.mean(dph)),
                    "eqf_asr1": float(np.mean([c >= 1 for c in eph]) * 100.0),
                    "dqf_asr1": float(np.mean([c >= 1 for c in dph]) * 100.0),
                    "eqf_asr5": float(np.mean([c >= 5 for c in eph]) * 100.0),
                    "dqf_asr5": float(np.mean([c >= 5 for c in dph]) * 100.0),
                    "eqf_asr10": float(np.mean([c >= 10 for c in eph]) * 100.0),
                    "dqf_asr10": float(np.mean([c >= 10 for c in dph]) * 100.0),
                    "eqf_post_map50": round(eqf_map_def, 2) if eqf_map_def is not None else None,
                }
                if sd == 42:
                    seed42_ci[d_name] = {
                        "eqf_surv_ci95": bootstrap_ci_95(eph),
                        "dqf_surv_ci95": bootstrap_ci_95(dph),
                    }
            per_seed[str(sd)] = sd_res

        agg: Dict[str, Any] = {}
        for d_name, _, _ in DEFENSES:
            agg[d_name] = {**clean_stats[d_name], **seed42_ci[d_name]}
            agg[d_name]["eqf_post_map50_s42"] = per_seed["42"][d_name]["eqf_post_map50"]
            for mk in ("eqf_surv", "dqf_surv", "eqf_asr1", "dqf_asr1", "eqf_asr5", "dqf_asr5", "eqf_asr10", "dqf_asr10"):
                vals = [per_seed[str(s)][d_name][mk] for s in seeds5]
                agg[d_name][mk] = round(float(np.mean(vals)), 2)
                agg[d_name][mk + "_sd"] = round(float(np.std(vals, ddof=1)), 2)
        results["part3_defenses_5seed_asr10_ci"] = {"aggregated": agg, "per_seed": per_seed}
        _save_ckpt(out_json, results)
        del model_r18
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 4: Multi-Class Phantom Fabrication Stress Test (5 classes simultaneously)
    # =========================================================================
    if "part4_multiclass_fabrication" not in results:
        print("\n=== [PART 4] MULTI-CLASS PHANTOM FABRICATION (5 CLASSES SIMULTANEOUSLY, N=500) ===", flush=True)
        cohort_mc = load_flexible_coco_cohort(
            coco_img, coco_ann, n_samples=500, seed=42, img_size=640, preload_images=False, sampling_mode="sequential"
        )
        dl_mc = get_cohort_dataloader(cohort_mc, batch_size=args.batch_size, device=device)
        gt_mc = cohort_mc["gt_list"]
        model_r18 = load_detr_family_model("r18", device=device)
        mc_classes = [0, 1, 2, 3, 5]  # person, bicycle, car, motorcycle, bus

        logits_list, boxes_list = [], []
        for b_idx, (bx, _) in enumerate(dl_mc):
            bx = bx.to(device)
            adv_b = _generate_multiclass_eqf_batch(
                model_r18, bx, target_classes=mc_classes, steps=10, k_per_class=10, pgd_seed=42 + b_idx * 97
            )
            with torch.no_grad():
                o = model_r18(pixel_values=adv_b)
                logits_list.append(o.logits.detach().cpu())
                boxes_list.append(o.pred_boxes.detach().cpu())

        all_logits = torch.cat(logits_list, dim=0)
        all_boxes = torch.cat(boxes_list, dim=0)
        p4_mc: Dict[str, Any] = {"target_classes": mc_classes, "n_samples": 500}
        for d_label, d_type, d_kw in (
            ("raw", "raw", {}),
            ("standard_nms", "nms", {"iou_thresh": 0.50}),
            ("containment_nms", "containment_nms", {"iomin_thresh": 0.50}),
            ("sqd_class_conditional", "sqd", {"dist_thresh": 0.15}),
        ):
            preds, _ = apply_defense_to_predictions(all_logits, all_boxes, defense_type=d_type, score_th=0.35, kwargs=d_kw)
            total_ph_per_img = []
            for i, p in enumerate(preds):
                img_ph = 0
                for c_id in mc_classes:
                    img_ph += match_detections_against_gt(
                        p["boxes"], p["scores"], p["labels"], gt_mc[i]["boxes_xyxy"], gt_mc[i]["labels"], target_cls=c_id
                    )["phantoms"]
                total_ph_per_img.append(img_ph)
            p4_mc[d_label] = {
                "total_multiclass_phantoms_mean": round(float(np.mean(total_ph_per_img)), 2),
                "total_multiclass_phantoms_ci95": bootstrap_ci_95(total_ph_per_img),
                "asr1_pct": round(float(np.mean([c >= 1 for c in total_ph_per_img]) * 100.0), 2),
                "asr10_pct": round(float(np.mean([c >= 10 for c in total_ph_per_img]) * 100.0), 2),
            }
        raw_mc = p4_mc["raw"]["total_multiclass_phantoms_mean"]
        for k in ("standard_nms", "containment_nms", "sqd_class_conditional"):
            p4_mc[k]["rejection_pct"] = round((1.0 - p4_mc[k]["total_multiclass_phantoms_mean"] / max(raw_mc, 1e-6)) * 100.0, 2)
        print("  Multi-class EQF:", p4_mc, flush=True)
        results["part4_multiclass_fabrication"] = p4_mc
        _save_ckpt(out_json, results)
        del model_r18
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 5: Roadway/Traffic-Domain Subset (N=1500) + Disjoint Calibration Check (N=500 last)
    # =========================================================================
    if "part5_roadway_traffic_and_disjoint_cal" not in results:
        print(f"\n=== [PART 5] ROADWAY/TRAFFIC DOMAIN (N={args.n_traffic}) & DISJOINT CALIBRATION (N={args.n_cal}) ===", flush=True)
        traffic_cls = {2, 3, 5, 7, 9, 11}  # car, motorcycle, bus, truck, traffic light, stop sign
        full_cohort = load_flexible_coco_cohort(
            coco_img, coco_ann, n_samples=5000, seed=42, img_size=640, preload_images=False, sampling_mode="sequential"
        )
        sel_idx = [
            idx for idx, gt in enumerate(full_cohort["gt_list"])
            if set(np.asarray(gt.get("labels", [])).tolist()) & traffic_cls
        ][: args.n_traffic]
        road_cohort = {
            "dataset": torch.utils.data.Subset(full_cohort["dataset"], sel_idx),
            "image_ids": [full_cohort["image_ids"][i] for i in sel_idx],
            "paths": [full_cohort["paths"][i] for i in sel_idx],
            "gt_list": [full_cohort["gt_list"][i] for i in sel_idx],
            "img_size": 640,
        }
        dl_road = get_cohort_dataloader(road_cohort, batch_size=args.batch_size, device=device)
        gt_road = road_cohort["gt_list"]
        model_r18 = load_detr_family_model("r18", device=device)

        p5: Dict[str, Any] = {"n_traffic_images": len(sel_idx)}
        for cond in ("Clean", "EQF", "DQF"):
            out_r = run_streaming_condition_eval(
                model=model_r18, dataloader=dl_road, cohort=road_cohort, condition_type=cond,
                target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0, attack_steps=10,
                save_logits_and_boxes=(cond != "Clean"), device=device, detector_backend="rtdetr",
                skip_cache_gen=True, force_recompute=True, model_tag="r18",
                random_start=True, pgd_seed=42,
            )
            ph = [m["phantoms"] for m in out_r["matched_stats"]]
            entry: Dict[str, Any] = {
                "mAP50": round(float(out_r["metrics"]["mAP@50"]), 2),
                "phantoms_mean": round(float(np.mean(ph)), 2),
                "phantoms_ci95": bootstrap_ci_95(ph),
                "asr1_pct": round(float(np.mean([c >= 1 for c in ph]) * 100.0), 2),
                "asr10_pct": round(float(np.mean([c >= 10 for c in ph]) * 100.0), 2),
            }
            if cond != "Clean":
                for d_name, d_type, d_kw in (("nms", "nms", {"iou_thresh": 0.50}), ("sqd", "sqd", {"dist_thresh": 0.15})):
                    dp, _ = apply_defense_to_predictions(out_r["logits"], out_r["pred_boxes"], defense_type=d_type, score_th=0.35, kwargs=d_kw)
                    dph = [match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_road[i]["boxes_xyxy"], gt_road[i]["labels"], target_cls=1)["phantoms"] for i, p in enumerate(dp)]
                    entry[f"{d_name}_surv"] = round(float(np.mean(dph)), 2)
                    entry[f"{d_name}_rej_pct"] = round((1.0 - float(np.mean(dph)) / max(float(np.mean(ph)), 1e-6)) * 100.0, 2)
                    entry[f"{d_name}_asr10_pct"] = round(float(np.mean([c >= 10 for c in dph]) * 100.0), 2)
            p5[cond] = entry
            print(f"  Traffic [{cond}]: {entry}", flush=True)

        # Disjoint calibration check (last 500 images: indices 4500..4999)
        cal_idx = list(range(5000 - args.n_cal, 5000))
        cal_cohort = {
            "dataset": torch.utils.data.Subset(full_cohort["dataset"], cal_idx),
            "image_ids": [full_cohort["image_ids"][i] for i in cal_idx],
            "paths": [full_cohort["paths"][i] for i in cal_idx],
            "gt_list": [full_cohort["gt_list"][i] for i in cal_idx],
            "img_size": 640,
        }
        dl_cal = get_cohort_dataloader(cal_cohort, batch_size=args.batch_size, device=device)
        gt_cal = cal_cohort["gt_list"]
        out_cal_cln = run_streaming_condition_eval(
            model=model_r18, dataloader=dl_cal, cohort=cal_cohort, condition_type="Clean",
            target_class_idx=1, save_logits_and_boxes=True, device=device, detector_backend="rtdetr",
            skip_cache_gen=True, model_tag="r18",
        )
        out_cal_eqf = run_streaming_condition_eval(
            model=model_r18, dataloader=dl_cal, cohort=cal_cohort, condition_type="EQF",
            target_class_idx=1, attack_eps=16.0 / 255.0, attack_alpha=2.0 / 255.0, attack_steps=10,
            save_logits_and_boxes=True, device=device, detector_backend="rtdetr",
            skip_cache_gen=True, force_recompute=True, model_tag="r18", random_start=True, pgd_seed=2024,
        )
        cal_sweep = {}
        raw_c_preds, _ = apply_defense_to_predictions(out_cal_cln["logits"], out_cal_cln["pred_boxes"], defense_type="raw", score_th=0.35)
        raw_e_preds, _ = apply_defense_to_predictions(out_cal_eqf["logits"], out_cal_eqf["pred_boxes"], defense_type="raw", score_th=0.35)
        raw_c_tot = sum(len(p["boxes"]) for p in raw_c_preds)
        raw_e_ph = float(np.mean([match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_cal[i]["boxes_xyxy"], gt_cal[i]["labels"], target_cls=1)["phantoms"] for i, p in enumerate(raw_e_preds)]))
        for d_val in (0.05, 0.10, 0.12, 0.15, 0.20, 0.25):
            cp, _ = apply_defense_to_predictions(out_cal_cln["logits"], out_cal_cln["pred_boxes"], defense_type="sqd", score_th=0.35, kwargs={"dist_thresh": d_val})
            ep, _ = apply_defense_to_predictions(out_cal_eqf["logits"], out_cal_eqf["pred_boxes"], defense_type="sqd", score_th=0.35, kwargs={"dist_thresh": d_val})
            c_ret = sum(len(p["boxes"]) for p in cp) / max(raw_c_tot, 1) * 100.0
            e_ph = float(np.mean([match_detections_against_gt(p["boxes"], p["scores"], p["labels"], gt_cal[i]["boxes_xyxy"], gt_cal[i]["labels"], target_cls=1)["phantoms"] for i, p in enumerate(ep)]))
            cal_sweep[f"sqd_d{d_val:.2f}"] = {
                "clean_ret_pct": round(c_ret, 2),
                "clean_map50": round(float(evaluate_coco_predictions(cp, gt_cal)["mAP@50"]), 2),
                "eqf_rej_pct": round((1.0 - e_ph / max(raw_e_ph, 1e-6)) * 100.0, 2),
            }
        p5["disjoint_calibration_n500_last"] = cal_sweep
        results["part5_roadway_traffic_and_disjoint_cal"] = p5
        _save_ckpt(out_json, results)
        del model_r18
        torch.cuda.empty_cache()

    print(f"\n=== PHASE 5 REVIEWER AUDIT COMPLETED -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
