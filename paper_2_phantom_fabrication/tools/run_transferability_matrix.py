# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.tools.run_transferability_matrix
Mục đích: Thực nghiệm Black-Box Cross-Architecture Transferability Matrix (Table 7)
cho Paper 2 ("thừa còn hơn thiếu" — giải quyết câu hỏi phản biện về khả năng tấn công
chuyển giao hộp đen giữa các thế hệ RT-DETR và họ YOLO):
  - Sinh mẫu đối kháng (EQF, DQF, TOG_Fabrication, Daedalus_Flood) trên mô hình nguồn
    (vd: RT-DETR-R18VD, RT-DETR-R50VD).
  - Chuyển giao trực tiếp (Zero-Query Black-Box) sang các mô hình đích:
    RT-DETR-R18VD, RT-DETR-R50VD, RT-DETRv2-R18VD, YOLOv8s (NMS-based CNN), YOLOv10s (NMS-free CNN).
  - Đo lường mAP@50, ASR@1, ASR@3, Phantoms/img, Precision trên từng cặp (Source -> Target).
  - Xuất chuẩn Strict Provenance:
      * outputs/summary_json/table7_transferability_matrix.json
      * outputs/tables/table7_transferability_matrix.{tex,csv,md}
"""

import argparse
import csv
import datetime
import gc
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm
from transformers import AutoModelForObjectDetection

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.attacks.phantom_attacks import generate_batch_adversarial
from paper_2_phantom_fabrication.core.coco_gt import (
    discover_coco_annotations,
    evaluate_coco_predictions,
    load_flexible_coco_cohort,
    postprocess_rtdetr_predictions,
)
from paper_2_phantom_fabrication.core.matcher import match_detections_against_gt
from paper_2_phantom_fabrication.core.metrics import compute_phantom_metrics
from paper_2_phantom_fabrication.experiments.config import (
    COCO_ANN_FILE,
    COCO_VAL_DIR,
    OUTPUTS_DIR,
    get_img_size,
    get_model_tag,
    resolve_model_name,
    resolve_pgd_schedule,
)
from paper_2_phantom_fabrication.experiments.streaming_evaluator import get_cohort_dataloader
from paper_2_phantom_fabrication.utils.device import clear_gpu_memory, detect_hardware, setup_cpu_threads
from paper_2_phantom_fabrication.utils.io_helpers import save_json


def _is_yolo_spec(spec: str) -> bool:
    s = spec.strip().lower()
    return s.startswith("yolo") or s.endswith(".pt")


def _eval_target_on_adv_batches(
    target_spec: str,
    adv_batches: List[torch.Tensor],
    batch_indices_list: List[List[int]],
    gt_list: List[Dict[str, Any]],
    target_class: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Đánh giá một mô hình đích (HuggingFace DETR/RT-DETR hoặc Ultralytics YOLO) trên các lô ảnh đối kháng."""
    matched_stats: List[Dict[str, Any]] = []
    preds_oper: List[Dict[str, np.ndarray]] = []

    if _is_yolo_spec(target_spec):
        from ultralytics import YOLO
        y_model = YOLO(target_spec)
        for adv_b, b_idx in zip(adv_batches, batch_indices_list):
            for i in range(adv_b.shape[0]):
                g_idx = b_idx[i]
                img_pil = TF.to_pil_image(adv_b[i].float().clamp(0.0, 1.0))
                y_out = y_model(img_pil, verbose=False, conf=0.35, iou=0.50)[0]
                pb = y_out.boxes.xyxyn.cpu().numpy()
                ps = y_out.boxes.conf.cpu().numpy()
                pl = y_out.boxes.cls.cpu().numpy().astype(int)
                preds_oper.append({"boxes": pb, "scores": ps, "labels": pl})
                gt_b = gt_list[g_idx]["boxes_xyxy"]
                gt_l = gt_list[g_idx]["labels"]
                matched_stats.append(match_detections_against_gt(pb, ps, pl, gt_b, gt_l, target_cls=target_class))
        del y_model
    else:
        resolved = resolve_model_name(target_spec)
        t_model = AutoModelForObjectDetection.from_pretrained(resolved).eval().to(device)
        with torch.no_grad():
            for adv_b, b_idx in zip(adv_batches, batch_indices_list):
                out = t_model(pixel_values=adv_b.float().to(device))
                logits_b = out.logits.detach().cpu()
                boxes_b = out.pred_boxes.detach().cpu()
                post_b = postprocess_rtdetr_predictions(logits_b, boxes_b, score_thresh=0.35, mode="per_query_max")
                for i, p_dict in enumerate(post_b):
                    g_idx = b_idx[i]
                    preds_oper.append(p_dict)
                    gt_b = gt_list[g_idx]["boxes_xyxy"]
                    gt_l = gt_list[g_idx]["labels"]
                    matched_stats.append(
                        match_detections_against_gt(
                            p_dict["boxes"], p_dict["scores"], p_dict["labels"], gt_b, gt_l, target_cls=target_class
                        )
                    )
        del t_model

    clear_gpu_memory()
    coco_m = evaluate_coco_predictions(preds_oper, gt_list)
    p_stats = compute_phantom_metrics(matched_stats)
    return {
        "mAP50": round(float(coco_m["mAP@50"]), 2),
        "mAP50_95": round(float(coco_m["mAP@50:95"]), 2),
        "phantoms_mean": round(float(np.mean([m["phantoms"] for m in matched_stats])), 2),
        "asr_1_pct": round(float(p_stats["asr_1_pct"]), 2),
        "asr_3_pct": round(float(p_stats["asr_3_pct"]), 2),
        "precision_mean": round(float(np.mean([m["precision"] for m in matched_stats])), 2),
    }


def run_transferability_matrix(
    folder_image: str,
    annotations_path: Optional[str],
    output_dir: Path,
    source_models: List[str],
    target_models: List[str],
    attacks: List[str],
    n_samples: int = 300,
    batch_size: int = 16,
    pgd_steps: int = 15,
    eps_255: int = 16,
    target_class: int = 1,
    seed: int = 42,
    device_str: str = "auto",
) -> Dict[str, Any]:
    """Chạy ma trận chuyển giao Black-Box Cross-Architecture và xuất JSON/CSV/LaTeX/MD."""
    hw = detect_hardware(device_str)
    device = torch.device(hw["primary_device"])
    img_size = int(get_img_size())
    ann_file = discover_coco_annotations(Path(folder_image), annotations_path)

    cohort = load_flexible_coco_cohort(
        image_folder=folder_image,
        annotations_path=ann_file,
        n_samples=n_samples,
        seed=seed,
        img_size=img_size,
        preload_images=False,
    )
    gt_list = cohort["gt_list"]
    dataloader = get_cohort_dataloader(cohort, batch_size=batch_size, device=device)

    eps = float(eps_255) / 255.0
    eff_steps, alpha = resolve_pgd_schedule(eps, base_steps=pgd_steps)

    matrix: Dict[str, Any] = {}
    flat_rows: List[List[Any]] = []

    for src in source_models:
        src_resolved = resolve_model_name(src)
        src_tag = get_model_tag(src_resolved)
        matrix[src_tag] = {}
        print(f"\n[TRANSFER] Đang nạp mô hình nguồn: {src_resolved}", flush=True)
        src_model = AutoModelForObjectDetection.from_pretrained(src_resolved).eval().to(device)

        for atk in attacks:
            print(f"  -> Đang sinh {atk} (eps={eps_255}/255, T={eff_steps}, N={len(cohort['dataset'])}) trên {src_tag}...", flush=True)
            adv_batches: List[torch.Tensor] = []
            batch_indices_list: List[List[int]] = []
            for batch_imgs, batch_idx in tqdm(dataloader, desc=f"Gen {src_tag}:{atk}", leave=False):
                bx = batch_imgs.to(device)
                adv_b = generate_batch_adversarial(
                    model=src_model,
                    bx=bx,
                    attack_type=atk,
                    target_class_idx=target_class,
                    epsilon=eps,
                    alpha=alpha,
                    steps=eff_steps,
                    random_start=True,
                    pgd_seed=seed,
                )
                # Lưu float16 trên CPU tiết kiệm 50% RAM
                adv_batches.append(adv_b.detach().cpu().half())
                batch_indices_list.append([int(x) for x in batch_idx])
                del bx, adv_b
            clear_gpu_memory()

            # Giải phóng tạm nguồn nếu VRAM nhỏ rồi đánh giá lần lượt các target
            src_model.cpu()
            clear_gpu_memory()

            matrix[src_tag][atk] = {}
            for tgt in target_models:
                tgt_label = tgt if _is_yolo_spec(tgt) else get_model_tag(resolve_model_name(tgt))
                try:
                    metrics = _eval_target_on_adv_batches(
                        target_spec=tgt,
                        adv_batches=adv_batches,
                        batch_indices_list=batch_indices_list,
                        gt_list=gt_list,
                        target_class=target_class,
                        device=device,
                    )
                    matrix[src_tag][atk][tgt_label] = metrics
                    flat_rows.append([
                        src_tag, atk, tgt_label,
                        metrics["mAP50"], metrics["asr_1_pct"], metrics["asr_3_pct"],
                        metrics["phantoms_mean"], metrics["precision_mean"],
                    ])
                    print(
                        f"     [Transfer] {src_tag} --({atk})--> {tgt_label}: "
                        f"ASR@1={metrics['asr_1_pct']:.1f}%, Phantoms={metrics['phantoms_mean']:.2f}, mAP50={metrics['mAP50']:.2f}%",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"     [CẢNH BÁO] Lỗi đánh giá đích {tgt}: {exc}", flush=True)
                    matrix[src_tag][atk][tgt_label] = {"error": str(exc)}

            del adv_batches, batch_indices_list
            gc.collect()
            src_model.to(device)

        del src_model
        clear_gpu_memory()

    out_dir = Path(output_dir).resolve()
    summary_dir = out_dir / "summary_json"
    tables_dir = out_dir / "tables"
    summary_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_samples": len(cohort["dataset"]),
        "eps_255": eps_255,
        "pgd_steps": eff_steps,
        "target_class": target_class,
        "source_models": source_models,
        "target_models": target_models,
        "attacks": attacks,
        "transfer_matrix": matrix,
    }
    save_json(payload, summary_dir / "table7_transferability_matrix.json")

    headers = ["Source", "Attack", "Target", "mAP@50 (%)", "ASR@1 (%)", "ASR@3 (%)", "Phantoms/Img", "Precision (%)"]
    with (tables_dir / "table7_transferability_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(flat_rows)

    md_lines = [
        "# Table 7: Black-Box Cross-Architecture Transferability Matrix",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in flat_rows:
        md_lines.append("| " + " | ".join(str(x) for x in r) + " |")
    (tables_dir / "table7_transferability_matrix.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[TRANSFER OK] Đã lưu Table 7 tại: {summary_dir / 'table7_transferability_matrix.json'}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 2 Black-Box Cross-Architecture Transferability Matrix")
    parser.add_argument("--folder_image", type=str, default=str(COCO_VAL_DIR))
    parser.add_argument("--annotations", type=str, default=str(COCO_ANN_FILE) if Path(COCO_ANN_FILE).exists() else None)
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR))
    parser.add_argument("--sources", type=str, default="r18,r50,rtdetrv2_r18,rtdetrv2_r50", help="Mô hình nguồn sinh mẫu đối kháng")
    parser.add_argument("--targets", type=str, default="r18,r50,rtdetrv2_r18,rtdetrv2_r50,yolov8s.pt,yolov10s.pt", help="Mô hình đích đánh giá chuyển giao")
    parser.add_argument("--attacks", type=str, default="EQF,DQF,TOG_Fabrication,Daedalus_Flood")
    parser.add_argument("--max_samples", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--pgd_steps", type=int, default=15)
    parser.add_argument("--eps_255", type=int, default=16)
    parser.add_argument("--target_class", type=int, default=1)
    parser.add_argument("--dataset_seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    setup_cpu_threads(args.threads)
    run_transferability_matrix(
        folder_image=args.folder_image,
        annotations_path=args.annotations,
        output_dir=Path(args.output_dir),
        source_models=[s.strip() for s in args.sources.split(",") if s.strip()],
        target_models=[t.strip() for t in args.targets.split(",") if t.strip()],
        attacks=[a.strip() for a in args.attacks.split(",") if a.strip()],
        n_samples=args.max_samples,
        batch_size=args.batch_size,
        pgd_steps=args.pgd_steps,
        eps_255=args.eps_255,
        target_class=args.target_class,
        seed=args.dataset_seed,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
