# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.tasks.task5_causal_mechanism
Mục đích: CLI Task 5 - Phẫu thuật Nhân quả 2x2 (Causal Surgery: Encoder Memory vs Query Selection)
chuẩn mực khoa học Paper 1 & Paper 2:
  - Hỗ trợ đa kiến trúc RT-DETR (--model r18 / r50 / r101 / rtdetrv2_r18 ...).
  - Thực thi can thiệp nhân quả 2x2 ghép cặp theo từng ảnh:
      Clean (0,0), Memory-Only (1,0), Query-Only (0,1), Full Attack (1,1), kèm chỉ số index-level.
  - Tính đầy đủ:
      * Paired Wilcoxon Signed-Rank + Bootstrap 95% CI + Rank-Biserial r_rb + Holm-Bonferroni.
      * Repeated-Measures 2x2 ANOVA (F, p, Partial eta_p^2, Condition SS Share, L1 Marginal Share).
  - Xuất tự động chuẩn cấu trúc Paper 1:
      * outputs/causal_mechanism_telemetry.json
      * outputs/summary_json/table5_causal_surgery.json
      * outputs/raw_csv/causal_surgery_per_image.csv
      * outputs/audit_streams/causal_surgery_audit.jsonl
"""

import csv
import datetime
import hashlib
import json
import logging
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from transformers import RTDetrForObjectDetection

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.attacks.phantom_attacks import generate_batch_adversarial
from paper_2_phantom_fabrication.core.model_loader import load_detr_family_model
from paper_2_phantom_fabrication.core.causal_surgery import (
    ARM_NAMES,
    evaluate_decoded_image,
    foreground_query_fraction,
    query_overlap,
    run_factorial_interventions,
)
from paper_2_phantom_fabrication.core.coco_gt import discover_coco_annotations, load_flexible_coco_cohort
from paper_2_phantom_fabrication.core.mechanism_instrumentation import extract_encoder_components
from paper_2_phantom_fabrication.experiments.audit_logger import AuditLogger
from paper_2_phantom_fabrication.experiments.config import (
    CAUSAL_BOOTSTRAP_REPLICATES,
    CAUSAL_BOOTSTRAP_SEED,
    CAUSAL_DEFAULT_ALPHA,
    CAUSAL_DEFAULT_COHORT_SEED,
    CAUSAL_DEFAULT_COHORT_SIZE,
    CAUSAL_DEFAULT_EPSILON,
    CAUSAL_DEFAULT_IMAGE_SIZE,
    CAUSAL_DEFAULT_PGD_STEPS,
    CAUSAL_DEFAULT_TARGET_CLASS,
    CAUSAL_DQF_FAKE_QUERIES,
    CAUSAL_EQF_FAKE_QUERIES,
    CAUSAL_FG_PRESERVATION_WEIGHT,
    CAUSAL_IOU_MATCH_THRESHOLD,
    CAUSAL_MAX_DETECTIONS,
    CAUSAL_PHANTOM_IOU_MAX,
    CAUSAL_SCORE_THRESHOLD,
    DEFAULT_CAUSAL_ATTACKS,
    TELEMETRY_SCHEMA_VERSION,
    get_audit_streams_dir,
    get_model_name,
    get_model_tag,
    get_raw_csv_dir,
    get_summary_json_dir,
    resolve_model_name,
    update_experiment_paths,
)
from paper_2_phantom_fabrication.utils.cli import create_base_parser, resolve_effective_num_images
from paper_2_phantom_fabrication.utils.device import clear_gpu_memory, detect_hardware, setup_cpu_threads
from paper_2_phantom_fabrication.utils.io_helpers import compute_sha256_file, save_json
from paper_2_phantom_fabrication.utils.stats import (
    holm_bonferroni_adjust,
    paired_bootstrap_wilcoxon,
    repeated_measures_2x2_anova,
    wilson_score_interval,
)

logger = logging.getLogger("Paper2CausalMechanism")
ALLOWED_ATTACKS = {"EQF", "EQF_Preserve", "RAB_EQF", "DQF", "Untargeted_PGD"}
ARMS = ARM_NAMES


def _slice_components(components: Dict[str, Any], batch_index: int) -> Dict[str, Any]:
    batch_keys = {
        "target", "source_flatten", "init_reference_points", "native_logits",
        "native_pred_boxes", "output_memory", "enc_outputs_coord_logits",
        "topk_ind", "enc_outputs_class",
    }
    return {
        key: value[batch_index:batch_index + 1] if key in batch_keys else value
        for key, value in components.items()
    }


def _summarize(per_image: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_attack: Dict[str, Any] = {}
    for attack in sorted({row["attack"] for row in per_image}):
        attack_rows = [row for row in per_image if row["attack"] == attack]
        arm_summary: Dict[str, Any] = {}
        for arm in ARMS:
            records = [row["arms"][arm] for row in attack_rows]
            phantoms = np.asarray([r["phantoms"] for r in records], dtype=np.float64)
            asr_count = int(sum(r["asr_1"] for r in records))
            n = len(records)
            arm_summary[arm] = {
                "n_images": n,
                "phantoms_per_image_mean": float(phantoms.mean()),
                "phantoms_per_image_std": float(phantoms.std(ddof=1)) if n > 1 else 0.0,
                "asr_1_pct": 100.0 * asr_count / max(n, 1),
                "asr_1_wilson_95": list(wilson_score_interval(asr_count, n)),
                "precision_pct_mean": float(np.mean([r["precision_pct"] for r in records])),
                "recall_pct_mean": float(np.mean([r["recall_pct"] for r in records])),
                "phantoms_by_scale": {
                    level: int(sum(r["phantoms_by_scale"][level] for r in records))
                    for level in ("S3", "S4", "S5")
                },
            }

        contrast_pairs = {
            "attack_vs_clean": ("clean", "attack"),
            "memory_only_vs_clean": ("clean", "memory_only"),
            "query_only_vs_clean": ("clean", "query_only"),
            "memory_only_index_vs_clean": ("clean", "memory_only_index"),
            "query_only_index_vs_clean": ("clean", "query_only_index"),
            "attack_vs_memory_only": ("memory_only", "attack"),
            "attack_vs_query_only": ("query_only", "attack"),
        }
        hypotheses: Dict[str, Any] = {}
        for offset, (name, (reference_arm, comparison_arm)) in enumerate(contrast_pairs.items()):
            reference = np.asarray([row["arms"][reference_arm]["phantoms"] for row in attack_rows], dtype=np.float64)
            comparison = np.asarray([row["arms"][comparison_arm]["phantoms"] for row in attack_rows], dtype=np.float64)
            hypotheses[name] = paired_bootstrap_wilcoxon(
                reference,
                comparison,
                n_boot=CAUSAL_BOOTSTRAP_REPLICATES,
                seed=CAUSAL_BOOTSTRAP_SEED + offset,
            )

        arm_counts = {
            arm: np.asarray([row["arms"][arm]["phantoms"] for row in attack_rows], dtype=np.float64)
            for arm in ARMS
        }
        zero = np.zeros(len(attack_rows), dtype=np.float64)
        factorial_vectors = {
            "memory_main_effect": 0.5 * (
                arm_counts["attack"] + arm_counts["memory_only"]
                - arm_counts["query_only"] - arm_counts["clean"]
            ),
            "query_main_effect": 0.5 * (
                arm_counts["attack"] + arm_counts["query_only"]
                - arm_counts["memory_only"] - arm_counts["clean"]
            ),
            "memory_query_interaction": (
                arm_counts["attack"] - arm_counts["memory_only"]
                - arm_counts["query_only"] + arm_counts["clean"]
            ),
        }
        factorial_results: Dict[str, Any] = {}
        for offset, (name, effect) in enumerate(factorial_vectors.items(), start=len(hypotheses)):
            factorial_results[name] = paired_bootstrap_wilcoxon(
                zero,
                effect,
                n_boot=CAUSAL_BOOTSTRAP_REPLICATES,
                seed=CAUSAL_BOOTSTRAP_SEED + offset,
            )
            hypotheses[name] = factorial_results[name]

        adjusted = holm_bonferroni_adjust([value["wilcoxon_p_value"] for value in hypotheses.values()])
        for value, adjusted_p in zip(hypotheses.values(), adjusted):
            value["holm_p_value"] = float(adjusted_p)

        # Repeated-Measures 2x2 ANOVA chuẩn Paper 1 (khi N >= 2)
        rm_anova: Optional[Dict[str, Any]] = None
        if len(attack_rows) >= 2:
            try:
                rm_anova = repeated_measures_2x2_anova(
                    y_00=arm_counts["clean"],
                    y_11=arm_counts["attack"],
                    y_10=arm_counts["memory_only"],
                    y_01=arm_counts["query_only"],
                    n_boot=CAUSAL_BOOTSTRAP_REPLICATES,
                    seed=CAUSAL_BOOTSTRAP_SEED,
                )
            except Exception as exc:
                logger.warning(f"Không thể tính Repeated-Measures 2x2 ANOVA cho {attack}: {exc}")

        by_attack[attack] = {
            "n_images": len(attack_rows),
            "arms": arm_summary,
            "paired_phantom_contrasts": {name: hypotheses[name] for name in contrast_pairs},
            "factorial_effects": factorial_results,
            "repeated_measures_2x2_anova": rm_anova,
            "multiplicity_correction": "Holm-Bonferroni across seven arm contrasts and three 2x2 factorial effects within this attack",
        }
    return {"by_attack": by_attack}


def run_causal_mechanism(
    image_folder: str,
    annotations_path: Optional[str],
    output_dir: str,
    device: str = "auto",
    batch_size: int = 1,
    n_samples: int = CAUSAL_DEFAULT_COHORT_SIZE,
    cohort_seed: int = CAUSAL_DEFAULT_COHORT_SEED,
    attacks: Sequence[str] = DEFAULT_CAUSAL_ATTACKS,
    epsilon: float = CAUSAL_DEFAULT_EPSILON,
    alpha: float = CAUSAL_DEFAULT_ALPHA,
    steps: int = CAUSAL_DEFAULT_PGD_STEPS,
    target_class: int = CAUSAL_DEFAULT_TARGET_CLASS,
    model_name: Optional[str] = None,
    random_start: bool = False,
) -> Dict[str, Any]:
    """Thực thi thí nghiệm Phẫu thuật Nhân quả 2x2 ghép cặp trên một checkpoint và cohort."""
    normalized_attacks = [name.strip() for name in attacks if name.strip()]
    invalid = sorted(set(normalized_attacks) - ALLOWED_ATTACKS)
    if invalid:
        raise ValueError(f"Unsupported causal attack(s): {invalid}; choose from {sorted(ALLOWED_ATTACKS)}")
    if not normalized_attacks:
        raise ValueError("At least one attack condition is required")
    if len(set(normalized_attacks)) != len(normalized_attacks):
        raise ValueError("Attack conditions must be unique")
    if batch_size < 1 or steps < 1 or epsilon <= 0 or alpha <= 0 or alpha > epsilon:
        raise ValueError("Invalid batch size or PGD configuration")

    hardware = detect_hardware(device)
    device_obj = torch.device(hardware["primary_device"])
    model_id = resolve_model_name(model_name or get_model_name())
    m_tag = get_model_tag(model_id)

    model = load_detr_family_model(model_id, device=device_obj)
    if not 0 <= target_class < int(model.config.num_labels):
        raise ValueError(f"target_class must be in [0, {int(model.config.num_labels) - 1}]")

    ann_resolved = discover_coco_annotations(Path(image_folder), annotations_path)
    cohort = load_flexible_coco_cohort(
        image_folder=image_folder,
        annotations_path=ann_resolved,
        n_samples=n_samples,
        seed=cohort_seed,
        img_size=CAUSAL_DEFAULT_IMAGE_SIZE,
        id2label=model.config.id2label,
        preload_images=False,
    )
    dataset = cohort["dataset"]
    if len(dataset) == 0 or len(cohort["gt_list"]) != len(dataset):
        raise RuntimeError("Cohort/ground-truth alignment is empty or inconsistent")

    out_dir = Path(output_dir).resolve()
    update_experiment_paths(output_dir=out_dir, model=model_id)

    run_id = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    run_dir = out_dir / "causal_mechanism" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    raw_csv_run = run_dir / "per_image_arms.csv"
    raw_csv_std = get_raw_csv_dir() / "causal_surgery_per_image.csv"
    audit_path = get_audit_streams_dir() / "causal_surgery_audit.jsonl"
    audit = AuditLogger(audit_path)

    ann_path = Path(cohort["ann_file"])
    image_ids = [int(value) for value in cohort["image_ids"]]
    metadata = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "run_id": run_id,
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "experiment": "paper2_causal_memory_query_factorial",
        "checkpoint": model_id,
        "model_tag": m_tag,
        "checkpoint_revision": getattr(model.config, "_commit_hash", None),
        "cohort_seed": int(cohort_seed),
        "seed_semantics": "random cohort subsampling only; pretrained weights are fixed",
        "n_images": len(dataset),
        "image_ids": image_ids,
        "annotations_path": str(ann_path.resolve()),
        "annotations_sha256": compute_sha256_file(ann_path),
        "image_folder": str(Path(image_folder).resolve()),
        "resolution": [CAUSAL_DEFAULT_IMAGE_SIZE, CAUSAL_DEFAULT_IMAGE_SIZE],
        "attacks": normalized_attacks,
        "target_class_index": int(target_class),
        "target_class_name": str(model.config.id2label.get(int(target_class), f"class_{target_class}")),
        "score_threshold": CAUSAL_SCORE_THRESHOLD,
        "max_detections": CAUSAL_MAX_DETECTIONS,
        "iou_match_threshold": CAUSAL_IOU_MATCH_THRESHOLD,
        "phantom_iou_max": CAUSAL_PHANTOM_IOU_MAX,
        "epsilon_linf": float(epsilon),
        "alpha": float(alpha),
        "pgd_steps": int(steps),
        "random_start": bool(random_start),
        "attack_objective": {
            "eqf_fake_queries": CAUSAL_EQF_FAKE_QUERIES,
            "dqf_fake_queries": CAUSAL_DQF_FAKE_QUERIES,
            "foreground_preservation_weight": CAUSAL_FG_PRESERVATION_WEIGHT,
        },
        "batch_size": int(batch_size),
        "hardware": hardware,
        "factorial_design": {
            "memory_state": ["clean", "attacked"],
            "query_state": ["clean", "attacked"],
            "arms": list(ARMS),
        },
    }
    config_payload = json.dumps(model.config.to_dict(), sort_keys=True, default=str).encode("utf-8")
    metadata["model_config_sha256"] = hashlib.sha256(config_payload).hexdigest()
    audit.write({"record_type": "run_started", "run_id": run_id, "metadata": metadata})

    per_image: List[Dict[str, Any]] = []
    csv_fieldnames = [
        "image_id", "model_tag", "attack", "arm", "phantoms", "asr_1", "asr_3", "active", "tp", "fp",
        "precision_pct", "recall_pct", "topk_overlap", "clean_fg_query_fraction",
        "attack_fg_query_fraction", "memory_relative_l2", "phantoms_s3", "phantoms_s4", "phantoms_s5",
    ]
    t0 = time.perf_counter()

    with raw_csv_run.open("w", newline="", encoding="utf-8") as s_run, \
         raw_csv_std.open("w", newline="", encoding="utf-8") as s_std:
        w_run = csv.DictWriter(s_run, fieldnames=csv_fieldnames)
        w_std = csv.DictWriter(s_std, fieldnames=csv_fieldnames)
        w_run.writeheader()
        w_std.writeheader()

        for start in range(0, len(dataset), batch_size):
            stop = min(start + batch_size, len(dataset))
            batch_items = [dataset[index] for index in range(start, stop)]
            images = torch.stack([item[0] for item in batch_items]).to(device_obj)
            batch_indices = [int(item[1]) for item in batch_items]
            clean_components_batch = extract_encoder_components(model, images)
            clean_cache: Dict[int, Dict[str, Any]] = {}

            for local_index, cohort_index in enumerate(batch_indices):
                gt = cohort["gt_list"][cohort_index]
                clean_comp = _slice_components(clean_components_batch, local_index)
                clean_decoded = {
                    "logits": clean_comp["native_logits"],
                    "pred_boxes": clean_comp["native_pred_boxes"],
                }
                clean_cache[cohort_index] = {
                    "components": clean_comp,
                    "decoded": clean_decoded,
                    "metrics": evaluate_decoded_image(
                        clean_decoded["logits"][0], clean_decoded["pred_boxes"][0], clean_comp["topk_ind"][0],
                        clean_comp["spatial_shapes_list"], gt,
                        target_class=target_class,
                        score_threshold=CAUSAL_SCORE_THRESHOLD,
                        max_detections=CAUSAL_MAX_DETECTIONS,
                    ),
                }

            for attack_name in normalized_attacks:
                images_adv = generate_batch_adversarial(
                    model=model,
                    bx=images,
                    attack_type=attack_name,
                    target_class_idx=target_class,
                    epsilon=epsilon,
                    alpha=alpha,
                    steps=steps,
                    k_fake_eqf=CAUSAL_EQF_FAKE_QUERIES,
                    k_fake_dqf=CAUSAL_DQF_FAKE_QUERIES,
                    lambda_fg_preserve=CAUSAL_FG_PRESERVATION_WEIGHT,
                    random_start=random_start,
                    pgd_seed=cohort_seed + start if random_start else None,
                )
                delta = images_adv - images
                max_delta = float(delta.abs().max().item())
                if max_delta > epsilon + 1e-6 or images_adv.min().item() < -1e-6 or images_adv.max().item() > 1.0 + 1e-6:
                    raise RuntimeError(f"{attack_name} violated the L_inf/pixel constraint: max_delta={max_delta:.8f}")
                attack_components_batch = extract_encoder_components(model, images_adv)

                for local_index, cohort_index in enumerate(batch_indices):
                    image_id = int(cohort["image_ids"][cohort_index])
                    gt = cohort["gt_list"][cohort_index]
                    clean_comp = clean_cache[cohort_index]["components"]
                    attack_comp = _slice_components(attack_components_batch, local_index)
                    outputs = run_factorial_interventions(model, clean_comp, attack_comp)
                    topk_overlap_value = query_overlap(clean_comp["topk_ind"][0], attack_comp["topk_ind"][0])
                    clean_fg_fraction = foreground_query_fraction(clean_comp, gt.get("boxes_xyxy", []))
                    attack_fg_fraction = foreground_query_fraction(attack_comp, gt.get("boxes_xyxy", []))
                    memory = clean_comp["source_flatten"].float()
                    attacked_memory = attack_comp["source_flatten"].float()
                    memory_rel_l2 = float((attacked_memory - memory).norm().item() / max(memory.norm().item(), 1e-12))
                    arm_metrics: Dict[str, Dict[str, Any]] = {}
                    image_record: Dict[str, Any] = {
                        "image_id": image_id,
                        "cohort_index": cohort_index,
                        "attack": attack_name,
                        "max_linf_observed": max_delta,
                        "topk_overlap": topk_overlap_value,
                        "clean_fg_query_fraction": clean_fg_fraction,
                        "attack_fg_query_fraction": attack_fg_fraction,
                        "memory_relative_l2": memory_rel_l2,
                        "arms": arm_metrics,
                    }
                    for arm in ARMS:
                        if arm == "clean":
                            metric = clean_cache[cohort_index]["metrics"]
                        else:
                            query_index_source = (
                                clean_comp if arm in ("memory_only", "memory_only_index") else attack_comp
                            )
                            metric = evaluate_decoded_image(
                                outputs[arm]["logits"][0], outputs[arm]["pred_boxes"][0],
                                query_index_source["topk_ind"][0],
                                clean_comp["spatial_shapes_list"], gt,
                                target_class=target_class,
                                score_threshold=CAUSAL_SCORE_THRESHOLD,
                                max_detections=CAUSAL_MAX_DETECTIONS,
                            )
                        arm_metrics[arm] = metric
                        row_dict = {
                            "image_id": image_id,
                            "model_tag": m_tag,
                            "attack": attack_name,
                            "arm": arm,
                            "phantoms": metric["phantoms"],
                            "asr_1": metric["asr_1"],
                            "asr_3": metric["asr_3"],
                            "active": metric["active"],
                            "tp": metric["tp"],
                            "fp": metric["fp"],
                            "precision_pct": metric["precision_pct"],
                            "recall_pct": metric["recall_pct"],
                            "topk_overlap": topk_overlap_value,
                            "clean_fg_query_fraction": clean_fg_fraction,
                            "attack_fg_query_fraction": attack_fg_fraction,
                            "memory_relative_l2": memory_rel_l2,
                            "phantoms_s3": metric["phantoms_by_scale"]["S3"],
                            "phantoms_s4": metric["phantoms_by_scale"]["S4"],
                            "phantoms_s5": metric["phantoms_by_scale"]["S5"],
                        }
                        w_run.writerow(row_dict)
                        w_std.writerow(row_dict)
                    per_image.append(image_record)
                    audit.write({"record_type": "paired_image_condition", **image_record})
            logger.info("Processed causal cohort images %d-%d / %d", start + 1, stop, len(dataset))

    summary = _summarize(per_image)
    elapsed_seconds = time.perf_counter() - t0
    audit.write({"record_type": "run_completed", "run_id": run_id, "elapsed_seconds": elapsed_seconds})

    out_json = out_dir / "causal_mechanism_telemetry.json"
    summary_json_path = get_summary_json_dir() / "table5_causal_surgery.json"

    result = {
        "metadata": {**metadata, "elapsed_seconds": elapsed_seconds},
        "summary": summary,
        "raw_artifacts": {
            "per_image_csv": str(raw_csv_std),
            "run_per_image_csv": str(raw_csv_run),
            "audit_jsonl": str(audit_path),
            "summary_json": str(summary_json_path),
            "telemetry_json": str(out_json),
        },
    }
    save_json(result, out_json)
    save_json(result, summary_json_path)

    del model
    clear_gpu_memory()
    return result


def main() -> None:
    parser = create_base_parser("2x2 Causal Surgery Factorial Intervention (Table 5)", task_name="Task 5")
    parser.add_argument("--cohort_seed", type=int, default=0, help="Alias cho --dataset_seed")
    parser.add_argument("--attacks", default=",".join(DEFAULT_CAUSAL_ATTACKS), help="Danh sách attacks phẫu thuật nhân quả")
    parser.add_argument("--epsilon", type=float, default=CAUSAL_DEFAULT_EPSILON, help="Ngân sách nhiễu L_inf")
    parser.add_argument("--alpha", type=float, default=CAUSAL_DEFAULT_ALPHA, help="Kích thước bước PGD")
    parser.add_argument("--steps", type=int, default=0, help="Alias cho --pgd_steps")
    args = parser.parse_args()

    setup_cpu_threads(args.threads)
    eff_num_images = resolve_effective_num_images(args, fallback=CAUSAL_DEFAULT_COHORT_SIZE)
    eff_steps = int(args.steps) if int(args.steps) > 0 else int(args.pgd_steps)
    eff_seed = int(args.cohort_seed) if int(args.cohort_seed) > 0 else int(args.dataset_seed)
    eff_batch = args.batch_size if args.batch_size is not None and args.batch_size > 0 else 1
    resolved_model = resolve_model_name(args.model)

    print("=" * 80)
    print(" [TASK 5] 2x2 CAUSAL SURGERY (ENCODER MEMORY vs QUERY SELECTION)")
    print(f" Mô hình     : {resolved_model}")
    print(f" Thư mục ảnh : {args.folder_image} | N={eff_num_images} | Seed={eff_seed}")
    print(f" Attacks     : {args.attacks} | steps={eff_steps} | random_start={args.random_start}")
    print("=" * 80)

    result = run_causal_mechanism(
        image_folder=args.folder_image,
        annotations_path=args.annotations,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=eff_batch,
        n_samples=eff_num_images,
        cohort_seed=eff_seed,
        attacks=args.attacks.split(","),
        epsilon=args.epsilon,
        alpha=args.alpha,
        steps=eff_steps,
        target_class=args.target_class,
        model_name=resolved_model,
        random_start=args.random_start,
    )
    print(f"\n[HOÀN TẤT TASK 5] Đã lưu kết quả Phẫu thuật Nhân quả tại: {result['raw_artifacts']['summary_json']}")


if __name__ == "__main__":
    main()
