"""
End-to-end pipeline for Paper 9:
Edge Compression-Latency-Security Trade-off & SC-Retention Defense.
Evaluates R in {0%, 25%, 50%, 75%, 90%}, TTFT latency, Paired TOST,
SC-Retention vs baselines (FastV, VisionZip, PruMerge, Random, Full-Token),
and Adaptive Grid-Balanced Eviction limits.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from paper_9_token_pruning_tradeoff.attacks.adaptive_eviction_attacks import (
    adaptive_grid_balanced_eviction,
    adv_token_eviction,
)
from paper_9_token_pruning_tradeoff.core.adapters import (
    build_tiny_offline_edge_mllm,
    load_pretrained_edge_mllm,
)
from paper_9_token_pruning_tradeoff.core.config import Paper9Config
from paper_9_token_pruning_tradeoff.core.dataset_loader import (
    build_synthetic_qformer_dataset,
    QFormerSceneSample,
)
from paper_9_token_pruning_tradeoff.core.token_pruners import (
    compute_gt_token_eviction_rate,
    compute_token_saliency_scores,
)
from paper_9_token_pruning_tradeoff.defenses.sc_retention import prune_with_method
from paper_9_token_pruning_tradeoff.utils.provenance import write_provenance_manifest
from paper_9_token_pruning_tradeoff.utils.stats import paired_tost


def _require_key(d: Dict[str, Any], key: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing required metric key '{key}' in Paper 9 output.")
    return d[key]


_REAL_MODEL_MAP = {
    "llava": "llava-hf/llava-1.5-7b-hf",
    "qwen2_vl": "Qwen/Qwen2-VL-2B-Instruct",
    "paligemma": "google/paligemma-3b-mix-224",
}


def _load_coco_samples_for_p9(
    data_root: Path,
    num_samples: int,
    image_size: int,
    seed: int,
) -> List[QFormerSceneSample]:
    from PIL import Image

    val_dir = data_root / "coco5k" / "val2017"
    ann_file = data_root / "coco5k" / "annotations" / "instances_val2017.json"
    if not (val_dir.exists() and ann_file.exists()):
        return build_synthetic_qformer_dataset(
            cohort_size=num_samples, calibration_size=0, image_size=image_size, seed=seed
        ).eval_samples

    with open(ann_file, "r", encoding="utf-8") as fh:
        coco = json.load(fh)
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    ann_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for a in coco["annotations"]:
        ann_by_img.setdefault(int(a["image_id"]), []).append(a)

    samples: List[QFormerSceneSample] = []
    for info in coco["images"]:
        img_id = int(info["id"])
        anns = ann_by_img.get(img_id, [])
        if not anns:
            continue
        p = val_dir / info["file_name"]
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        w0, h0 = im.size
        im_r = im.resize((image_size, image_size))
        arr = np.asarray(im_r, dtype=np.float32) / 255.0
        ten = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        boxes = []
        objs = []
        for a in anns[:6]:
            x, y, bw, bh = a["bbox"]
            boxes.append([max(0.0, x / w0), max(0.0, y / h0), min(1.0, (x + bw) / w0), min(1.0, (y + bh) / h0)])
            cname = cat_map.get(int(a["category_id"]), "object")
            if cname not in objs:
                objs.append(cname)
        samples.append(
            QFormerSceneSample(
                image_id=img_id,
                file_name=info["file_name"],
                image_tensor=ten,
                gt_boxes_xyxy=np.asarray(boxes, dtype=np.float32),
                present_objects=objs or ["object"],
                absent_objects=["fire hydrant", "skateboard"],
                reference_caption=f"Is there a {objs[0] if objs else 'object'} in the image? Answer yes or no.",
            )
        )
        if len(samples) >= num_samples:
            break
    return samples


def run_paper9_pipeline(
    cfg: Paper9Config,
    offline_tiny: bool = True,
    device_str: str = "cpu",
    dataset_type: str = "synthetic",
    data_root: str | Path | None = None,
) -> Dict[str, Any]:
    """Run Paper 9 Pareto sweep, TTFT latency, SC-Retention defense, and adaptive attack."""
    import gc

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if device_str == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    pareto_rows: List[Dict[str, Any]] = []
    tost_results: Dict[str, Any] = {}
    skipped_models: List[Dict[str, str]] = []
    samples: List[QFormerSceneSample] = []

    for model_tag in cfg.models:
        if offline_tiny:
            adapter = build_tiny_offline_edge_mllm(
                model_id=f"tiny-offline-{model_tag}",
                model_tag=model_tag,
                device=device,
                image_size=cfg.image_size,
            )
        else:
            model_id = _REAL_MODEL_MAP.get(model_tag, model_tag)
            try:
                adapter = load_pretrained_edge_mllm(model_id=model_id, model_tag=model_tag, device=device)
            except Exception as exc:
                skipped_models.append({"model_tag": model_tag, "model_id": model_id, "reason": str(exc)})
                print(f"[Paper 9] Skip model '{model_id}' ({model_tag}): {exc}")
                continue

        if dataset_type == "coco" and data_root is not None:
            samples = _load_coco_samples_for_p9(Path(data_root), cfg.num_samples, adapter.image_size, cfg.seed)
        else:
            samples = build_synthetic_qformer_dataset(
                cohort_size=cfg.num_samples,
                calibration_size=0,
                image_size=adapter.image_size,
                seed=cfg.seed,
            ).eval_samples

        # Precompute standard & adaptive adversarial images per sample
        adv_std_list = []
        adv_adp_list = []
        for s in samples:
            img_b = s.image_tensor.unsqueeze(0)
            adv_std = adv_token_eviction(
                adapter, img_b, s.gt_boxes_xyxy, eps=cfg.eps, alpha=cfg.alpha, steps=cfg.steps
            )
            adv_adp = adaptive_grid_balanced_eviction(
                adapter,
                img_b,
                s.gt_boxes_xyxy,
                eps=cfg.eps,
                alpha=cfg.alpha,
                steps=cfg.steps,
                grid_rows=cfg.grid_rows,
                grid_cols=cfg.grid_cols,
                grid_weight=cfg.adaptive_grid_weight,
            )
            adv_std_list.append(adv_std)
            adv_adp_list.append(adv_adp)

        clean_latencies_full: List[float] = []
        clean_latencies_sc75: List[float] = []

        for ratio in cfg.compression_ratios:
            for method in cfg.methods:
                if ratio == 0.0 and method != "full_token":
                    continue
                if ratio > 0.0 and method == "full_token":
                    continue

                evict_clean_vals = []
                evict_std_vals = []
                evict_adp_vals = []
                ttft_ms_vals = []
                kept_counts = []

                for idx, s in enumerate(samples):
                    t0 = time.perf_counter()
                    tok_c, grid_hw = adapter.extract_visual_tokens(s.image_tensor.unsqueeze(0))
                    sal_c = compute_token_saliency_scores(tok_c)
                    pruned_c, kept_c = prune_with_method(
                        tok_c,
                        sal_c,
                        grid_hw=grid_hw,
                        method=method,
                        prune_ratio=ratio,
                        grid_rows=cfg.grid_rows,
                        grid_cols=cfg.grid_cols,
                        sc_alpha=cfg.sc_retention_alpha,
                        seed=cfg.seed + idx,
                    )
                    _ = adapter.forward_llm_with_pruned_tokens(pruned_c, s.reference_caption)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    ttft_ms_vals.append(dt_ms)
                    kept_counts.append(int(kept_c.shape[-1]))

                    kept_c_1d = kept_c[0] if kept_c.ndim == 2 else kept_c
                    evict_clean_vals.append(compute_gt_token_eviction_rate(kept_c_1d, grid_hw, s.gt_boxes_xyxy))

                    if method == "full_token" and ratio == 0.0:
                        clean_latencies_full.append(dt_ms)
                    if method == "sc_retention" and abs(ratio - 0.75) < 1e-6:
                        clean_latencies_sc75.append(dt_ms)

                    # Standard eviction attack
                    tok_s, _ = adapter.extract_visual_tokens(adv_std_list[idx])
                    sal_s = compute_token_saliency_scores(tok_s)
                    _, kept_s = prune_with_method(
                        tok_s,
                        sal_s,
                        grid_hw=grid_hw,
                        method=method,
                        prune_ratio=ratio,
                        grid_rows=cfg.grid_rows,
                        grid_cols=cfg.grid_cols,
                        sc_alpha=cfg.sc_retention_alpha,
                        seed=cfg.seed + idx,
                    )
                    kept_s_1d = kept_s[0] if kept_s.ndim == 2 else kept_s
                    evict_std_vals.append(compute_gt_token_eviction_rate(kept_s_1d, grid_hw, s.gt_boxes_xyxy))

                    # Adaptive grid-balanced eviction attack
                    tok_a, _ = adapter.extract_visual_tokens(adv_adp_list[idx])
                    sal_a = compute_token_saliency_scores(tok_a)
                    _, kept_a = prune_with_method(
                        tok_a,
                        sal_a,
                        grid_hw=grid_hw,
                        method=method,
                        prune_ratio=ratio,
                        grid_rows=cfg.grid_rows,
                        grid_cols=cfg.grid_cols,
                        sc_alpha=cfg.sc_retention_alpha,
                        seed=cfg.seed + idx,
                    )
                    kept_a_1d = kept_a[0] if kept_a.ndim == 2 else kept_a
                    evict_adp_vals.append(compute_gt_token_eviction_rate(kept_a_1d, grid_hw, s.gt_boxes_xyxy))

                pareto_rows.append(
                    {
                        "model": model_tag,
                        "method": method,
                        "compression_ratio": float(ratio),
                        "kept_tokens_mean": float(np.mean(kept_counts)),
                        "ttft_ms_mean": float(np.mean(ttft_ms_vals)),
                        "gt_eviction_clean": float(np.mean(evict_clean_vals)),
                        "gt_eviction_std_adv": float(np.mean(evict_std_vals)),
                        "gt_eviction_adaptive_adv": float(np.mean(evict_adp_vals)),
                    }
                )

        if clean_latencies_full and clean_latencies_sc75:
            tost_results[model_tag] = paired_tost(
                np.array(clean_latencies_sc75),
                np.array(clean_latencies_full),
                delta=cfg.tost_delta * max(1.0, float(np.mean(clean_latencies_full))),
                alpha=cfg.stat_alpha,
            )

        del adapter
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save CSV table
    csv_path = tables_dir / "pareto_tradeoff.csv"
    fieldnames = [
        "model",
        "method",
        "compression_ratio",
        "kept_tokens_mean",
        "ttft_ms_mean",
        "gt_eviction_clean",
        "gt_eviction_std_adv",
        "gt_eviction_adaptive_adv",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in pareto_rows:
            for k in fieldnames:
                _require_key(row, k)
            writer.writerow(row)

    summary = {
        "project": cfg.project_name,
        "models": cfg.models,
        "compression_ratios": cfg.compression_ratios,
        "num_samples": len(samples),
        "sample_hashes": [
            hashlib.sha256(s.image_tensor.detach().cpu().numpy().tobytes()).hexdigest()[:16]
            for s in samples[:3]
        ],
        "pareto_rows": pareto_rows,
        "tost_latency_equivalence": tost_results,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    write_provenance_manifest(
        out_dir=out_dir,
        config_dict={
            "models": cfg.models,
            "compression_ratios": cfg.compression_ratios,
            "methods": cfg.methods,
            "seed": cfg.seed,
        },
        artifact_paths=[csv_path, summary_path],
    )
    return summary
