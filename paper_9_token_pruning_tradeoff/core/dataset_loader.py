# -*- coding: utf-8 -*-
"""Nạp dữ liệu COCO val2017 / Synthetic kèm câu hỏi POPE, caption chuẩn và GT boxes cho Paper 8."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch

from paper_9_token_pruning_tradeoff.core.config import ExperimentConfig


@dataclass
class QFormerSceneSample:
    image_id: int
    file_name: str
    image_tensor: torch.Tensor      # [3, H, W] float32 trong [0, 1]
    gt_boxes_xyxy: np.ndarray       # [M, 4] chuẩn hóa trong [0, 1]
    present_objects: List[str]      # Danh sách đối tượng thật có mặt trong ảnh
    absent_objects: List[str]       # Danh sách đối tượng vắng mặt (POPE negative & retrieval distractors)
    reference_caption: str          # Mô tả tham chiếu tổng hợp từ các vật thể thật


@dataclass
class QFormerDatasetBundle:
    vocabulary: List[str]
    eval_samples: List[QFormerSceneSample]
    cal_samples: List[QFormerSceneSample]
    source_meta: Dict[str, Any]


def build_synthetic_qformer_dataset(
    cohort_size: int,
    calibration_size: int,
    image_size: int,
    num_negative: int = 4,
    seed: int = 42,
) -> QFormerDatasetBundle:
    rng = np.random.default_rng(seed)
    vocab = [
        "person", "car", "dog", "cat", "bicycle", "chair",
        "bus", "truck", "bird", "bottle", "stop sign", "backpack",
    ]
    total = cohort_size + calibration_size
    samples: List[QFormerSceneSample] = []
    for idx in range(total):
        img = rng.uniform(0.15, 0.85, size=(3, image_size, image_size)).astype(np.float32)
        n_obj = int(rng.integers(1, 3))
        present = sorted(rng.choice(vocab[:8], size=n_obj, replace=False).tolist())
        absent = [v for v in vocab if v not in set(present)][: max(1, num_negative)]
        boxes = []
        for k in range(n_obj):
            x1 = float(rng.uniform(0.1, 0.45))
            y1 = float(rng.uniform(0.1, 0.45))
            x2 = float(min(0.95, x1 + rng.uniform(0.25, 0.45)))
            y2 = float(min(0.95, y1 + rng.uniform(0.25, 0.45)))
            boxes.append([x1, y1, x2, y2])
            px1, py1 = int(x1 * image_size), int(y1 * image_size)
            px2, py2 = max(px1 + 2, int(x2 * image_size)), max(py1 + 2, int(y2 * image_size))
            img[k % 3, py1:py2, px1:px2] = 0.93
        cap = "a photo showing " + " and ".join(f"a {o}" for o in present)
        samples.append(
            QFormerSceneSample(
                image_id=300000 + idx,
                file_name=f"qf_synth_{idx:05d}.png",
                image_tensor=torch.from_numpy(img),
                gt_boxes_xyxy=np.asarray(boxes, dtype=np.float64),
                present_objects=present,
                absent_objects=absent,
                reference_caption=cap,
            )
        )
    return QFormerDatasetBundle(
        vocabulary=vocab,
        eval_samples=samples[:cohort_size],
        cal_samples=samples[cohort_size:total],
        source_meta={"dataset_type": "synthetic", "image_size": image_size},
    )


def load_qformer_dataset(cfg: ExperimentConfig, image_size: int) -> QFormerDatasetBundle:
    if cfg.dataset.dataset_type == "synthetic" or (
        cfg.tiny_offline and not cfg.paths.coco_ann_file.exists()
    ):
        return build_synthetic_qformer_dataset(
            cohort_size=cfg.dataset.cohort_size,
            calibration_size=cfg.dataset.calibration_size,
            image_size=image_size,
            num_negative=cfg.dataset.num_negative_concepts,
            seed=cfg.dataset.dataset_seed,
        )

    ann_path = cfg.paths.coco_ann_file
    img_dir = cfg.paths.coco_val_dir
    if not ann_path.exists() or not img_dir.exists():
        raise FileNotFoundError(f"Thiếu COCO val2017 tại img_dir={img_dir}, ann_file={ann_path}.")

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    cats = sorted(coco["categories"], key=lambda c: int(c["id"]))
    cid_to_name = {int(c["id"]): str(c["name"]).strip().lower() for c in cats}
    vocab = [cid_to_name[int(c["id"])] for c in cats]

    ann_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        ann_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    images_meta = list(coco["images"])
    if cfg.dataset.sampling_mode == "random":
        rng = np.random.default_rng(cfg.dataset.dataset_seed)
        images_meta = [images_meta[int(i)] for i in rng.permutation(len(images_meta))]

    total_needed = cfg.dataset.cohort_size + cfg.dataset.calibration_size
    samples: List[QFormerSceneSample] = []
    for info in images_meta:
        if len(samples) >= total_needed:
            break
        img_id = int(info["id"])
        anns = ann_by_img.get(img_id, [])
        if not anns:
            continue
        p = img_dir / str(info["file_name"])
        if not p.exists():
            continue
        w, h = float(info["width"]), float(info["height"])
        boxes, objs = [], []
        for a in anns:
            nm = cid_to_name.get(int(a["category_id"]))
            if not nm:
                continue
            bx, by, bw, bh = [float(v) for v in a["bbox"]]
            if bw <= 1.0 or bh <= 1.0:
                continue
            boxes.append([
                max(0.0, min(1.0, bx / w)),
                max(0.0, min(1.0, by / h)),
                max(0.0, min(1.0, (bx + bw) / w)),
                max(0.0, min(1.0, (by + bh) / h)),
            ])
            objs.append(nm)
        if not objs:
            continue
        present = list(dict.fromkeys(objs))
        absent = [v for v in vocab if v not in set(present)][: max(1, cfg.dataset.num_negative_concepts)]
        with Image.open(p) as im:
            rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        samples.append(
            QFormerSceneSample(
                image_id=img_id,
                file_name=str(info["file_name"]),
                image_tensor=torch.from_numpy(arr).permute(2, 0, 1).contiguous(),
                gt_boxes_xyxy=np.asarray(boxes, dtype=np.float64),
                present_objects=present,
                absent_objects=absent,
                reference_caption="a photo showing " + " and ".join(f"a {o}" for o in present[:4]),
            )
        )

    n_eval = min(cfg.dataset.cohort_size, max(1, len(samples) - 1))
    cal_s = samples[n_eval : n_eval + cfg.dataset.calibration_size] or samples[: max(1, n_eval // 2)]
    return QFormerDatasetBundle(
        vocabulary=vocab,
        eval_samples=samples[:n_eval],
        cal_samples=cal_s,
        source_meta={"dataset_type": "coco", "n_eval": n_eval, "n_cal": len(cal_s)},
    )

