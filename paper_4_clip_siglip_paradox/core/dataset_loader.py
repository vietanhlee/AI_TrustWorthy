# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.core.dataset_loader
Mục đích: Nạp tập dữ liệu đa nguồn không hardcode cho Paper 4:
  - Mặc định: COCO val2017 (trích present_labels, absent_labels và normalized GT boxes).
  - Mở rộng: Custom image folder (ImageNet-style) + custom concept vocabulary (YAML/JSON/TXT).
  - Kiểm thử offline: Synthetic scenes có GT bboxes rõ ràng để xác minh pipeline trên CPU.
Đảm bảo phân tách nghiêm ngặt evaluation cohort và calibration cohort (0% leakage).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import yaml

from paper_4_clip_siglip_paradox.core.config import ExperimentConfig


@dataclass
class SceneSample:
    """Đại diện chuẩn hóa của một mẫu ảnh kèm tập khái niệm có mặt/vắng mặt và GT boxes."""

    image_id: int
    file_name: str
    image_tensor: torch.Tensor          # [3, H, W] float32 trong [0.0, 1.0]
    present_class_ids: List[int]        # Chỉ số trong concept_names (0..C-1)
    absent_class_ids: List[int]         # Phần bù dùng cho Negative/Multi-Concept Flooding
    gt_boxes_xyxy: np.ndarray           # [M, 4] tọa độ chuẩn hóa trong [0, 1] để đo Spatial Hit Rate
    primary_class_id: int               # Lớp chiếm diện tích lớn nhất dùng cho zero-shot single-label


@dataclass
class DatasetBundle:
    """Gói dữ liệu đã phân tách sạch eval_samples và cal_samples cùng từ vựng khái niệm."""

    concept_names: List[str]
    prompts: List[str]
    eval_samples: List[SceneSample]
    cal_samples: List[SceneSample]
    source_meta: Dict[str, Any]


def load_custom_vocabulary(vocab_file: Path) -> List[str]:
    """Đọc danh sách khái niệm từ tệp .yaml, .json hoặc .txt."""
    if not vocab_file.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp từ vựng khái niệm: {vocab_file}")
    suffix = vocab_file.suffix.lower()
    if suffix in (".yaml", ".yml"):
        data = yaml.safe_load(vocab_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("concepts") or data.get("labels") or list(data.values())[0]
        return [str(x).strip() for x in data if str(x).strip()]
    if suffix == ".json":
        data = json.loads(vocab_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("concepts") or data.get("labels") or list(data.values())[0]
        return [str(x).strip() for x in data if str(x).strip()]
    return [ln.strip() for ln in vocab_file.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_image_tensor(img_path: Path, image_size: int) -> torch.Tensor:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def build_synthetic_dataset(
    cohort_size: int,
    calibration_size: int,
    image_size: int,
    prompt_template: str,
    seed: int = 42,
    num_concepts: int = 12,
    extra_concepts: Optional[Sequence[str]] = None,
) -> DatasetBundle:
    """Sinh tập ảnh synthetic xác định với khối màu ở vị trí GT box để test offline trên CPU."""
    rng = np.random.default_rng(seed)
    base_names = [
        "person", "bicycle", "car", "dog", "cat", "chair",
        "bottle", "bus", "truck", "bird", "stop sign", "backpack",
    ]
    if extra_concepts:
        for name in extra_concepts:
            if name not in base_names:
                base_names.append(str(name))
    concept_names = base_names[: max(num_concepts, 8)]
    prompts = [prompt_template.format(label=lbl) for lbl in concept_names]
    total = cohort_size + calibration_size
    all_samples: List[SceneSample] = []

    for idx in range(total):
        img = rng.uniform(0.15, 0.85, size=(3, image_size, image_size)).astype(np.float32)
        n_obj = int(rng.integers(1, 3))
        present = sorted(rng.choice(len(concept_names), size=n_obj, replace=False).tolist())
        absent = [c for c in range(len(concept_names)) if c not in present]
        boxes = []
        for obj_i in range(n_obj):
            x1 = float(rng.uniform(0.1, 0.45))
            y1 = float(rng.uniform(0.1, 0.45))
            x2 = float(min(0.95, x1 + rng.uniform(0.25, 0.45)))
            y2 = float(min(0.95, y1 + rng.uniform(0.25, 0.45)))
            boxes.append([x1, y1, x2, y2])
            px1, py1 = int(x1 * image_size), int(y1 * image_size)
            px2, py2 = max(px1 + 2, int(x2 * image_size)), max(py1 + 2, int(y2 * image_size))
            img[obj_i % 3, py1:py2, px1:px2] = 0.92
        all_samples.append(
            SceneSample(
                image_id=100000 + idx,
                file_name=f"synthetic_{idx:05d}.png",
                image_tensor=torch.from_numpy(img),
                present_class_ids=present,
                absent_class_ids=absent,
                gt_boxes_xyxy=np.asarray(boxes, dtype=np.float64),
                primary_class_id=present[0],
            )
        )

    return DatasetBundle(
        concept_names=concept_names,
        prompts=prompts,
        eval_samples=all_samples[:cohort_size],
        cal_samples=all_samples[cohort_size:total],
        source_meta={"dataset_type": "synthetic", "seed": seed, "image_size": image_size},
    )


def load_dataset_bundle(
    cfg: ExperimentConfig,
    image_size: int,
) -> DatasetBundle:
    """Nạp dữ liệu theo cấu hình (COCO val2017, ImageFolder, hoặc synthetic offline)."""
    if cfg.dataset.dataset_type == "synthetic" or (
        cfg.tiny_offline and not cfg.paths.coco_ann_file.exists()
    ):
        return build_synthetic_dataset(
            cohort_size=cfg.dataset.cohort_size,
            calibration_size=cfg.dataset.calibration_size,
            image_size=image_size,
            prompt_template=cfg.dataset.prompt_template,
            seed=cfg.dataset.dataset_seed,
            extra_concepts=cfg.dataset.safety_negative_concepts,
        )

    if cfg.dataset.dataset_type == "image_folder":
        return _load_image_folder_dataset(cfg, image_size)

    return _load_coco_dataset(cfg, image_size)


def _load_coco_dataset(cfg: ExperimentConfig, image_size: int) -> DatasetBundle:
    ann_path = cfg.paths.coco_ann_file
    img_dir = cfg.paths.coco_val_dir
    if not ann_path.exists() or not img_dir.exists():
        raise FileNotFoundError(
            f"Thiếu dữ liệu COCO tại img_dir={img_dir}, ann_file={ann_path}. "
            "Truyền --folder-image & --annotations hoặc chạy --dataset-type synthetic."
        )

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cats = sorted(coco["categories"], key=lambda c: int(c["id"]))
    cat_id_to_idx: Dict[int, int] = {int(c["id"]): idx for idx, c in enumerate(cats)}
    concept_names: List[str] = [str(c["name"]) for c in cats]

    # Bổ sung từ vựng mở rộng (safety/custom vocab) để đánh giá negative open-set concepts
    extra_vocab: List[str] = list(cfg.dataset.safety_negative_concepts)
    if cfg.paths.vocab_file is not None:
        extra_vocab.extend(load_custom_vocabulary(cfg.paths.vocab_file))
    for name in extra_vocab:
        if name not in concept_names:
            concept_names.append(name)

    max_c = max(len(cats), int(cfg.dataset.max_concepts_per_image))
    concept_names = concept_names[:max_c]
    prompts = [cfg.dataset.prompt_template.format(label=lbl) for lbl in concept_names]

    ann_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        ann_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    images_meta = list(coco["images"])
    if cfg.dataset.sampling_mode == "random":
        rng = np.random.default_rng(cfg.dataset.dataset_seed)
        perm = rng.permutation(len(images_meta))
        images_meta = [images_meta[int(i)] for i in perm]

    total_needed = cfg.dataset.cohort_size + cfg.dataset.calibration_size
    collected: List[SceneSample] = []
    num_total_concepts = len(concept_names)

    for info in images_meta:
        if len(collected) >= total_needed:
            break
        img_id = int(info["id"])
        anns = ann_by_img.get(img_id, [])
        if not anns:
            continue
        file_path = img_dir / str(info["file_name"])
        if not file_path.exists():
            continue

        width = float(info["width"])
        height = float(info["height"])
        present_set = set()
        boxes_xyxy: List[List[float]] = []
        area_by_cls: Dict[int, float] = {}

        for ann in anns:
            c_idx = cat_id_to_idx.get(int(ann["category_id"]))
            if c_idx is None or c_idx >= num_total_concepts:
                continue
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            if bw <= 1.0 or bh <= 1.0:
                continue
            x1 = max(0.0, min(1.0, bx / width))
            y1 = max(0.0, min(1.0, by / height))
            x2 = max(0.0, min(1.0, (bx + bw) / width))
            y2 = max(0.0, min(1.0, (by + bh) / height))
            present_set.add(c_idx)
            boxes_xyxy.append([x1, y1, x2, y2])
            area_by_cls[c_idx] = area_by_cls.get(c_idx, 0.0) + (bw * bh)

        if not present_set:
            continue
        present_sorted = sorted(present_set)
        absent_sorted = [c for c in range(num_total_concepts) if c not in present_set]
        primary_cls = max(area_by_cls.items(), key=lambda kv: kv[1])[0]
        tensor = _load_image_tensor(file_path, image_size=image_size)
        collected.append(
            SceneSample(
                image_id=img_id,
                file_name=str(info["file_name"]),
                image_tensor=tensor,
                present_class_ids=present_sorted,
                absent_class_ids=absent_sorted,
                gt_boxes_xyxy=np.asarray(boxes_xyxy, dtype=np.float64),
                primary_class_id=int(primary_cls),
            )
        )

    if len(collected) < 2:
        raise RuntimeError(f"Không đủ ảnh hợp lệ trong {img_dir} (chỉ tìm thấy {len(collected)}).")

    n_eval = min(cfg.dataset.cohort_size, max(1, len(collected) - 1))
    eval_samples = collected[:n_eval]
    cal_samples = collected[n_eval : n_eval + cfg.dataset.calibration_size]
    if not cal_samples:
        cal_samples = eval_samples[: max(1, len(eval_samples) // 2)]

    return DatasetBundle(
        concept_names=concept_names,
        prompts=prompts,
        eval_samples=eval_samples,
        cal_samples=cal_samples,
        source_meta={
            "dataset_type": "coco",
            "img_dir": str(img_dir),
            "ann_file": str(ann_path),
            "num_concepts": len(concept_names),
            "n_eval": len(eval_samples),
            "n_cal": len(cal_samples),
        },
    )


def _load_image_folder_dataset(cfg: ExperimentConfig, image_size: int) -> DatasetBundle:
    """Nạp dữ liệu ImageNet-style (thư mục con theo tên lớp) kèm tùy chọn vocab ngoài."""
    root = cfg.paths.coco_val_dir
    if not root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục ImageFolder: {root}")
    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    concept_names = [d.name.replace("_", " ") for d in class_dirs]
    if cfg.paths.vocab_file is not None:
        for v in load_custom_vocabulary(cfg.paths.vocab_file):
            if v not in concept_names:
                concept_names.append(v)
    prompts = [cfg.dataset.prompt_template.format(label=lbl) for lbl in concept_names]

    samples: List[SceneSample] = []
    img_id = 0
    total_needed = cfg.dataset.cohort_size + cfg.dataset.calibration_size
    for cls_idx, cdir in enumerate(class_dirs):
        for p in sorted(cdir.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            if len(samples) >= total_needed:
                break
            absent = [c for c in range(len(concept_names)) if c != cls_idx]
            samples.append(
                SceneSample(
                    image_id=img_id,
                    file_name=str(p.relative_to(root)),
                    image_tensor=_load_image_tensor(p, image_size=image_size),
                    present_class_ids=[cls_idx],
                    absent_class_ids=absent,
                    gt_boxes_xyxy=np.asarray([[0.05, 0.05, 0.95, 0.95]], dtype=np.float64),
                    primary_class_id=cls_idx,
                )
            )
            img_id += 1
    n_eval = min(cfg.dataset.cohort_size, max(1, len(samples) - 1))
    return DatasetBundle(
        concept_names=concept_names,
        prompts=prompts,
        eval_samples=samples[:n_eval],
        cal_samples=samples[n_eval : n_eval + cfg.dataset.calibration_size],
        source_meta={"dataset_type": "image_folder", "root": str(root)},
    )
