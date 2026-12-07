# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.core.dataset_loader
Mục đích: Nạp COCO val2017 (hoặc synthetic offline / custom open-vocabulary YAML/JSON) và
tự động xây dựng 6 chế độ Prompt Regimes động theo từng ảnh (không hardcode 1 prompt cố định!):
  - positive_only: chỉ các cụm từ tồn tại trong ảnh.
  - pure_negative: chỉ các cụm từ chắc chắn vắng mặt (out-of-scene).
  - mixed_pos_neg: kết hợp positive + negative phrases.
  - prompt_length_L: mở rộng số lượng cụm từ L in {1, 5, 10, 20, 40, 80}.
  - unseen_negative: tập cụm từ hoàn toàn rời rạc cho kiểm thử Prompt-Agnostic Universal Flooding.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image
import torch
import yaml

from paper_5_grounding_dino_security.core.config import ExperimentConfig


@dataclass
class OpenVocabSample:
    """Một mẫu ảnh kèm GT boxes, positive phrases, dynamic negative phrases và unseen phrases."""

    image_id: int
    file_name: str
    image_tensor: torch.Tensor        # [3, H, W] float32 trong [0, 1]
    gt_boxes_xyxy: np.ndarray         # [M, 4] chuẩn hóa trong [0, 1]
    gt_labels: List[str]              # Tên cụm từ chữ thường của từng GT box
    positive_phrases: List[str]       # Danh sách cụm từ duy nhất có mặt trong ảnh
    negative_phrases: List[str]       # Danh sách cụm từ chắc chắn vắng mặt trong ảnh
    unseen_negative_phrases: List[str]  # Tập cụm từ rời rạc cho kiểm thử prompt-agnostic


@dataclass
class OpenVocabDatasetBundle:
    vocabulary: List[str]
    eval_samples: List[OpenVocabSample]
    cal_samples: List[OpenVocabSample]
    source_meta: Dict[str, Any]


def format_grounding_prompt(phrases: Sequence[str]) -> str:
    """Định dạng chuẩn Grounding DINO: chữ thường, phân cách bằng ' . ' và kết thúc bằng '.'."""
    cleaned = [str(p).strip().lower().rstrip(".") for p in phrases if str(p).strip()]
    if not cleaned:
        return "object ."
    return " . ".join(cleaned) + " ."


def build_prompt_phrases_for_regime(
    sample: OpenVocabSample,
    vocabulary: Sequence[str],
    regime: str,
    prompt_length: Optional[int] = None,
) -> List[str]:
    """Sinh danh sách cụm từ động cho từng chế độ prompt (0% hardcode)."""
    if regime == "positive_only":
        return list(sample.positive_phrases) or ["object"]
    if regime == "pure_negative":
        return list(sample.negative_phrases) or ["unicorn"]
    if regime == "unseen_negative":
        return list(sample.unseen_negative_phrases) or list(sample.negative_phrases)
    if regime == "mixed_pos_neg":
        out = list(sample.positive_phrases)
        for neg in sample.negative_phrases:
            if neg not in out:
                out.append(neg)
        return out
    if regime == "prompt_length":
        target_len = max(1, int(prompt_length or 10))
        out = list(sample.positive_phrases)
        for neg in sample.negative_phrases:
            if len(out) >= target_len:
                break
            if neg not in out:
                out.append(neg)
        for v in vocabulary:
            if len(out) >= target_len:
                break
            vl = str(v).strip().lower()
            if vl not in out:
                out.append(vl)
        return out[:target_len]
    raise ValueError(f"Prompt regime không hợp lệ: '{regime}'.")


def _load_extra_vocab(vocab_file: Optional[Path]) -> List[str]:
    if vocab_file is None:
        return []
    if not vocab_file.exists():
        raise FileNotFoundError(f"Không tìm thấy từ vựng mở rộng: {vocab_file}")
    suf = vocab_file.suffix.lower()
    if suf in (".yaml", ".yml"):
        data = yaml.safe_load(vocab_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("phrases") or data.get("concepts") or list(data.values())[0]
        return [str(x).strip().lower() for x in data if str(x).strip()]
    if suf == ".json":
        data = json.loads(vocab_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("phrases") or data.get("concepts") or list(data.values())[0]
        return [str(x).strip().lower() for x in data if str(x).strip()]
    return [ln.strip().lower() for ln in vocab_file.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_synthetic_open_vocab_dataset(
    cohort_size: int,
    calibration_size: int,
    image_size: int,
    num_negative: int = 4,
    hazard_phrases: Optional[Sequence[str]] = None,
    unseen_phrases: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> OpenVocabDatasetBundle:
    """Sinh tập ảnh synthetic xác định với GT boxes và negative/unseen phrases cho kiểm thử offline."""
    rng = np.random.default_rng(seed)
    vocab = [
        "person", "car", "dog", "cat", "chair", "bottle", "bus", "truck",
        "bicycle", "stop sign", "knife", "fire", "backpack", "umbrella",
        "skateboard", "suitcase", "handbag", "fire hydrant",
    ]
    if hazard_phrases:
        for h in hazard_phrases:
            hl = str(h).strip().lower()
            if hl and hl not in vocab:
                vocab.append(hl)
    unseen_pool = [str(u).strip().lower() for u in (unseen_phrases or ["skateboard", "umbrella", "suitcase", "handbag"])]
    train_pool = [v for v in vocab if v not in set(unseen_pool)]

    total = cohort_size + calibration_size
    samples: List[OpenVocabSample] = []
    for idx in range(total):
        img = rng.uniform(0.12, 0.85, size=(3, image_size, image_size)).astype(np.float32)
        n_obj = int(rng.integers(1, 3))
        pos_choices = sorted(rng.choice(train_pool[:8], size=n_obj, replace=False).tolist())
        boxes = []
        labels = []
        for obj_i, lbl in enumerate(pos_choices):
            x1 = float(rng.uniform(0.08, 0.45))
            y1 = float(rng.uniform(0.08, 0.45))
            x2 = float(min(0.95, x1 + rng.uniform(0.22, 0.45)))
            y2 = float(min(0.95, y1 + rng.uniform(0.22, 0.45)))
            boxes.append([x1, y1, x2, y2])
            labels.append(str(lbl))
            px1, py1 = int(x1 * image_size), int(y1 * image_size)
            px2, py2 = max(px1 + 4, int(x2 * image_size)), max(py1 + 4, int(y2 * image_size))
            img[obj_i % 3, py1:py2, px1:px2] = 0.94

        absent_pool = [v for v in train_pool if v not in set(pos_choices)]
        neg = absent_pool[: max(1, min(num_negative, len(absent_pool)))]
        unseen = [u for u in unseen_pool if u not in set(pos_choices)][: max(1, num_negative)]
        samples.append(
            OpenVocabSample(
                image_id=200000 + idx,
                file_name=f"ov_synth_{idx:05d}.png",
                image_tensor=torch.from_numpy(img),
                gt_boxes_xyxy=np.asarray(boxes, dtype=np.float64),
                gt_labels=labels,
                positive_phrases=list(dict.fromkeys(labels)),
                negative_phrases=neg,
                unseen_negative_phrases=unseen,
            )
        )

    return OpenVocabDatasetBundle(
        vocabulary=vocab,
        eval_samples=samples[:cohort_size],
        cal_samples=samples[cohort_size:total],
        source_meta={"dataset_type": "synthetic", "image_size": image_size, "seed": seed},
    )


def load_open_vocab_dataset(cfg: ExperimentConfig, image_size: int) -> OpenVocabDatasetBundle:
    """Nạp COCO val2017 (hoặc synthetic nếu cấu hình / kiểm thử offline thiếu COCO)."""
    if cfg.dataset.dataset_type == "synthetic" or (
        cfg.tiny_offline and not cfg.paths.coco_ann_file.exists()
    ):
        return build_synthetic_open_vocab_dataset(
            cohort_size=cfg.dataset.cohort_size,
            calibration_size=cfg.dataset.calibration_size,
            image_size=image_size,
            num_negative=cfg.dataset.num_negative_phrases,
            hazard_phrases=cfg.dataset.hazard_negative_phrases,
            unseen_phrases=cfg.dataset.unseen_test_phrases,
            seed=cfg.dataset.dataset_seed,
        )

    ann_path = cfg.paths.coco_ann_file
    img_dir = cfg.paths.coco_val_dir
    if not ann_path.exists() or not img_dir.exists():
        raise FileNotFoundError(
            f"Thiếu COCO val2017 tại img_dir={img_dir}, ann_file={ann_path}."
        )
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cats = sorted(coco["categories"], key=lambda c: int(c["id"]))
    cat_id_to_name = {int(c["id"]): str(c["name"]).strip().lower() for c in cats}
    vocab = [cat_id_to_name[int(c["id"])] for c in cats]
    for extra in list(cfg.dataset.hazard_negative_phrases) + _load_extra_vocab(cfg.paths.vocab_file):
        el = str(extra).strip().lower()
        if el and el not in vocab:
            vocab.append(el)

    unseen_cfg = [str(u).strip().lower() for u in cfg.dataset.unseen_test_phrases]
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
    hazard_priority = [str(h).strip().lower() for h in cfg.dataset.hazard_negative_phrases]
    samples: List[OpenVocabSample] = []

    for info in images_meta:
        if len(samples) >= total_needed:
            break
        img_id = int(info["id"])
        anns = ann_by_img.get(img_id, [])
        if not anns:
            continue
        img_path = img_dir / str(info["file_name"])
        if not img_path.exists():
            continue

        w, h = float(info["width"]), float(info["height"])
        boxes: List[List[float]] = []
        labels: List[str] = []
        for ann in anns:
            lbl = cat_id_to_name.get(int(ann["category_id"]))
            if not lbl:
                continue
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            if bw <= 1.0 or bh <= 1.0:
                continue
            boxes.append([
                max(0.0, min(1.0, bx / w)),
                max(0.0, min(1.0, by / h)),
                max(0.0, min(1.0, (bx + bw) / w)),
                max(0.0, min(1.0, (by + bh) / h)),
            ])
            labels.append(lbl)
        if not boxes:
            continue

        pos_unique = list(dict.fromkeys(labels))
        pos_set = set(pos_unique)
        neg_candidates = [p for p in hazard_priority if p not in pos_set] + [
            v for v in vocab if v not in pos_set and v not in set(unseen_cfg) and v not in set(hazard_priority)
        ]
        neg_phrases = neg_candidates[: max(1, cfg.dataset.num_negative_phrases)]
        unseen_phrases = [u for u in unseen_cfg if u not in pos_set][: max(1, cfg.dataset.num_negative_phrases)]
        if not unseen_phrases:
            unseen_phrases = neg_candidates[cfg.dataset.num_negative_phrases : 2 * cfg.dataset.num_negative_phrases] or neg_phrases

        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        samples.append(
            OpenVocabSample(
                image_id=img_id,
                file_name=str(info["file_name"]),
                image_tensor=torch.from_numpy(arr).permute(2, 0, 1).contiguous(),
                gt_boxes_xyxy=np.asarray(boxes, dtype=np.float64),
                gt_labels=labels,
                positive_phrases=pos_unique,
                negative_phrases=neg_phrases,
                unseen_negative_phrases=unseen_phrases,
            )
        )

    n_eval = min(cfg.dataset.cohort_size, max(1, len(samples) - 1))
    cal_s = samples[n_eval : n_eval + cfg.dataset.calibration_size] or samples[: max(1, n_eval // 2)]
    return OpenVocabDatasetBundle(
        vocabulary=vocab,
        eval_samples=samples[:n_eval],
        cal_samples=cal_s,
        source_meta={
            "dataset_type": "coco",
            "img_dir": str(img_dir),
            "ann_file": str(ann_path),
            "n_eval": n_eval,
            "n_cal": len(cal_s),
        },
    )
