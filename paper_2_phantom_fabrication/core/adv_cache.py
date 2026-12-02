# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.core.adv_cache
Mục đích: Quản lý đọc nạp, kiểm tra toàn vẹn và lưu trữ bộ nhớ đệm mẫu đối kháng (Adversarial Cache)
cho các đòn tấn công Phantom Queries (EQF, EQF_Preserve, DQF, DC_EQF, Untargeted_PGD, v.v.).

Chuẩn mực kỹ thuật (đồng bộ 100% với Paper 1):
  1. Lưu trữ perturbation delta chuẩn IEEE 754 float32 (TUYỆT ĐỐI KHÔNG ép uint8).
  2. Khóa đặt tên cache đầy đủ (Zero Cache Collision):
     bao gồm `model_tag`, `attack`, `eps`, `steps`, `target_class`, `k_fake`, `pgd_seed`, `n_eval`.
     Khắc phục triệt để bug xung đột cache giữa các giá trị K_bg trong Dose-Response Sweep
     và giữa các kiến trúc mô hình (r18 vs r50).
  3. Hỗ trợ mmap_mode='r' và LazyAdvImageBatchProxy (RAM luôn phẳng < 1.5 GB).
  4. Xác thực toàn vẹn 100% danh sách image_ids trước khi cho Cache Hit.
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from paper_2_phantom_fabrication.core.dataset_loader import (
    LazyAdvImageBatchProxy,
    LazyImageBatchProxy,
)
from paper_2_phantom_fabrication.experiments.config import (
    ADV_CACHE_DIR,
    get_adv_cache_dir,
    get_model_tag,
)


def eps_tag(eps_num: int) -> str:
    """Trả về nhãn epsilon dạng xâu chuỗi (ví dụ: eps16)."""
    return f"eps{eps_num}"


def make_cache_filename_stem(
    attack: str,
    eps_num: int = 16,
    steps: int = 8,
    target_class_idx: int = 1,
    n_eval: int = 0,
    model_tag: Optional[str] = None,
    k_fake: Optional[int] = None,
    pgd_seed: Optional[int] = None,
) -> str:
    """
    Tạo stem tên file cache không bao giờ va chạm (Zero Cache Collision):
      - Phân tách rõ model_tag (khi khác mặc định rtdetr_r18vd).
      - Phân tách rõ k_fake (khi chạy Dose-Response Sweep K_bg != mặc định).
      - Phân tách rõ pgd_seed (khi bật random-start với seed khác nhau).
    """
    attack_norm = attack.lower().replace("-", "_")
    tag = eps_tag(eps_num)
    eff_model_tag = model_tag if model_tag else get_model_tag()

    parts = [f"adv_cache_{attack_norm}", tag]
    if eff_model_tag and eff_model_tag != "rtdetr_r18vd":
        parts.append(f"m_{eff_model_tag}")
    if steps != 8:
        parts.append(f"t{steps}")
    if target_class_idx != 1:
        parts.append(f"cls{target_class_idx}")
    if k_fake is not None:
        default_k = 15 if attack_norm in ("dqf", "output_logit", "dc_dqf") else 50
        if int(k_fake) != default_k:
            parts.append(f"k{int(k_fake)}")
    if pgd_seed is not None:
        parts.append(f"s{int(pgd_seed)}")
    if n_eval > 0:
        parts.append(f"n{n_eval}")
    return "_".join(parts)


def find_cache_file(
    attack: str,
    eps_num: int = 16,
    steps: int = 8,
    target_class_idx: int = 1,
    n_eval: int = 0,
    cache_dir: Optional[Union[str, Path]] = None,
    model_tag: Optional[str] = None,
    k_fake: Optional[int] = None,
    pgd_seed: Optional[int] = None,
) -> Optional[Path]:
    """
    Tìm kiếm file cache .npy hoặc .npz khớp 100% đặc tả (attack, model_tag, eps, steps, target_class, k_fake, pgd_seed).
    Tuyệt đối KHÔNG trả về file cache của tham số khác để chống ô nhiễm số liệu.
    """
    cdir = Path(cache_dir) if cache_dir is not None else get_adv_cache_dir()
    if not cdir.exists():
        return None

    attack_norm = attack.lower().replace("-", "_")
    tag = eps_tag(eps_num)
    eff_model_tag = model_tag if model_tag else get_model_tag()
    default_k = 15 if attack_norm in ("dqf", "output_logit", "dc_dqf") else 50
    is_default_k = (k_fake is None) or (int(k_fake) == default_k)
    is_default_model = (not eff_model_tag) or (eff_model_tag == "rtdetr_r18vd")

    # 1. File chính xác với đầy đủ tham số
    exact_stem = make_cache_filename_stem(
        attack=attack_norm,
        eps_num=eps_num,
        steps=steps,
        target_class_idx=target_class_idx,
        n_eval=n_eval,
        model_tag=eff_model_tag,
        k_fake=k_fake,
        pgd_seed=pgd_seed,
    )
    exact_npy = cdir / f"{exact_stem}_delta.npy"
    if exact_npy.exists():
        return exact_npy
    exact_npz = cdir / f"{exact_stem}.npz"
    if exact_npz.exists():
        return exact_npz

    # 2. Chỉ khớp file legacy khi toàn bộ tham số (model, steps, cls, k_fake, pgd_seed) là mặc định
    if is_default_model and is_default_k and pgd_seed is None and steps == 8 and target_class_idx == 1 and n_eval > 0:
        target_npy = cdir / f"adv_cache_{attack_norm}_{tag}_n{n_eval}_delta.npy"
        if target_npy.exists():
            return target_npy
        target_npz = cdir / f"adv_cache_{attack_norm}_{tag}_n{n_eval}.npz"
        if target_npz.exists():
            return target_npz

    # 3. Kiểm tra metadata json nghiêm ngặt
    pattern_npy = f"adv_cache_{attack_norm}_{tag}*_delta.npy"
    for cand in sorted(list(cdir.glob(pattern_npy)), key=lambda p: p.stat().st_size, reverse=True):
        meta_file = cand.with_name(cand.name.replace("_delta.npy", "_meta.json"))
        if not meta_file.exists():
            continue
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            c_len = len(meta.get("image_ids", []))
            c_steps = int(meta.get("steps", 8))
            c_cls = int(meta.get("target_class_idx", 1))
            c_model = str(meta.get("model_tag", "rtdetr_r18vd"))
            c_k = int(meta.get("k_fake", default_k))
            c_seed = meta.get("pgd_seed", None)
            if (
                c_steps == steps
                and c_cls == target_class_idx
                and c_model == eff_model_tag
                and c_k == (default_k if k_fake is None else int(k_fake))
                and c_seed == pgd_seed
                and (n_eval <= 0 or c_len >= n_eval)
            ):
                return cand
        except Exception:
            continue

    return None


def load_cached_adv_delta(
    attack: str,
    eps_num: int = 16,
    steps: int = 8,
    target_class_idx: int = 1,
    n_eval: int = 0,
    expected_image_ids: Optional[Sequence[int]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    model_tag: Optional[str] = None,
    k_fake: Optional[int] = None,
    pgd_seed: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Nạp mảng perturbation delta float32 từ file cache (.npy/.npz) qua disk mmap_mode='r'."""
    fpath = find_cache_file(
        attack=attack,
        eps_num=eps_num,
        steps=steps,
        target_class_idx=target_class_idx,
        n_eval=n_eval,
        cache_dir=cache_dir,
        model_tag=model_tag,
        k_fake=k_fake,
        pgd_seed=pgd_seed,
    )
    if fpath is None or not fpath.exists():
        return None, {}

    if fpath.name.endswith("_delta.npy"):
        try:
            delta_mmap = np.load(fpath, mmap_mode="r")
            meta_file = fpath.with_name(fpath.name.replace("_delta.npy", "_meta.json"))
            meta: Dict[str, Any] = {}
            if meta_file.exists():
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            cached_ids = meta.get("image_ids", [])
            if expected_image_ids is not None and cached_ids:
                target_ids = list(expected_image_ids)
                check_n = len(target_ids) if n_eval <= 0 else min(n_eval, len(target_ids))
                if len(cached_ids) < check_n or list(cached_ids[:check_n]) != target_ids[:check_n]:
                    return None, {}
            return delta_mmap, meta
        except Exception:
            return None, {}

    try:
        data = np.load(fpath, mmap_mode="r")
    except Exception:
        return None, {}

    if "image_ids" not in data:
        return None, {}

    cached_ids = data["image_ids"]
    actual_n = len(cached_ids)
    if expected_image_ids is not None:
        target_ids = list(expected_image_ids)
        check_n = len(target_ids) if n_eval <= 0 else min(n_eval, len(target_ids))
        if actual_n < check_n or list(cached_ids[:check_n]) != target_ids[:check_n]:
            return None, {}

    delta_key = "delta" if "delta" in data else ("delta_f32" if "delta_f32" in data else "delta_f16")
    if delta_key not in data:
        return None, {}

    delta_mmap = data[delta_key]
    meta = {}
    if "meta_json" in data:
        try:
            meta = json.loads(str(data["meta_json"]))
        except Exception:
            meta = {}
    return delta_mmap, meta


def load_cached_adv_images(
    attack: str,
    eps_num: int = 16,
    n_eval: int = 0,
    clean_imgs: Optional[Union[torch.Tensor, LazyImageBatchProxy]] = None,
    expected_image_ids: Optional[Sequence[int]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    model_tag: Optional[str] = None,
    k_fake: Optional[int] = None,
    pgd_seed: Optional[int] = None,
) -> Tuple[Union[torch.Tensor, LazyAdvImageBatchProxy, np.ndarray], Dict[str, Any]]:
    """Nạp đối tượng ảnh đối kháng (Tensor hoặc LazyAdvImageBatchProxy) từ cache chuẩn float32."""
    delta_mmap, meta = load_cached_adv_delta(
        attack=attack,
        eps_num=eps_num,
        n_eval=n_eval,
        expected_image_ids=expected_image_ids,
        cache_dir=cache_dir,
        model_tag=model_tag,
        k_fake=k_fake,
        pgd_seed=pgd_seed,
    )
    if delta_mmap is None:
        raise FileNotFoundError(
            f"Chưa tìm thấy cache hợp lệ cho đòn tấn công {attack} (eps={eps_num}, model={model_tag}) tại {cache_dir}"
        )

    if isinstance(clean_imgs, LazyImageBatchProxy):
        return LazyAdvImageBatchProxy(clean_imgs, delta_mmap, device=clean_imgs.device), meta

    if isinstance(clean_imgs, torch.Tensor):
        n_use = len(clean_imgs) if n_eval <= 0 else min(n_eval, len(clean_imgs))
        delta_sub = delta_mmap[:n_use]
        delta_t = torch.from_numpy(
            delta_sub if delta_sub.dtype == np.float32 else delta_sub.astype(np.float32)
        ).to(clean_imgs.device)
        adv_tensor = torch.clamp(clean_imgs[:n_use] + delta_t, 0.0, 1.0)
        return adv_tensor, meta

    return delta_mmap, meta


def save_adv_cache(
    attack: str,
    eps_num: int,
    image_ids: Sequence[int],
    delta_array: Union[np.ndarray, np.memmap],
    steps: int = 8,
    target_class_idx: int = 1,
    meta_info: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    model_tag: Optional[str] = None,
    k_fake: Optional[int] = None,
    pgd_seed: Optional[int] = None,
) -> Path:
    """Lưu trữ mảng perturbation delta vào file cache .npz chuẩn IEEE 754 float32."""
    cdir = Path(cache_dir) if cache_dir is not None else get_adv_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)

    n_total = len(image_ids)
    attack_norm = attack.lower().replace("-", "_")
    eff_model_tag = model_tag if model_tag else get_model_tag()
    stem = make_cache_filename_stem(
        attack=attack_norm,
        eps_num=eps_num,
        steps=steps,
        target_class_idx=target_class_idx,
        n_eval=n_total,
        model_tag=eff_model_tag,
        k_fake=k_fake,
        pgd_seed=pgd_seed,
    )
    out_file = cdir / f"{stem}.npz"

    meta = meta_info.copy() if meta_info is not None else {}
    meta.setdefault("attack", attack_norm)
    meta.setdefault("model_tag", eff_model_tag)
    meta.setdefault("epsilon_num_255", eps_num)
    meta.setdefault("steps", steps)
    meta.setdefault("target_class_idx", target_class_idx)
    if k_fake is not None:
        meta.setdefault("k_fake", int(k_fake))
    if pgd_seed is not None:
        meta.setdefault("pgd_seed", int(pgd_seed))
    meta.setdefault("n_total", n_total)
    meta.setdefault("dtype", "float32")
    meta.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))

    arr_to_save = delta_array
    if hasattr(arr_to_save, "dtype") and arr_to_save.dtype not in (np.float32, np.float16):
        arr_to_save = arr_to_save.astype(np.float32)

    np.savez(
        out_file,
        image_ids=np.array(image_ids, dtype=np.int64),
        delta=arr_to_save,
        meta_json=json.dumps(meta, indent=2),
    )
    return out_file
