# -*- coding: utf-8 -*-
"""
Module: paper_4_clip_siglip_paradox.core.adv_cache
Mục đích: Bộ nhớ đệm mẫu đối kháng Zero-Collision có kiểm toàn vẹn SHA-256.
Mỗi mục cache gắn khóa định danh đầy đủ (model_tag, attack_name, eps, steps, seed, k_concepts).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


class AdversarialCacheManager:
    """Quản lý lưu/nạp mẫu đối kháng float32 kèm chữ ký toàn vẹn SHA-256."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_cache_key(
        model_tag: str,
        attack_name: str,
        epsilon: float,
        pgd_steps: int,
        seed: int,
        k_concepts: int,
        extra_tag: str = "",
    ) -> str:
        """Tạo khóa cache không bao giờ va chạm giữa các cấu hình tấn công."""
        eps_255 = round(float(epsilon) * 255.0, 3)
        raw = f"{model_tag}__{attack_name}__eps{eps_255}__T{pgd_steps}__s{seed}__k{k_concepts}"
        if extra_tag:
            raw = f"{raw}__{extra_tag}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in raw)[:80]
        return f"{safe}_{digest}"

    def _paths(self, key: str) -> Tuple[Path, Path]:
        return self.cache_dir / f"{key}.npz", self.cache_dir / f"{key}.meta.json"

    def exists(self, key: str) -> bool:
        data_p, meta_p = self._paths(key)
        return data_p.exists() and meta_p.exists()

    def save(
        self,
        key: str,
        image_ids: List[int],
        adv_tensors: torch.Tensor,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Lưu tensor đối kháng [N, 3, H, W] dạng float32 kèm SHA-256 checksum."""
        data_p, meta_p = self._paths(key)
        arr = adv_tensors.detach().cpu().to(torch.float32).numpy()
        ids = np.asarray(image_ids, dtype=np.int64)
        np.savez_compressed(data_p, image_ids=ids, adv_images=arr)

        sha = hashlib.sha256(data_p.read_bytes()).hexdigest()
        meta = {
            "cache_key": key,
            "sha256": sha,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "num_images": int(ids.size),
            **metadata,
        }
        meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta

    def load(self, key: str, verify_sha256: bool = True) -> Tuple[List[int], torch.Tensor, Dict[str, Any]]:
        """Nạp lại tensor đối kháng và kiểm tra toàn vẹn SHA-256."""
        data_p, meta_p = self._paths(key)
        if not data_p.exists() or not meta_p.exists():
            raise FileNotFoundError(f"Không tìm thấy cache key '{key}' tại {self.cache_dir}")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if verify_sha256:
            actual = hashlib.sha256(data_p.read_bytes()).hexdigest()
            expected = str(meta.get("sha256", ""))
            if actual != expected:
                raise RuntimeError(
                    f"Lỗi toàn vẹn SHA-256 cho cache '{key}': expected={expected}, actual={actual}"
                )
        with np.load(data_p) as npz:
            ids = [int(x) for x in npz["image_ids"].tolist()]
            adv = torch.from_numpy(npz["adv_images"].astype(np.float32))
        return ids, adv, meta
