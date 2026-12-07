# -*- coding: utf-8 -*-
"""Bộ nhớ đệm mẫu đối kháng Zero-Collision có kiểm toàn vẹn SHA-256 độc lập cho Paper 5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


class AdversarialCacheManager:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_cache_key(
        model_tag: str,
        attack_name: str,
        regime: str,
        epsilon: float,
        pgd_steps: int,
        seed: int,
        extra_tag: str = "",
    ) -> str:
        eps_255 = round(float(epsilon) * 255.0, 3)
        raw = f"{model_tag}__{attack_name}__{regime}__eps{eps_255}__T{pgd_steps}__s{seed}"
        if extra_tag:
            raw = f"{raw}__{extra_tag}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in raw)[:80]
        return f"{safe}_{digest}"

    def _paths(self, key: str) -> Tuple[Path, Path]:
        return self.cache_dir / f"{key}.npz", self.cache_dir / f"{key}.meta.json"

    def exists(self, key: str) -> bool:
        dp, mp = self._paths(key)
        return dp.exists() and mp.exists()

    def save(self, key: str, image_ids: List[int], adv_tensors: torch.Tensor, metadata: Dict[str, Any]) -> Dict[str, Any]:
        dp, mp = self._paths(key)
        arr = adv_tensors.detach().cpu().to(torch.float32).numpy()
        ids = np.asarray(image_ids, dtype=np.int64)
        np.savez_compressed(dp, image_ids=ids, adv_images=arr)
        sha = hashlib.sha256(dp.read_bytes()).hexdigest()
        meta = {"cache_key": key, "sha256": sha, "shape": list(arr.shape), "num_images": int(ids.size), **metadata}
        mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta

    def load(self, key: str, verify_sha256: bool = True) -> Tuple[List[int], torch.Tensor, Dict[str, Any]]:
        dp, mp = self._paths(key)
        if not dp.exists() or not mp.exists():
            raise FileNotFoundError(f"Không tìm thấy cache key '{key}' tại {self.cache_dir}")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if verify_sha256:
            actual = hashlib.sha256(dp.read_bytes()).hexdigest()
            if actual != str(meta.get("sha256", "")):
                raise RuntimeError(f"Lỗi toàn vẹn SHA-256 cho cache '{key}'.")
        with np.load(dp) as npz:
            ids = [int(x) for x in npz["image_ids"].tolist()]
            adv = torch.from_numpy(npz["adv_images"].astype(np.float32))
        return ids, adv, meta
