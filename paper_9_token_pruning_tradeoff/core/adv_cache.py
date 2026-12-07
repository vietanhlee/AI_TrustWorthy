# -*- coding: utf-8 -*-
"""Bộ nhớ đệm đối kháng SHA-256 Zero-Collision độc lập cho Paper 8."""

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
    def build_cache_key(model_tag: str, attack_name: str, epsilon: float, steps: int, seed: int, extra_tag: str = "") -> str:
        raw = f"{model_tag}__{attack_name}__eps{round(epsilon*255.0, 3)}__T{steps}__s{seed}__{extra_tag}"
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
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if verify_sha256 and hashlib.sha256(dp.read_bytes()).hexdigest() != str(meta.get("sha256", "")):
            raise RuntimeError(f"Lỗi toàn vẹn SHA-256 cho cache '{key}'.")
        with np.load(dp) as npz:
            return [int(x) for x in npz["image_ids"].tolist()], torch.from_numpy(npz["adv_images"].astype(np.float32)), meta

