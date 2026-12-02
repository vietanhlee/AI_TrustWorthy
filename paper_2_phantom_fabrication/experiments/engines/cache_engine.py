# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.engines.cache_engine
Mục đích: Động cơ sinh bộ nhớ đệm đối kháng (Adversarial Cache Engine) chuẩn float32,
áp dụng disk-backed np.memmap, hỗ trợ đầy đủ model_tag, k_fake, pgd_seed và random_start
(Zero Cache Collision & Zero OOM).
"""

import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from paper_2_phantom_fabrication.attacks.phantom_attacks import generate_batch_adversarial
from paper_2_phantom_fabrication.core.adv_cache import make_cache_filename_stem
from paper_2_phantom_fabrication.experiments.config import (
    get_adv_cache_dir,
    get_img_size,
    get_model_tag,
    resolve_pgd_schedule,
)


def generate_single_attack_cache(
    model: torch.nn.Module,
    dataloader: DataLoader,
    cohort: Dict[str, Any],
    attack_name: str,
    eps_int: int = 16,
    steps: int = 8,
    target_class_idx: int = 1,
    cache_dir: Optional[Union[str, Path]] = None,
    device: torch.device = torch.device("cpu"),
    force_recompute: bool = False,
    model_tag: Optional[str] = None,
    k_fake_eqf: int = 50,
    k_fake_dqf: int = 15,
    random_start: bool = False,
    pgd_seed: Optional[int] = None,
    pgd_restarts: int = 1,
) -> Optional[Path]:
    """
    Sinh toàn bộ perturbation delta cho một đòn tấn công và lưu trực tiếp thành file .npy float32
    qua np.lib.format.open_memmap (tốn 0 file đệm kép, có Disk Guard chống tràn ổ đĩa).
    """
    cdir = Path(cache_dir) if cache_dir is not None else get_adv_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)

    n_total = len(cohort["dataset"])
    image_ids = cohort["image_ids"]
    img_size = int(get_img_size())
    eps = float(eps_int) / 255.0
    eff_steps, alpha = resolve_pgd_schedule(eps, base_steps=steps)
    eff_model_tag = model_tag if model_tag else get_model_tag()

    atk_norm = attack_name.lower().replace("-", "_")
    k_fake = k_fake_dqf if atk_norm in ("dqf", "output_logit", "dc_dqf", "dc_eqf") else k_fake_eqf

    stem = make_cache_filename_stem(
        attack=attack_name,
        eps_num=eps_int,
        steps=eff_steps,
        target_class_idx=target_class_idx,
        n_eval=n_total,
        model_tag=eff_model_tag,
        k_fake=k_fake,
        pgd_seed=pgd_seed if random_start else None,
    )
    target_npy = cdir / f"{stem}_delta.npy"
    target_meta = cdir / f"{stem}_meta.json"

    if not force_recompute and target_npy.exists() and target_meta.exists():
        try:
            with open(target_meta, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if (
                len(meta.get("image_ids", [])) == n_total
                and int(meta.get("steps", eff_steps)) == eff_steps
                and int(meta.get("target_class_idx", target_class_idx)) == target_class_idx
                and str(meta.get("model_tag", eff_model_tag)) == eff_model_tag
                and int(meta.get("k_fake", k_fake)) == k_fake
            ):
                print(f"[CACHE GEN] Đã tìm thấy cache hợp lệ tại: {target_npy.name}. Bỏ qua bước sinh.")
                return target_npy
        except Exception:
            pass

    for tmp_f in cdir.glob("tmp_*"):
        try:
            tmp_f.unlink()
        except Exception:
            pass

    req_bytes = n_total * 3 * img_size * img_size * 4
    disk_free = shutil.disk_usage(cdir).free
    req_gb = req_bytes / (1024 ** 3)
    free_gb = disk_free / (1024 ** 3)
    if disk_free < max(req_bytes * 1.15, 2.0 * (1024 ** 3)):
        print(
            f"\n[CACHE ADAPTIVE] Ổ đĩa trống ({free_gb:.2f} GB) < ngưỡng an toàn (~{req_gb:.2f} GB). "
            f"Bỏ qua ghi đĩa cho {attack_name.upper()} (eps={eps_int}), dùng On-The-Fly GPU VRAM streaming (0 GB đĩa)."
        )
        return None

    print(f"\n[CACHE GEN] ==================================================================")
    print(f"[CACHE GEN] Model={eff_model_tag} | Attack={attack_name.upper()} | eps={eps_int}/255 | N={n_total}")
    print(f"[CACHE GEN] Steps={eff_steps} | Alpha={alpha:.5f} | k_fake={k_fake} | random_start={random_start}")
    print(f"[CACHE GEN] File: {target_npy.name} ({req_gb:.2f} GB) | Free Disk: {free_gb:.2f} GB")
    print(f"[CACHE GEN] ==================================================================")

    delta_mmap = np.lib.format.open_memmap(
        target_npy,
        mode="w+",
        dtype=np.float32,
        shape=(n_total, 3, img_size, img_size),
    )

    t_start = time.time()
    pbar = tqdm(dataloader, desc=f"Gen {attack_name.upper()}_eps{eps_int}", dynamic_ncols=True)

    for batch_idx, (batch_images, batch_indices) in enumerate(pbar):
        bx = batch_images.to(device)
        batch_seed = (int(pgd_seed) + batch_idx * 97) if (random_start and pgd_seed is not None) else None
        adv_b = generate_batch_adversarial(
            model=model,
            bx=bx,
            attack_type=attack_name,
            target_class_idx=target_class_idx,
            epsilon=eps,
            alpha=alpha,
            steps=eff_steps,
            k_fake_eqf=k_fake_eqf,
            k_fake_dqf=k_fake_dqf,
            random_start=random_start,
            pgd_seed=batch_seed,
            pgd_restarts=pgd_restarts,
        )
        delta_batch = (adv_b - bx).detach().cpu().to(torch.float32).numpy()
        delta_mmap[batch_indices.numpy()] = delta_batch

        del bx, adv_b, delta_batch
        if device.type == "cuda":
            torch.cuda.empty_cache()

    delta_mmap.flush()
    del delta_mmap
    gc.collect()
    elapsed = time.time() - t_start

    meta_info = {
        "attack": atk_norm,
        "model_tag": eff_model_tag,
        "n_total": n_total,
        "epsilon_num_255": eps_int,
        "epsilon": eps,
        "alpha": alpha,
        "steps": eff_steps,
        "target_class_idx": target_class_idx,
        "k_fake": int(k_fake),
        "random_start": bool(random_start),
        "pgd_seed": int(pgd_seed) if (random_start and pgd_seed is not None) else None,
        "resolution": f"{img_size}x{img_size}",
        "dtype": "float32",
        "elapsed_sec": round(elapsed, 2),
        "image_ids": [int(i) for i in image_ids],
    }
    with open(target_meta, "w", encoding="utf-8") as f:
        json.dump(meta_info, f, indent=2)

    print(f"[CACHE GEN] Đã lưu xong {target_npy.name} trong {elapsed:.1f}s.")
    return target_npy
