# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.tasks.task0_generate_adv_cache
Mục đích: CLI Task 0 - Tiền sinh toàn bộ bộ nhớ đệm đối kháng (Adversarial Cache Pre-generation)
chuẩn IEEE 754 float32 nguyên bản (Zero Cache Collision: có model_tag, k_fake, pgd_seed).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.core.model_loader import load_detr_family_model
from paper_2_phantom_fabrication.core.coco_gt import (
    discover_coco_annotations,
    load_flexible_coco_cohort,
)
from paper_2_phantom_fabrication.experiments.config import (
    BUDGET_SWEEP_EPSILONS,
    COHORT_SIZE,
    get_img_size,
    get_model_tag,
    resolve_model_name,
    update_experiment_paths,
)
from paper_2_phantom_fabrication.experiments.engines.cache_engine import generate_single_attack_cache
from paper_2_phantom_fabrication.experiments.streaming_evaluator import get_cohort_dataloader
from paper_2_phantom_fabrication.utils.cli import create_base_parser, resolve_effective_num_images
from paper_2_phantom_fabrication.utils.device import (
    clear_gpu_memory,
    detect_hardware,
    setup_cpu_threads,
)


def main() -> None:
    parser = create_base_parser("Pre-generate Adversarial Cache (float32, Zero-Collision)", task_name="Task 0")
    parser.add_argument("--steps", type=int, default=0, help="Alias cho --pgd_steps (nếu > 0 sẽ ghi đè)")
    parser.add_argument("--attacks", type=str, default="Untargeted_PGD,EQF,DQF", help="Danh sách attacks (phân tách dấu phẩy)")
    parser.add_argument("--include_sweep", action="store_true", default=False, help="Sinh thêm cache cho các mức eps trong budget sweep")
    args = parser.parse_args()

    import torch
    from transformers import RTDetrForObjectDetection

    eff_steps = int(args.steps) if int(args.steps) > 0 else int(args.pgd_steps)
    eff_num_images = resolve_effective_num_images(args, fallback=COHORT_SIZE)
    resolved_model = resolve_model_name(args.model)
    m_tag = get_model_tag(resolved_model)

    update_experiment_paths(
        folder_image=args.folder_image,
        annotations=args.annotations,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        model=resolved_model,
        pgd_steps=eff_steps,
        sampling_mode=args.sampling_mode,
        dataset_seed=args.dataset_seed,
        pgd_restarts=args.pgd_restarts,
        pgd_random_start=args.random_start,
    )
    setup_cpu_threads(args.threads)
    hw_info = detect_hardware(args.device)
    device = torch.device(hw_info["primary_device"])
    batch_size = args.batch_size if args.batch_size is not None and args.batch_size > 0 else hw_info["recommended_batch_size"]

    print("=" * 80)
    print(" [TASK 0] KHỞI TẠO TIẾN TRÌNH SINH ADVERSARIAL CACHE (ZERO-OOM & ZERO-COLLISION)")
    print(f" Kiến trúc   : {resolved_model} (tag={m_tag})")
    print(f" Thư mục ảnh : {args.folder_image} | N={eff_num_images} | Seed={args.dataset_seed}")
    print(f" Thiết bị    : {device} ({hw_info.get('num_gpus', 0)} GPUs) | Batch={batch_size}")
    print(f" Giao thức   : steps={eff_steps}, k_eqf={args.k_fake_eqf}, k_dqf={args.k_fake_dqf}, random_start={args.random_start}")
    print("=" * 80)

    img_folder = Path(args.folder_image).resolve()
    ann_file = discover_coco_annotations(img_folder, args.annotations)

    cohort = load_flexible_coco_cohort(
        img_folder,
        ann_file,
        n_samples=eff_num_images,
        seed=args.dataset_seed,
        img_size=get_img_size(),
        preload_images=False,
    )
    dataloader = get_cohort_dataloader(cohort, batch_size=batch_size, device=device)
    print(f" Đã sẵn sàng nạp: {len(cohort['dataset'])} ảnh COCO")

    raw_model = load_detr_family_model(resolved_model, device=device)
    model = torch.nn.DataParallel(raw_model) if (hw_info.get("num_gpus", 0) > 1 and device.type == "cuda") else raw_model

    attacks_to_gen = [a.strip() for a in args.attacks.split(",") if a.strip()]
    for atk in attacks_to_gen:
        generate_single_attack_cache(
            model=model,
            dataloader=dataloader,
            cohort=cohort,
            attack_name=atk,
            eps_int=16,
            steps=eff_steps,
            target_class_idx=args.target_class,
            cache_dir=args.cache_dir,
            device=device,
            force_recompute=args.force_recompute,
            model_tag=m_tag,
            k_fake_eqf=args.k_fake_eqf,
            k_fake_dqf=args.k_fake_dqf,
            random_start=args.random_start,
            pgd_seed=args.dataset_seed if args.random_start else None,
            pgd_restarts=args.pgd_restarts,
        )

    if args.include_sweep:
        for eps_val in [e for e in BUDGET_SWEEP_EPSILONS if e != 16]:
            for atk in ("EQF", "DQF"):
                generate_single_attack_cache(
                    model=model,
                    dataloader=dataloader,
                    cohort=cohort,
                    attack_name=atk,
                    eps_int=eps_val,
                    steps=eff_steps,
                    target_class_idx=args.target_class,
                    cache_dir=args.cache_dir,
                    device=device,
                    force_recompute=args.force_recompute,
                    model_tag=m_tag,
                    k_fake_eqf=args.k_fake_eqf,
                    k_fake_dqf=args.k_fake_dqf,
                    random_start=args.random_start,
                    pgd_seed=args.dataset_seed if args.random_start else None,
                    pgd_restarts=args.pgd_restarts,
                )

    del raw_model, model, dataloader, cohort
    clear_gpu_memory()
    print("\n[HOÀN THÀNH TOÀN BỘ] Task 0: Pre-generate Adversarial Cache thành công!")


if __name__ == "__main__":
    main()
