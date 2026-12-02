# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.tasks.task3_downstream_impact
Mục đích: CLI Task 3 - Cross-Class Generalization (5 lớp), Concentric Geometry Telemetry
(Figure 2) & Analytical Cyber-Physical Downstream Proxies (ByteTrack + AEB Phantom-Only).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from pathlib import Path

import torch

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import (
    COHORT_SIZE,
    resolve_model_name,
    update_experiment_paths,
)
from paper_2_phantom_fabrication.utils.cli import create_base_parser, resolve_effective_num_images
from paper_2_phantom_fabrication.utils.device import (
    clear_gpu_memory,
    detect_hardware,
    setup_cpu_threads,
)
from paper_2_phantom_fabrication.utils.io_helpers import save_json


def main() -> None:
    parser = create_base_parser("Downstream, Geometry & Cross-Class Impact (Table 3)", task_name="Task 3")
    args = parser.parse_args()

    from paper_2_phantom_fabrication.experiments.engines.downstream_engine import run_stage_2_downstream_eval

    eff_num_images = resolve_effective_num_images(args, fallback=COHORT_SIZE)
    resolved_model = resolve_model_name(args.model)

    update_experiment_paths(
        folder_image=args.folder_image,
        annotations=args.annotations,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        model=resolved_model,
        pgd_steps=args.pgd_steps,
        sampling_mode=args.sampling_mode,
        dataset_seed=args.dataset_seed,
        pgd_random_start=args.random_start,
    )
    setup_cpu_threads(args.threads)
    hw_info = detect_hardware(args.device)
    device = torch.device(hw_info["primary_device"])
    batch_size = args.batch_size if args.batch_size is not None and args.batch_size > 0 else hw_info["recommended_batch_size"]

    print("=" * 80)
    print(" [TASK 3] CROSS-CLASS GENERALIZATION, GEOMETRY TELEMETRY & DOWNSTREAM PROXIES")
    print(f" Mô hình     : {resolved_model}")
    print(f" Thư mục ảnh : {args.folder_image} | N={eff_num_images} | Seed={args.dataset_seed}")
    print(f" Thiết bị    : {device} | Batch Size={batch_size}")
    print("=" * 80)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = run_stage_2_downstream_eval(
        image_folder=args.folder_image,
        annotations_path=args.annotations,
        n_samples=eff_num_images,
        device=device,
        hw_info=hw_info,
        batch_size=batch_size,
        cache_dir=args.cache_dir,
        skip_cache_gen=args.skip_cache_gen,
        force_recompute=args.force_recompute,
        model_name=resolved_model,
        seed=args.dataset_seed,
        random_start=args.random_start,
        output_dir=out_dir,
    )

    out_json = out_dir / "stage2_downstream_telemetry.json"
    save_json(results, out_json)
    print(f"\n[HOÀN TẤT TASK 3] Đã lưu kết quả đo đạc tại: {out_json}")
    clear_gpu_memory()


if __name__ == "__main__":
    main()
