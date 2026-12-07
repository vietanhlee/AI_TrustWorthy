# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.tools.run_vast4090_q1_suite
Mục đích: Bộ điều phối thực nghiệm Q1 toàn diện cho Paper 2 trên Vast.ai RTX 4090 (24 GB VRAM),
học hỏi chuẩn mực thực nghiệm của Paper 1 (disjoint calibration/evaluation splits, 7 kiến trúc
gồm D-FINE-S ngoài họ RT-DETR, 5 seeds df=4, bootstrap 95% CI, standard + operational COCO mAP).

Cô lập hoàn toàn trong thư mục làm việc `--work_root` (mặc định `/root/paper2`), không chạm vào
bất kỳ dữ liệu hay tiến trình nào của Paper 1.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def _run_cmd(cmd: str, label: str, env: dict) -> None:
    t0 = time.time()
    print(f"\n{'=' * 80}\n[START] {label}\n[CMD]   {cmd}\n{'=' * 80}", flush=True)
    proc = subprocess.run(cmd, shell=True, env=env)
    dt = (time.time() - t0) / 60.0
    if proc.returncode != 0:
        raise RuntimeError(f"[FAILED] {label} exited with code {proc.returncode} after {dt:.1f} min")
    print(f"[OK] {label} completed in {dt:.1f} min.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 2 Full Q1 Suite on Vast.ai RTX 4090")
    parser.add_argument("--work_root", type=str, default="/root/paper2")
    parser.add_argument("--python_bin", type=str, default="/root/venv/bin/python")
    parser.add_argument("--main_n", type=int, default=2000)
    parser.add_argument("--abl_n", type=int, default=1000)
    parser.add_argument("--cross_n", type=int, default=500)
    parser.add_argument("--cal_n", type=int, default=500)
    parser.add_argument("--lat_n", type=int, default=300)
    parser.add_argument("--pgd_steps", type=int, default=10)
    parser.add_argument("--seeds", type=str, default="42,100,2024,777,9999")
    parser.add_argument("--bs_r18", type=int, default=28)
    parser.add_argument("--bs_r50", type=int, default=16)
    parser.add_argument("--bs_cross", type=int, default=16)
    parser.add_argument("--bs_causal", type=int, default=12)
    args = parser.parse_args()

    work_root = Path(args.work_root)
    repo_dir = work_root / "AI_TrustWorthy"
    pkg_dir = repo_dir / "paper_2_phantom_fabrication"
    coco_img = work_root / "coco5k" / "val2017"
    coco_ann = work_root / "coco5k" / "annotations" / "instances_val2017.json"
    out_root = work_root / "results_q1_vast4090"
    out_root.mkdir(parents=True, exist_ok=True)
    py = args.python_bin

    env = os.environ.copy()
    extra_pkgs = work_root / "extra_pkgs"
    env["PYTHONPATH"] = f"{repo_dir}:{extra_pkgs}" if extra_pkgs.exists() else str(repo_dir)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["NUMEXPR_NUM_THREADS"] = "8"

    t_all = time.time()
    print("=== PAPER 2 Q1 FULL SUITE (VAST.AI RTX 4090) START ===", flush=True)
    print(
        f"MAIN_N={args.main_n} x 5 seeds | ABL_N={args.abl_n} | CROSS_N={args.cross_n} | "
        f"CAL_N={args.cal_n} | LAT_N={args.lat_n} | STEPS={args.pgd_steps}",
        flush=True,
    )
    print(
        f"Batch Sizes (OOM-Safe): BS_R18={args.bs_r18}, BS_R50={args.bs_r50}, "
        f"BS_CROSS={args.bs_cross}, BS_CAUSAL={args.bs_causal}",
        flush=True,
    )

    orch = str(pkg_dir / "run_all_experiments.py")

    def run_model_suite(alias: str, bs: int, run_sweeps: bool, run_downstream: bool) -> None:
        m_out = out_root / f"outputs_{alias}"
        m_fig = out_root / f"fig_{alias}"
        m_out.mkdir(parents=True, exist_ok=True)
        m_fig.mkdir(parents=True, exist_ok=True)

        if not (m_out / "data_provenance_manifest.json").exists():
            _run_cmd(
                f'{py} {orch} --model {alias} --folder_image "{coco_img}" --annotations "{coco_ann}" '
                f'--output_dir "{m_out}" --fig_dir "{m_fig}" --tasks 0 --max_samples {args.main_n} '
                f'--dataset_seed 42 --pgd_steps {args.pgd_steps} --random_start --batch_size {bs} '
                f'--device cuda --skip_cache_gen --skip_paper_compile',
                f"{alias} Task 0 (Provenance, N={args.main_n})",
                env,
            )

        if not (m_out / "summary_json" / "table1_multiseed_benchmark.json").exists():
            _run_cmd(
                f'{py} {orch} --model {alias} --folder_image "{coco_img}" --annotations "{coco_ann}" '
                f'--output_dir "{m_out}" --fig_dir "{m_fig}" --tasks 1 --max_samples {args.main_n} '
                f'--seeds {args.seeds} --sampling_mode sequential --dataset_seed 42 --pgd_steps {args.pgd_steps} '
                f'--random_start --batch_size {bs} --device cuda --skip_cache_gen --skip_paper_compile',
                f"{alias} Task 1 (Main Multi-Seed Benchmark, N={args.main_n} x 5 seeds)",
                env,
            )

        if run_sweeps and not (m_out / "summary_json" / "table2_sensitivity_sweeps.json").exists():
            _run_cmd(
                f'{py} {orch} --model {alias} --folder_image "{coco_img}" --annotations "{coco_ann}" '
                f'--output_dir "{m_out}" --fig_dir "{m_fig}" --tasks 2 --max_samples {args.abl_n} '
                f'--dataset_seed 42 --pgd_steps {args.pgd_steps} --random_start --batch_size {bs} '
                f'--device cuda --skip_cache_gen --skip_paper_compile',
                f"{alias} Task 2 (Sensitivity Sweeps, N={args.abl_n})",
                env,
            )

        if run_downstream and not (m_out / "summary_json" / "table3_downstream_impact.json").exists():
            _run_cmd(
                f'{py} {orch} --model {alias} --folder_image "{coco_img}" --annotations "{coco_ann}" '
                f'--output_dir "{m_out}" --fig_dir "{m_fig}" --tasks 3 --max_samples {args.abl_n} '
                f'--dataset_seed 42 --pgd_steps {args.pgd_steps} --random_start --batch_size {bs} '
                f'--device cuda --skip_cache_gen --skip_paper_compile',
                f"{alias} Task 3 (Cross-Class, Geometry Stratification & Downstream, N={args.abl_n})",
                env,
            )

        if not (m_out / "summary_json" / "table4_defense_evaluation.json").exists():
            _run_cmd(
                f'{py} {orch} --model {alias} --folder_image "{coco_img}" --annotations "{coco_ann}" '
                f'--output_dir "{m_out}" --fig_dir "{m_fig}" --tasks 4 --max_samples {args.cal_n} '
                f'--dataset_seed 2024 --pgd_steps {args.pgd_steps} --random_start --batch_size {bs} '
                f'--device cuda --skip_cache_gen --skip_paper_compile',
                f"{alias} Task 4 (9 Defenses, Pareto, Input & Adaptive, N={args.cal_n}, Seed 2024)",
                env,
            )

        if not (m_out / "summary_json" / "table5_causal_surgery.json").exists():
            _run_cmd(
                f'{py} {orch} --model {alias} --folder_image "{coco_img}" --annotations "{coco_ann}" '
                f'--output_dir "{m_out}" --fig_dir "{m_fig}" --tasks 5 --max_samples {args.abl_n} '
                f'--dataset_seed 42 --pgd_steps {args.pgd_steps} --random_start --batch_size {min(bs, args.bs_causal)} '
                f'--device cuda --skip_cache_gen --skip_paper_compile',
                f"{alias} Task 5 (2x2 Causal Surgery, N={args.abl_n})",
                env,
            )

        if not (m_out / "summary_json" / "table6_latency_profile.json").exists():
            _run_cmd(
                f'{py} {orch} --model {alias} --folder_image "{coco_img}" --annotations "{coco_ann}" '
                f'--output_dir "{m_out}" --fig_dir "{m_fig}" --tasks 6 --max_samples {args.lat_n} '
                f'--dataset_seed 42 --pgd_steps {args.pgd_steps} --random_start --batch_size 1 '
                f'--device cuda --skip_cache_gen --skip_paper_compile',
                f"{alias} Task 6 (Paired TOST Batch-1 Latency on RTX 4090, N={args.lat_n})",
                env,
            )

        _run_cmd(
            f'{py} {orch} --model {alias} --folder_image "{coco_img}" --annotations "{coco_ann}" '
            f'--output_dir "{m_out}" --fig_dir "{m_fig}" --tasks 7,8 --skip_cache_gen --skip_paper_compile',
            f"{alias} Tasks 7,8 (Figures & Tables)",
            env,
        )

    # PHASE 1: RT-DETR-R18VD Full Suite
    run_model_suite("r18", args.bs_r18, run_sweeps=True, run_downstream=True)

    # PHASE 2: RT-DETR-R50VD Full Replication
    run_model_suite("r50", args.bs_r50, run_sweeps=False, run_downstream=True)

    # PHASE 3: 5-Transformer Cross-Architecture Generalization (RT-DETRv2-R18, RT-DETRv2-R50, D-FINE-S)
    cross_out = out_root / "outputs_cross"
    cross_out.mkdir(parents=True, exist_ok=True)
    if not (cross_out / "multimodel_comparison_summary.json").exists():
        _run_cmd(
            f'{py} {pkg_dir / "tools" / "run_multimodel_benchmark.py"} '
            f'--models rtdetrv2_r18,rtdetrv2_r50,dfine_s --folder_image "{coco_img}" --annotations "{coco_ann}" '
            f'--output_dir "{cross_out}" --max_samples {args.cross_n} --seeds {args.seeds} '
            f'--tasks 1,4,6,8 --batch_size {args.bs_cross} --device cuda --random_start',
            f"Phase 3 Cross-Architecture (RT-DETRv2-R18/R50 + D-FINE-S, N={args.cross_n} x 5 seeds)",
            env,
        )

    # PHASE 4: Full Bidirectional Transferability Matrix (5 Transformer Sources -> 7 Targets)
    trans_out = out_root / "outputs_transfer"
    trans_out.mkdir(parents=True, exist_ok=True)
    if not (trans_out / "summary_json" / "table7_transferability_matrix.json").exists():
        _run_cmd(
            f'{py} {pkg_dir / "tools" / "run_transferability_matrix.py"} '
            f'--folder_image "{coco_img}" --annotations "{coco_ann}" --output_dir "{trans_out}" '
            f'--sources r18,r50,rtdetrv2_r18,rtdetrv2_r50,dfine_s '
            f'--targets r18,r50,rtdetrv2_r18,rtdetrv2_r50,dfine_s,yolov8s.pt,yolov10s.pt '
            f'--max_samples {args.cross_n} --batch_size {args.bs_cross} --pgd_steps {args.pgd_steps} --device cuda',
            f"Phase 4 Full Bidirectional Transfer Matrix (5->7, N={args.cross_n})",
            env,
        )

    # PHASE 5: Reviewer-Proof Audit Suite
    audit_script = pkg_dir / "tools" / "run_reviewer_audit_suite.py"
    _run_cmd(
        f'{py} {audit_script} --work_root "{work_root}" --n_eval {args.abl_n} '
        f'--n_cal {args.cal_n} --n_traffic 1500 --batch_size {args.bs_r18}',
        "Phase 5 Reviewer-Proof Audit Suite (Level Stratification, Matched YOLO/Tau, Multi-Class, Traffic, Standard COCO mAP, Bootstrap CI)",
        env,
    )

    # Package final archive
    tar_path = work_root / "paper2_q1_vast4090_results.tar.gz"
    _run_cmd(f'tar -czf "{tar_path}" -C "{out_root}" .', f"Package all results to {tar_path}", env)
    (out_root / "DONE_FLAG.txt").write_text("ALL_5_PHASES_Q1_COMPLETED_OK\n", encoding="utf-8")
    print(f"\n=== ALL 5 Q1 PHASES COMPLETED IN {(time.time() - t_all)/60.0:.1f} MIN ===", flush=True)


if __name__ == "__main__":
    main()
