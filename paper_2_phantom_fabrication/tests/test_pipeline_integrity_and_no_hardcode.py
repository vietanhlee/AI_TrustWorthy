# -*- coding: utf-8 -*-
"""
Test Suite: paper_2_phantom_fabrication/tests/test_pipeline_integrity_and_no_hardcode.py
Mục đích: Kiểm định toàn diện chuẩn Production cho Paper 2 (theo template Paper 1):
  1. AST Syntax & Import Integrity trên TOÀN BỘ module .py (phát hiện NameError/ImportError sớm).
  2. Strict Anti-Hardcode Test: tiêm số liệu giả vào post_run_engine & generate_publication_tables,
     xác nhận 0% rò rỉ số liệu cũ và ném KeyError khi thiếu dữ liệu bắt buộc.
  3. Zero Cache Collision Isolation (k_fake, model_tag, pgd_seed).
  4. Concentric Geometry Telemetry (IoU thấp, IoMin cao, pairwise_phantom_points).
  5. Downstream Proxies đã sửa bug (ByteTrack Kalman Tracks vs Detections, AEB Phantom-Only & Clear-Corridor).
  6. Two-Tier Statistics, Repeated-Measures 2x2 ANOVA, Holm-Bonferroni & Paired TOST Equivalence.
  7. Fair Unified Decoding, Isolated Filter Latency Profiler & Defense Pareto Sweeps.
  8. Multi-Model Config Resolution & Dynamic Path Getters.
"""

import ast
import importlib
import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch

PAPER2_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PAPER2_DIR.parent


def _iter_active_python_files() -> List[Path]:
    files: List[Path] = []
    for p in sorted(PAPER2_DIR.rglob("*.py")):
        parts = set(p.parts)
        if "legacy_archive" in parts or "__pycache__" in parts:
            continue
        files.append(p)
    root_runner = WORKSPACE_DIR / "run_paper2_clean_rebenchmark.py"
    if root_runner.exists():
        files.append(root_runner)
    return files


# -----------------------------------------------------------------------------
# 1. AST SYNTAX & MODULE IMPORT INTEGRITY
# -----------------------------------------------------------------------------
def test_all_python_files_parse_cleanly():
    py_files = _iter_active_python_files()
    assert len(py_files) >= 30, f"Kỳ vọng ít nhất 30 file Python active, tìm thấy {len(py_files)}"
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        try:
            ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError tại {path}: {exc}")


@pytest.mark.parametrize("module_name", [
    "paper_2_phantom_fabrication.experiments.config",
    "paper_2_phantom_fabrication.core.config",
    "paper_2_phantom_fabrication.core.adv_cache",
    "paper_2_phantom_fabrication.core.geometry_telemetry",
    "paper_2_phantom_fabrication.core.matcher",
    "paper_2_phantom_fabrication.core.coco_gt",
    "paper_2_phantom_fabrication.core.causal_surgery",
    "paper_2_phantom_fabrication.attacks.phantom_attacks",
    "paper_2_phantom_fabrication.attacks.yolo_attacks",
    "paper_2_phantom_fabrication.defenses.sqd_filter",
    "paper_2_phantom_fabrication.defenses.baseline_defenses",
    "paper_2_phantom_fabrication.downstream.bytetrack_sim",
    "paper_2_phantom_fabrication.downstream.aeb_simulation",
    "paper_2_phantom_fabrication.utils.cli",
    "paper_2_phantom_fabrication.utils.device",
    "paper_2_phantom_fabrication.utils.io_helpers",
    "paper_2_phantom_fabrication.utils.stats",
    "paper_2_phantom_fabrication.experiments.streaming_evaluator",
    "paper_2_phantom_fabrication.experiments.stage1_benchmark",
    "paper_2_phantom_fabrication.experiments.engines.cache_engine",
    "paper_2_phantom_fabrication.experiments.engines.ablation_engine",
    "paper_2_phantom_fabrication.experiments.engines.downstream_engine",
    "paper_2_phantom_fabrication.experiments.engines.defense_engine",
    "paper_2_phantom_fabrication.experiments.engines.figures_engine",
    "paper_2_phantom_fabrication.experiments.engines.post_run_engine",
    "paper_2_phantom_fabrication.experiments.tasks.task0_generate_adv_cache",
    "paper_2_phantom_fabrication.experiments.tasks.task1_multiseed_benchmark",
    "paper_2_phantom_fabrication.experiments.tasks.task2_sensitivity_sweeps",
    "paper_2_phantom_fabrication.experiments.tasks.task3_downstream_impact",
    "paper_2_phantom_fabrication.experiments.tasks.task4_defense_evaluation",
    "paper_2_phantom_fabrication.experiments.tasks.task5_causal_mechanism",
    "paper_2_phantom_fabrication.experiments.tasks.task6_latency_profiler",
    "paper_2_phantom_fabrication.experiments.tasks.task7_generate_figures",
    "paper_2_phantom_fabrication.experiments.tasks.task8_generate_tables",
    "paper_2_phantom_fabrication.experiments.tasks.task9_post_run_pipeline",
    "paper_2_phantom_fabrication.tools.compute_nonparametric_statistics",
    "paper_2_phantom_fabrication.tools.generate_publication_tables",
    "paper_2_phantom_fabrication.tools.generate_data_provenance_manifest",
    "paper_2_phantom_fabrication.tools.audit_data_provenance",
    "paper_2_phantom_fabrication.tools.run_multimodel_benchmark",
    "paper_2_phantom_fabrication.tools.download_coco5k",
    "paper_2_phantom_fabrication.tools.run_transferability_matrix",
    "paper_2_phantom_fabrication.colab_run_experiments",
])
def test_all_core_modules_import_cleanly(module_name: str):
    mod = importlib.import_module(module_name)
    assert mod is not None


# -----------------------------------------------------------------------------
# 2. ANTI-HARDCODE & STRICT PROVENANCE TEST
# -----------------------------------------------------------------------------
def test_zero_hardcode_in_post_run_and_tables(tmp_path: Path):
    from paper_2_phantom_fabrication.experiments.engines.post_run_engine import (
        _req,
        export_latex_metrics_macros,
        generate_markdown_report,
    )
    from paper_2_phantom_fabrication.tools.generate_publication_tables import (
        _require_val,
        generate_all_tables,
    )

    # Khẳng định Strict Provenance ném KeyError khi thiếu dữ liệu
    with pytest.raises(KeyError):
        _req({}, "map50_mean", label="test_missing")
    with pytest.raises(KeyError):
        _require_val({}, "phantoms_mean", ctx="test_missing")

    # Tiêm telemetry tổng hợp với bộ số nhận diện độc nhất (khác 100% số bài báo cũ)
    synthetic = {
        "metadata": {"model_name": "PekingU/rtdetr_r50vd", "model_tag": "rtdetr_r50vd"},
        "table1_benchmarks": {
            "model_tag": "rtdetr_r50vd",
            "rtdetr_aggregated": {
                "Clean": {"map50_mean": 44.44, "map50_std": 0.11, "asr_mean": 0.0, "asr_std": 0.0, "phantoms_mean": 0.12, "phantoms_std": 0.01, "active_mean": 4.21, "displacement_mean": 0.0, "latency_mean": 13.37},
                "Untargeted_PGD": {"map50_mean": 12.34, "map50_std": 0.22, "asr_mean": 21.21, "asr_std": 0.33, "phantoms_mean": 1.11, "phantoms_std": 0.05, "active_mean": 5.01, "displacement_mean": 51.51, "latency_mean": 13.40},
                "EQF": {"map50_mean": 11.11, "map50_std": 0.25, "asr_mean": 98.76, "asr_std": 0.12, "phantoms_mean": 7.77, "phantoms_std": 0.34, "active_mean": 14.44, "displacement_mean": 63.63, "latency_mean": 13.42},
                "DQF": {"map50_mean": 15.55, "map50_std": 0.20, "asr_mean": 96.54, "asr_std": 0.18, "phantoms_mean": 3.33, "phantoms_std": 0.19, "active_mean": 9.99, "displacement_mean": 41.41, "latency_mean": 13.39},
            },
            "yolov8_aggregated": {
                "Clean": {"map50_mean": 39.39, "map50_std": 0.10, "asr_mean": 0.0, "asr_std": 0.0, "phantoms_mean": 0.05, "phantoms_std": 0.01, "post_nms_mean": 3.88, "latency_cpu_mean": 42.42},
                "Targeted_Localized": {"map50_mean": 9.09, "map50_std": 0.15, "asr_mean": 87.65, "asr_std": 0.25, "phantoms_mean": 2.22, "phantoms_std": 0.08, "pre_nms_mean": 25.00, "post_nms_mean": 5.00, "latency_cpu_mean": 71.71},
            },
            "statistical_tests": {
                "eqf_vs_untargeted_displacement": {"t_statistic": 8.88, "p_value": 0.0123, "df": 2},
            },
        },
        "table4_defenses": [
            {
                "name": "No Defense (Raw Model)",
                "clean_retention_mean": 100.0,
                "clean_map50_shift_mean": 0.0,
                "eqf_rejection_mean": 0.0,
                "surviving_eqf_mean": 7.77,
                "dqf_rejection_mean": 0.0,
                "surviving_dqf_mean": 3.33,
                "isolated_filter_latency_ms": 0.001,
            },
            {
                "name": "SQD-Filter (dist=0.15)",
                "clean_retention_mean": 82.82,
                "clean_map50_shift_mean": -6.66,
                "eqf_rejection_mean": 74.74,
                "surviving_eqf_mean": 1.96,
                "dqf_rejection_mean": 55.55,
                "surviving_dqf_mean": 1.48,
                "isolated_filter_latency_ms": 0.123,
            },
        ],
    }

    t_path = tmp_path / "paper2_complete_telemetry.json"
    t_path.write_text(json.dumps(synthetic), encoding="utf-8")

    md_path = tmp_path / "REPORT.md"
    tex_path = tmp_path / "macros.tex"
    generate_markdown_report(t_path, md_path)
    export_latex_metrics_macros(t_path, tex_path)
    tbl_res = generate_all_tables(outputs_dir=tmp_path, telemetry_path=t_path)

    combined_output = "\n".join([
        md_path.read_text(encoding="utf-8"),
        tex_path.read_text(encoding="utf-8"),
        Path(tbl_res["all_tables_tex"]).read_text(encoding="utf-8"),
        Path(tbl_res["all_tables_md"]).read_text(encoding="utf-8"),
    ])

    # Xác nhận số giả xuất hiện đầy đủ
    for expected in ("44.44", "11.11", "7.77", "3.33", "74.74", "55.55"):
        assert expected in combined_output, f"Số liệu động {expected} không xuất hiện trong output!"

    # Xác nhận tuyệt đối KHÔNG rò rỉ số hardcode từ bản thảo cũ
    for forbidden in ("62.42", "19.37", "19.44", "88.91", "7,750", "-70.77", "66.88"):
        assert forbidden not in combined_output, f"PHÁT HIỆN RÒ RỈ HARDCODE '{forbidden}' trong output!"


# -----------------------------------------------------------------------------
# 3. ZERO CACHE COLLISION ISOLATION TEST
# -----------------------------------------------------------------------------
def test_adv_cache_zero_collision_keys():
    from paper_2_phantom_fabrication.core.adv_cache import make_cache_filename_stem

    s_k5 = make_cache_filename_stem("EQF", 16, 8, 1, 300, model_tag="rtdetr_r18vd", k_fake=5)
    s_k50 = make_cache_filename_stem("EQF", 16, 8, 1, 300, model_tag="rtdetr_r18vd", k_fake=50)
    s_r50 = make_cache_filename_stem("EQF", 16, 8, 1, 300, model_tag="rtdetr_r50vd", k_fake=50)
    s_seed = make_cache_filename_stem("EQF", 16, 8, 1, 300, model_tag="rtdetr_r18vd", k_fake=50, pgd_seed=42)

    assert len({s_k5, s_k50, s_r50, s_seed}) == 4, "Phát hiện trùng khóa cache giữa các cấu hình khác nhau!"


# -----------------------------------------------------------------------------
# 4. CONCENTRIC GEOMETRY TELEMETRY TEST
# -----------------------------------------------------------------------------
def test_concentric_geometry_telemetry():
    from paper_2_phantom_fabrication.core.geometry_telemetry import compute_pairwise_phantom_geometry

    # 2 hộp đồng tâm tại (0.5, 0.5): một hộp nhỏ 0.1x0.1 và một hộp lớn 0.5x0.5
    dets = [{
        "boxes": np.array([
            [0.45, 0.45, 0.55, 0.55],
            [0.25, 0.25, 0.75, 0.75],
        ], dtype=np.float32),
        "labels": np.array([1, 1], dtype=np.int64),
    }]
    gts = [{"boxes_xyxy": np.zeros((0, 4), dtype=np.float32), "labels": np.zeros((0,), dtype=np.int64)}]

    geo = compute_pairwise_phantom_geometry(dets, gts, target_cls=1)
    summary = geo["summary"]
    assert summary["total_pairs"] == 1
    assert summary["colocated_pairs"] == 1
    assert summary["all_pairs_iou_median"] == pytest.approx(0.04, abs=1e-4)
    assert summary["all_pairs_iomin_median"] == pytest.approx(1.0, abs=1e-4)
    assert summary["colocated_low_iou_lt025_pct"] == pytest.approx(100.0, abs=1e-4)
    assert summary["colocated_high_iomin_ge050_pct"] == pytest.approx(100.0, abs=1e-4)
    assert len(geo["pairwise_phantom_points"]["center_distances"]) == 1


# -----------------------------------------------------------------------------
# 5. BYTETRACK & AEB DOWNSTREAM PROXY TESTS
# -----------------------------------------------------------------------------
def test_bytetrack_and_aeb_proxies_fixed():
    from paper_2_phantom_fabrication.downstream.aeb_simulation import simulate_aeb_braking_events
    from paper_2_phantom_fabrication.downstream.bytetrack_sim import simulate_bytetrack_tracking_failures

    gt_list = [
        {"boxes_xyxy": np.array([[0.10, 0.10, 0.20, 0.20]], dtype=np.float32), "labels": np.array([2])},
        {"boxes_xyxy": np.array([[0.80, 0.10, 0.90, 0.20]], dtype=np.float32), "labels": np.array([2])},
    ]
    clean_preds = [
        {"boxes": np.array([[0.10, 0.10, 0.20, 0.20]], dtype=np.float32), "scores": np.array([0.9]), "labels": np.array([2])},
        {"boxes": np.array([[0.80, 0.10, 0.90, 0.20]], dtype=np.float32), "scores": np.array([0.9]), "labels": np.array([2])},
    ]
    # Hộp ma lớn nằm giữa làn đường ego (x=0.45..0.55, h=0.25 -> khoảng cách gần < 28m)
    adv_preds = [
        {
            "boxes": np.array([
                [0.10, 0.10, 0.20, 0.20],
                [0.45, 0.40, 0.55, 0.65],
                [0.44, 0.35, 0.56, 0.70],
                [0.46, 0.42, 0.54, 0.62],
            ], dtype=np.float32),
            "scores": np.array([0.9, 0.85, 0.80, 0.75]),
            "labels": np.array([2, 1, 1, 1]),
        },
        {
            "boxes": np.array([
                [0.80, 0.10, 0.90, 0.20],
                [0.45, 0.40, 0.55, 0.65],
                [0.44, 0.38, 0.56, 0.68],
            ], dtype=np.float32),
            "scores": np.array([0.9, 0.88, 0.82]),
            "labels": np.array([2, 1, 1]),
        },
    ]

    bt = simulate_bytetrack_tracking_failures(clean_preds, adv_preds, gt_list=gt_list)
    assert bt["adv_dims_mean"] > bt["clean_dims_mean"]
    assert bt["adv_matrix_cells_mean"] > bt["clean_matrix_cells_mean"]
    assert "clean_matrix_dim" in bt and "adv_matrix_dim" in bt

    aeb = simulate_aeb_braking_events(clean_preds, adv_preds, gt_list=gt_list)
    assert aeb["clean_risk_28m"] == pytest.approx(0.0, abs=1e-4)
    assert aeb["adv_phantom_only_risk_28m"] == pytest.approx(100.0, abs=1e-4)
    assert aeb["clear_corridor_false_braking_rate_28m"] == pytest.approx(100.0, abs=1e-4)
    assert len(aeb["aeb_curve_adv_phantom_only"]) == len(aeb["distance_grid_m"])


# -----------------------------------------------------------------------------
# 6. TWO-TIER STATS, RM-ANOVA & PAIRED TOST EQUIVALENCE TESTS
# -----------------------------------------------------------------------------
def test_two_tier_stats_anova_and_tost():
    from paper_2_phantom_fabrication.utils.stats import (
        compute_paired_tost_equivalence,
        evaluate_multiseed_statistical_evidence,
        holm_bonferroni_adjust,
        repeated_measures_2x2_anova,
    )

    rng = np.random.default_rng(42)
    ref_map = {42: rng.normal(0.2, 0.05, 30).tolist(), 123: rng.normal(0.2, 0.05, 30).tolist()}
    cmp_map = {42: rng.normal(18.0, 2.0, 30).tolist(), 123: rng.normal(18.5, 2.0, 30).tolist()}
    ev = evaluate_multiseed_statistical_evidence(
        baseline_per_image_by_seed=ref_map,
        comparison_per_image_by_seed=cmp_map,
        seed_scalar_summary={42: 18.0, 123: 18.5},
        n_boot=500,
        seed=42,
    )
    assert ev["tier1_scalar_stability"]["n_seeds"] == 2
    assert ev["tier2_worst_seed_summary"]["all_seeds_p_lt_001"] is True
    assert ev["tier2_pooled_image_paired"]["wilcoxon_p_value"] < 1e-6

    # Repeated-Measures 2x2 ANOVA
    y00 = np.zeros(20)
    y10 = np.full(20, 12.0) + rng.normal(0, 0.5, 20)
    y01 = np.full(20, 2.0) + rng.normal(0, 0.5, 20)
    y11 = np.full(20, 16.0) + rng.normal(0, 0.5, 20)
    anova = repeated_measures_2x2_anova(y00, y11, y10, y01, n_boot=500, seed=42)
    assert anova["marginal_effects"]["ME_M"] > anova["marginal_effects"]["ME_Q"]
    assert anova["anova_table"]["Memory_M"]["p"] < 1e-6

    # Paired TOST timing invariance
    clean_lat = rng.normal(14.0, 0.2, 40)
    eqf_lat = clean_lat + rng.normal(0.05, 0.1, 40)
    tost = compute_paired_tost_equivalence(eqf_lat, clean_lat, bound=1.0, alpha=0.05)
    assert tost["is_equivalent"] is True
    assert tost["p_tost"] < 0.05

    # Holm-Bonferroni
    adj = holm_bonferroni_adjust([0.001, 0.02, 0.5])
    assert adj[0] == pytest.approx(0.003, abs=1e-6)
    assert adj[1] == pytest.approx(0.04, abs=1e-6)
    assert adj[2] == pytest.approx(0.5, abs=1e-6)


# -----------------------------------------------------------------------------
# 7. FAIR DEFENSE TIMING & MULTI-MODEL CONFIG TESTS
# -----------------------------------------------------------------------------
def test_fair_defense_profiler_and_multimodel_config():
    from paper_2_phantom_fabrication.defenses.baseline_defenses import (
        evaluate_defense_pareto_sweeps,
        profile_isolated_filter_latency,
    )
    from paper_2_phantom_fabrication.experiments.config import (
        infer_num_decoder_layers,
        resolve_model_name,
        resolve_pgd_schedule,
    )

    assert resolve_model_name("r50") == "PekingU/rtdetr_r50vd"
    assert resolve_model_name("r18") == "PekingU/rtdetr_r18vd"
    assert infer_num_decoder_layers("r50") == 6
    assert infer_num_decoder_layers("r18") == 3
    steps, alpha = resolve_pgd_schedule(4.0 / 255.0, base_steps=8)
    assert steps == 8 and alpha <= 4.0 / 255.0

    # Isolated filter profiler & Pareto sweep trên dữ liệu tổng hợp
    decoded = [
        {
            "boxes": np.array([[0.45, 0.45, 0.55, 0.55], [0.25, 0.25, 0.75, 0.75]], dtype=np.float32),
            "scores": np.array([0.9, 0.8], dtype=np.float32),
            "labels": np.array([1, 1], dtype=np.int64),
        }
    ]
    lat = profile_isolated_filter_latency(decoded, defense_type="sqd", kwargs={"dist_thresh": 0.15}, num_warmup=1, num_repeats=3)
    assert lat["mean_ms"] >= 0.0 and lat["p95_ms"] >= lat["median_ms"]

    # Pareto sweep trên logits/boxes nhỏ
    B, Q, C = 2, 10, 80
    clean_logits = torch.full((B, Q, C), -5.0)
    clean_logits[:, 0, 2] = 3.0
    clean_boxes = torch.full((B, Q, 4), 0.2)
    eqf_logits = clean_logits.clone()
    eqf_logits[:, 1:4, 1] = 3.0
    eqf_boxes = clean_boxes.clone()
    eqf_boxes[:, 1, :] = torch.tensor([0.5, 0.5, 0.1, 0.1])
    eqf_boxes[:, 2, :] = torch.tensor([0.5, 0.5, 0.4, 0.4])
    eqf_boxes[:, 3, :] = torch.tensor([0.51, 0.51, 0.25, 0.25])
    gt_list = [{"boxes_xyxy": np.array([[0.1, 0.1, 0.3, 0.3]], dtype=np.float32), "labels": np.array([2])} for _ in range(B)]

    pareto = evaluate_defense_pareto_sweeps(
        clean_logits=clean_logits,
        clean_boxes=clean_boxes,
        eqf_logits=eqf_logits,
        eqf_boxes=eqf_boxes,
        dqf_logits=eqf_logits,
        dqf_boxes=eqf_boxes,
        gt_list=gt_list,
        nominal_clean_active_mean=1.0,
        nominal_clean_map50=50.0,
        raw_eqf_phantoms_mean=3.0,
        raw_dqf_phantoms_mean=3.0,
        target_cls=1,
        sqd_radii=(0.05, 0.15),
        containment_thresholds=(0.30, 0.70),
    )
    assert len(pareto["sqd_radius_sweep"]) == 2
    assert len(pareto["containment_iomin_sweep"]) == 2

    from paper_2_phantom_fabrication.defenses.baseline_defenses import evaluate_defenses_suite
    suite = evaluate_defenses_suite(
        clean_logits=clean_logits,
        clean_boxes=clean_boxes,
        eqf_logits=eqf_logits,
        eqf_boxes=eqf_boxes,
        dqf_logits=eqf_logits,
        dqf_boxes=eqf_boxes,
        gt_list=gt_list,
        nominal_clean_active_mean=1.0,
        nominal_clean_map50=50.0,
        raw_eqf_phantoms_mean=3.0,
        raw_dqf_phantoms_mean=3.0,
        target_cls=1,
        timing_repeats=2,
    )
    assert len(suite) == 9
    assert any("Hybrid SQD+Containment" in d["name"] for d in suite)


def test_related_work_attacks_tog_and_daedalus():
    from types import SimpleNamespace
    from paper_2_phantom_fabrication.attacks.phantom_attacks import generate_batch_adversarial

    class _DummyDetr(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, pixel_values):
            b = pixel_values.shape[0]
            scale = pixel_values.mean(dim=(1, 2, 3), keepdim=True).view(b, 1, 1)
            logits = torch.full((b, 60, 80), -3.0, device=pixel_values.device) + scale
            pred_boxes = torch.full((b, 60, 4), 0.3, device=pixel_values.device) + 0.05 * scale
            enc = torch.full((b, 100, 80), -3.0, device=pixel_values.device) + scale
            return SimpleNamespace(logits=logits, pred_boxes=pred_boxes, enc_outputs_class=enc)

    m = _DummyDetr()
    bx = torch.rand(2, 3, 64, 64)
    for atk in ("TOG_Fabrication", "Daedalus_Flood", "EQF", "DQF", "Untargeted_PGD"):
        adv = generate_batch_adversarial(m, bx, attack_type=atk, epsilon=16 / 255, alpha=4 / 255, steps=2, k_fake_eqf=10, k_fake_dqf=5)
        assert adv.shape == bx.shape
        assert (adv - bx).abs().max().item() <= 16 / 255 + 1e-5
