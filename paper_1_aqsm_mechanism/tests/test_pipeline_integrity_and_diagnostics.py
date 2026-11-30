# -*- coding: utf-8 -*-
"""
Module: paper_1_aqsm_mechanism.tests.test_pipeline_integrity_and_diagnostics
Mục đích: Bộ kiểm thử toàn vẹn nghiệp vụ (Unit + Integration Tests) cho toàn bộ
các bản vá lỗi toán học và các thực nghiệm chẩn đoán nâng cấp trong luồng thực nghiệm chính:
  1. Kiểm tra tính đúng đắn trục kênh `dim=1` của `_token_cosine_similarity` trên feature map 4D `[B, C, H, W]`.
  2. Kiểm tra đồng bộ tuyệt đối công thức `dropoff` & `selection_margin` giữa `EncoderSelectionMonitor`,
     `AdaptiveAttackCalibrator` và `generate_adaptive_esm_attack`.
  3. Kiểm tra các thước đo `Rank-Weighted` / `Confidence-Weighted Turnover` phân biệt rạch ròi
     xáo trộn vô hại ở hạng thấp (gần rank 300) với đánh bật tiền cảnh ở hạng đầu.
  4. Kiểm tra đòn tấn công thứ 8 `box_misalign`, proxy On-The-Fly, và lịch bước PGD cố định `T = 15`.
  5. Kiểm tra nạp tập hiệu chuẩn sạch KHÔNG GIAO (`disjoint val2017 calibration pool`) và Ensemble 4 kênh trong Task 8.
  6. Kiểm tra đường cong phổ điểm 300 hạng thực nghiệm (Task 2 -> Task 7), xuất đầy đủ 6 lớp Decoder (Task 3 -> Stats),
     độc lập RNG trong Task 4, và quét 8 họ tấn công + hồi quy chẩn đoán 2 tầng `Encoder + Decoder` trong Task 5.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import pandas as pd
import torch
from transformers import RTDetrConfig, RTDetrResNetConfig

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_1_aqsm_mechanism.core.adaptive_calibrator import AdaptiveAttackCalibrator
from paper_1_aqsm_mechanism.core.attack_generator import DETRAttackGenerator
from paper_1_aqsm_mechanism.core.dataset_loader import (
    FlexibleCOCODataset,
    OnTheFlyAdvImageBatchProxy,
    load_disjoint_clean_calibration_proxy,
)
from paper_1_aqsm_mechanism.core.defense_engine import EncoderSelectionMonitor
from paper_1_aqsm_mechanism.core.detr_wrapper import RTDETRModelWrapper
from paper_1_aqsm_mechanism.core.mechanism_analyzer import compute_weighted_selection_turnover
from paper_1_aqsm_mechanism.experiments.config import (
    COHORT_SIZE,
    resolve_pgd_schedule,
    update_experiment_paths,
)


def _build_tiny_rtdetr_config(decoder_layers: int = 3, img_size: int = 160) -> RTDetrConfig:
    """Tạo cấu hình RT-DETR gọn nhẹ phục vụ test tích hợp tốc độ cao trên CPU."""
    bb_cfg = RTDetrResNetConfig(
        depths=[1, 1, 1, 1],
        hidden_sizes=[8, 16, 32, 64],
        embedding_size=8,
        out_features=["stage2", "stage3", "stage4"],
    )
    return RTDetrConfig(
        backbone_config=bb_cfg,
        d_model=32,
        encoder_hidden_dim=32,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_layers=decoder_layers,
        decoder_attention_heads=4,
        decoder_ffn_dim=32,
        decoder_in_channels=[32, 32, 32],
        encoder_in_channels=[16, 32, 64],
        num_queries=300,
        num_labels=80,
        num_feature_levels=3,
        decoder_n_points=4,
        image_size=img_size,
        _attn_implementation="eager",
    )


def _create_synthetic_coco(root: Path, num_images: int = 32, img_size: int = 160, id2label: dict = None):
    """Tạo thư mục ảnh COCO giả lập và annotations chuẩn."""
    img_dir = root / "val2017"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_file = root / "instances_val2017.json"
    rng = np.random.default_rng(123)
    images_meta = []
    annotations_meta = []
    categories_meta = [
        {"id": i + 1, "name": str(id2label[i]) if id2label and i in id2label else f"LABEL_{i}", "supercategory": "obj"}
        for i in range(80)
    ]
    ann_id = 1
    for i in range(num_images):
        img_id = 2000 + i
        fname = f"{img_id:012d}.jpg"
        arr = rng.integers(0, 255, size=(img_size, img_size, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / fname, quality=85)
        images_meta.append({"id": img_id, "file_name": fname, "width": img_size, "height": img_size})
        for b_k in range(2):
            x = float(12 + b_k * 45)
            y = float(15 + b_k * 35)
            w, h = 40.0, 36.0
            annotations_meta.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": int((i + b_k) % 5 + 1),
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0,
            })
            ann_id += 1
    with open(ann_file, "w", encoding="utf-8") as fp:
        json.dump({"images": images_meta, "annotations": annotations_meta, "categories": categories_meta}, fp)
    return img_dir, ann_file


class TestPipelineIntegrityAndDiagnostics(unittest.TestCase):
    """Kiểm chứng toàn diện tính đúng đắn toán học và tích hợp luồng chẩn đoán nâng cấp."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.img_size = 160
        cls.cfg3 = _build_tiny_rtdetr_config(decoder_layers=3, img_size=cls.img_size)
        cls.wrapper = RTDETRModelWrapper(custom_config=cls.cfg3, device=torch.device("cpu"))
        cls.wrapper.pretrained_model_name = "PekingU/rtdetr_r18vd"
        cls.wrapper.eval()

        cls.img_dir, cls.ann_file = _create_synthetic_coco(
            cls.root, num_images=32, img_size=cls.img_size, id2label=cls.wrapper.model.config.id2label
        )
        cls.out_dir = cls.root / "outputs"
        cls.cache_dir = cls.root / "cache"
        cls.fig_dir = cls.root / "fig"
        update_experiment_paths(
            folder_image=cls.img_dir,
            annotations=cls.ann_file,
            output_dir=cls.out_dir,
            cache_dir=cls.cache_dir,
            fig_dir=cls.fig_dir,
            model="PekingU/rtdetr_r18vd",
            img_size=cls.img_size,
            pgd_steps=2,
            legacy_low_eps_steps=False,
        )
        cls.dataset = FlexibleCOCODataset(
            folder_image=cls.img_dir,
            annotations_file=cls.ann_file,
            img_size=cls.img_size,
            id2label=cls.wrapper.model.config.id2label,
            lazy_tensors=True,
            device=torch.device("cpu"),
            max_samples=8,
        )

    @classmethod
    def tearDownClass(cls):
        update_experiment_paths(img_size=640, pgd_steps=15, legacy_low_eps_steps=False)
        cls._tmp.cleanup()

    def test_01_token_cosine_similarity_4d_channel_axis(self):
        """Đảm bảo cosine similarity trên tensor 4D `[B, C, H, W]` tính đúng dọc theo trục kênh `dim=1`."""
        self.assertEqual(COHORT_SIZE, 500)
        h_clean = torch.randn(2, 32, 6, 6)
        h_adv = h_clean.clone()
        # Đảo dấu duy nhất 1 vị trí không gian (0, 0) trên batch 0 -> đúng 1/36 token có cos = -1, 35/36 token có cos = +1
        h_adv[0, :, 0, 0] = -h_clean[0, :, 0, 0]
        cos_tok = DETRAttackGenerator._token_cosine_similarity(h_adv, h_clean)
        self.assertEqual(tuple(cos_tok.shape), (2, 36))
        expected_b0 = (-1.0 + 35.0 * 1.0) / 36.0
        self.assertAlmostEqual(float(cos_tok[0].mean().item()), expected_b0, places=5)
        self.assertAlmostEqual(float(cos_tok[1].mean().item()), 1.0, places=5)

    def test_02_esm_monitor_calibrator_formula_parity(self):
        """Đảm bảo ESM Monitor và AdaptiveAttackCalibrator trích xuất cùng 1 công thức dropoff & selection_margin."""
        clean_batch = self.dataset.tensors[:6]
        with torch.no_grad():
            out = self.wrapper.model(pixel_values=clean_batch, return_dict=True)
        d_mon, m_mon, gap_mon, span_mon = EncoderSelectionMonitor.extract_detailed_features_from_logits(
            out.enc_outputs_class, num_queries=300
        )
        self.assertEqual(len(d_mon), 6)
        self.assertTrue(np.all(span_mon >= 0.0))
        self.assertTrue(np.all(gap_mon >= -1e-7))

        cal = AdaptiveAttackCalibrator(self.wrapper, cache_path=self.out_dir / "cal_test.json")
        params = cal.fit(clean_batch, batch_size=3, force_recompute=True)
        self.assertAlmostEqual(float(np.median(d_mon)), params["clean_dropoff_median"], places=4)
        self.assertAlmostEqual(float(np.median(m_mon)), params["clean_margin_median"], places=5)

    def test_03_weighted_turnover_separates_low_vs_high_rank_swaps(self):
        """Đảm bảo DCG/Confidence-weighted turnover tách biệt xáo trộn hạng thấp với đánh bật tiền cảnh hạng cao."""
        s_clean = np.linspace(0.95, 0.01, 525, dtype=np.float64)
        ic = np.arange(300, dtype=np.int64)
        # Kịch bản A: Chỉ thay 30 hạng cuối (270..299) bằng 300..329
        ia_benign = np.concatenate([np.arange(0, 270), np.arange(300, 330)]).astype(np.int64)
        # Kịch bản B: Đánh bật đúng 30 hạng dẫn đầu (0..29) bằng 300..329
        ia_severe = np.concatenate([np.arange(30, 300), np.arange(300, 330)]).astype(np.int64)

        w_benign = compute_weighted_selection_turnover(s_clean, ic, ia_benign)
        w_severe = compute_weighted_selection_turnover(s_clean, ic, ia_severe)

        self.assertAlmostEqual(w_benign["unweighted_turnover_pct"], 10.0, places=5)
        self.assertAlmostEqual(w_severe["unweighted_turnover_pct"], 10.0, places=5)
        self.assertGreater(w_severe["dcg_rank_weighted_turnover_pct"], w_benign["dcg_rank_weighted_turnover_pct"] * 2.4)
        self.assertGreater(w_severe["conf_weighted_turnover_pct"], w_benign["conf_weighted_turnover_pct"] * 1.3)
        self.assertEqual(w_benign["top25_evicted_from_nq_pct"], 0.0)
        self.assertEqual(w_severe["top25_evicted_from_nq_pct"], 100.0)

    def test_04_pgd_schedule_and_box_misalign_attack(self):
        """Đảm bảo lịch bước PGD giữ cố định T=15 ở mọi mức epsilon và đòn box_misalign tôn trọng chuẩn L_inf."""
        for eps_num in (1, 2, 4, 8, 16):
            st, al = resolve_pgd_schedule(eps_num / 255.0, base_steps=15, legacy_low_eps_steps=False)
            self.assertEqual(st, 15)
            self.assertGreater(al, 0.0)

        eps = 8.0 / 255.0
        attacker = DETRAttackGenerator(self.wrapper, epsilon=eps, alpha=2.0 / 255.0, num_steps=2)
        x = self.dataset.tensors[:2]
        adv_box = attacker.generate_box_misalignment_attack(x, steps=2, image_ids=self.dataset.image_ids[:2])
        self.assertEqual(tuple(adv_box.shape), tuple(x.shape))
        self.assertLessEqual(float((adv_box - x).abs().max().item()), eps + 1e-5)
        self.assertGreaterEqual(float(adv_box.min().item()), 0.0)
        self.assertLessEqual(float(adv_box.max().item()), 1.0)

        proxy = OnTheFlyAdvImageBatchProxy(self.dataset.tensors, attack_name="box_misalign", eps_num=8, wrapper=self.wrapper, steps=1)
        sub = proxy[0:2]
        self.assertEqual(tuple(sub.shape), (2, 3, self.img_size, self.img_size))

    def test_05_disjoint_calibration_and_task8_4ch_ensemble(self):
        """Đảm bảo Task 8 tự động nạp tập sạch không giao từ val2017 và chạy đủ 4 kênh Ensemble."""
        from paper_1_aqsm_mechanism.experiments.tasks.task8_defense_evaluation import run_defense_evaluation

        cal_proxy, cal_ids = load_disjoint_clean_calibration_proxy(
            folder_image=self.img_dir,
            annotations_file=self.ann_file,
            excluded_image_ids=self.dataset.image_ids,
            max_cal_samples=24,
            img_size=self.img_size,
            min_disjoint_samples=20,
        )
        self.assertIsNotNone(cal_proxy)
        self.assertEqual(len(cal_ids), 24)
        self.assertTrue(set(cal_ids).isdisjoint(set(self.dataset.image_ids)))

        res8 = run_defense_evaluation(
            wrapper=self.wrapper,
            dataset=self.dataset,
            n_adaptive=4,
            cache_dir=self.cache_dir,
            run_sqa_ablation=True,
            batch_size=4,
            n_cal_disjoint=24,
        )
        self.assertEqual(res8["calibration_mode"], "disjoint_val2017_pool")
        self.assertEqual(res8["n_cal"], 24)
        self.assertEqual(res8["n_test"], len(self.dataset))
        self.assertIn("union_bound_4ch_pct", res8)
        self.assertIn("joint_evasion_success_pct", res8["adaptive_evasion"]["lambda_1.0"])
        self.assertIn("joint_evasion_success_pct", res8["adaptive_ensemble_evasion"]["lambda_1.0"])

    def test_06_task2_empirical_300_rank_curve_and_task7_plot(self):
        """Đảm bảo Task 2 lưu đường cong thực nghiệm 300 hạng và Task 7 vẽ thành công không cần nội suy."""
        from paper_1_aqsm_mechanism.experiments.tasks.task2_encoder_query_dynamics import run_encoder_query_dynamics_evaluation
        from paper_1_aqsm_mechanism.experiments.tasks.task7_generate_figures import plot_score_spectrum_figure

        out2 = run_encoder_query_dynamics_evaluation(
            wrapper=self.wrapper,
            clean_imgs=self.dataset.tensors,
            gt_list=self.dataset.gt_list,
            image_ids=self.dataset.image_ids,
            attacks_to_eval=("aqsm",),
            batch_size=4,
            cache_dir=self.cache_dir,
            hf_labels=self.dataset.hf_labels,
        )
        spec = out2["table6_query_selection"]["aqsm"]["score_spectrum"]
        self.assertEqual(len(spec["clean_rank_curve_mean"]), 300)
        self.assertEqual(len(spec["adv_rank_curve_mean"]), 300)
        self.assertIn("conf_weighted_turnover_pct", out2["table6_query_selection"]["aqsm"]["weighted_turnover"])

        pdf_out = self.fig_dir / "test_fig3.pdf"
        png_out = self.fig_dir / "test_fig3.png"
        plot_score_spectrum_figure(self.out_dir / "summary_json" / "encoder_query_dynamics.json", pdf_out, png_out)
        self.assertTrue(pdf_out.exists() and pdf_out.stat().st_size > 0)

    def test_07_six_layer_r50_telemetry_and_stats_audit(self):
        """Đảm bảo mô hình 6 lớp Decoder (như R50VD) xuất đầy đủ L1..L6 + ent_all ra CSV và được hậu kiểm."""
        from paper_1_aqsm_mechanism.experiments.telemetry_analyzer import run_mechanism_telemetry_cohort
        from paper_1_aqsm_mechanism.tools import compute_nonparametric_statistics as cns

        cfg6 = _build_tiny_rtdetr_config(decoder_layers=6, img_size=self.img_size)
        w6 = RTDETRModelWrapper(custom_config=cfg6, device=torch.device("cpu"))
        w6.pretrained_model_name = "PekingU/rtdetr_r50vd"
        w6.eval()

        clean_sub = self.dataset.tensors[:4]
        adv_sub = torch.clamp(clean_sub + 0.02, 0.0, 1.0)
        tel = run_mechanism_telemetry_cohort(
            wrapper=w6,
            clean_imgs=clean_sub,
            adv_imgs_dict={"aqsm": adv_sub},
            gt_list=self.dataset.gt_list[:4],
            batch_size=2,
        )
        self.assertEqual(tel["hypothesis_tests"]["observed_num_decoder_layers"], 6)
        csv_p = self.out_dir / "raw_csv" / "attention_telemetry_per_image.csv"
        df_tel = pd.read_csv(csv_p)
        for col in ("clean_ent_all", "aqsm_ent_all", "clean_ent_l6", "aqsm_ent_l6", "clean_top1_attn_weight"):
            self.assertIn(col, df_tel.columns)

        orig_raw = cns.RAW_CSV_DIR
        try:
            cns.RAW_CSV_DIR = self.out_dir / "raw_csv"
            att_stats = cns.analyze_attention_per_image()
            self.assertIn("attention_entropy_all_layers", att_stats)
            self.assertIn("top1_attention_weight_concentration", att_stats)
        finally:
            cns.RAW_CSV_DIR = orig_raw

    def test_08_task4_orthogonal_rng_and_task5_two_stage_regression(self):
        """Đảm bảo Task 4 xuất đủ cột CSV và Task 5 chạy 8 họ tấn công + hồi quy chẩn đoán 2 tầng."""
        from paper_1_aqsm_mechanism.experiments.tasks.task4_controlled_misrouting import run_controlled_misrouting_evaluation
        from paper_1_aqsm_mechanism.experiments.tasks.task5_matched_sweep import (
            CANONICAL_MULTI_FAMILY_ATTACKS,
            run_matched_budget_sweep,
        )

        run_controlled_misrouting_evaluation(
            wrapper=self.wrapper,
            dataset=self.dataset,
            batch_size=4,
            n_boot=20,
            cache_dir=self.cache_dir,
            n_dose_samples=4,
            seeds=[42, 100],
        )
        df_t4 = pd.read_csv(self.out_dir / "raw_csv" / "controlled_misrouting_per_image.csv")
        self.assertIn("center_only_ap50_mean", df_t4.columns)
        self.assertIn("scale_only_ap50_mean", df_t4.columns)

        res5 = run_matched_budget_sweep(
            wrapper=self.wrapper,
            clean_imgs=self.dataset.tensors,
            gt_list=self.dataset.gt_list,
            image_ids=self.dataset.image_ids,
            epsilons=[4.0 / 255.0, 16.0 / 255.0],
            batch_size=4,
            cache_dir=self.cache_dir,
            hf_labels=self.dataset.hf_labels,
            attacks=CANONICAL_MULTI_FAMILY_ATTACKS,
        )
        self.assertEqual(len(res5["attack_families"]), 9)
        self.assertIn("joint_two_stage_encoder_plus_decoder", res5["two_stage_diagnostic_regression"]["condition_level_loo_cv"])
        self.assertIn("per_epsilon_cross_attack", res5["dose_response_correlations"])
        self.assertTrue((self.out_dir / "summary_json" / "pycocotools_parity_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
