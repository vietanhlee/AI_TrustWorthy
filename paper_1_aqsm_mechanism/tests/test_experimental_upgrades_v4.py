# -*- coding: utf-8 -*-
"""
Unit tests cho các nâng cấp mã nguồn thực nghiệm V4 (paper_1_aqsm_mechanism):
1. Bất biến của AQSM C_bg theo --batch_size và đồng bộ mặc định (lambda_rank=1.2, bg_seed=42).
2. Chọn mẫu ngẫu nhiên có seed (sampling_mode="random") và đồng bộ CLI create_base_parser.
3. Sửa lỗi đơn vị TOST trên normalized entropy vs pp_anchors.
4. Hỗ trợ multi-restart PGD & loại bỏ cắt bước ngầm ở eps < 16/255.
5. Hiệu chỉnh Holm-Bonferroni & đo bất định hiệu chuẩn đa lát cắt (Wilson 95% CI).
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_1_aqsm_mechanism.core.attack_generator import DETRAttackGenerator
from paper_1_aqsm_mechanism.core.dataset_loader import FlexibleCOCODataset
from paper_1_aqsm_mechanism.experiments.config import (
    get_dataset_seed,
    get_legacy_low_eps_steps,
    get_sampling_mode,
    update_experiment_paths,
)
from paper_1_aqsm_mechanism.experiments.tasks.task8_defense_evaluation import (
    _compute_wilson_95ci_pct,
    compute_repeated_calibration_stability,
)
from paper_1_aqsm_mechanism.tools.compute_nonparametric_statistics import (
    compute_paired_tost_equivalence,
    holm_bonferroni_adjust,
)
from paper_1_aqsm_mechanism.utils.cli import create_base_parser


class _TinyEncoderDETR(nn.Module):
    """Mô hình giả lập nhẹ có encoder logits (S=600) và decoder logits khả vi trên CPU."""

    def __init__(self, num_candidates: int = 600, num_queries: int = 50, num_classes: int = 5):
        super().__init__()
        self.num_candidates = num_candidates
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.enc_head = nn.Linear(16, num_candidates * num_classes)
        self.dec_head = nn.Linear(16, num_queries * num_classes)
        self.box_head = nn.Linear(16, num_queries * 4)

    def forward(self, pixel_values, labels=None, return_dict=True, **kwargs):
        bsz = pixel_values.shape[0]
        feat = torch.relu(self.conv(pixel_values)).mean(dim=(-2, -1))  # [B, 16]
        enc_logits = self.enc_head(feat).view(bsz, self.num_candidates, self.num_classes)
        dec_logits = self.dec_head(feat).view(bsz, self.num_queries, self.num_classes)
        pred_boxes = torch.sigmoid(self.box_head(feat).view(bsz, self.num_queries, 4))
        loss = (dec_logits.mean() ** 2) if labels is not None else None
        return SimpleNamespace(
            logits=dec_logits,
            pred_boxes=pred_boxes,
            enc_outputs_class=enc_logits,
            loss=loss,
        )


class _TinyWrapper:
    def __init__(self):
        torch.manual_seed(123)
        self.model = _TinyEncoderDETR().eval()
        self.device = torch.device("cpu")
        self.is_sigmoid = True
        self.num_queries = 50


class TestExperimentalUpgradesV4(unittest.TestCase):
    def test_batch_size_invariance_c_bg_and_canonical_aqsm(self):
        wrapper = _TinyWrapper()
        attacker = DETRAttackGenerator(wrapper, epsilon=16.0 / 255.0, alpha=2.0 / 255.0, num_steps=3)
        torch.manual_seed(7)
        x = torch.rand(8, 3, 24, 24)
        img_ids = [101, 205, 309, 412, 518, 622, 735, 844]

        adv_by_bs = {}
        for bs in (1, 2, 4, 8):
            chunks = []
            for start in range(0, 8, bs):
                end = start + bs
                chunks.append(
                    attacker.generate_query_selection_attack(
                        x[start:end],
                        steps=3,
                        image_ids=img_ids[start:end],
                    )
                )
            adv_by_bs[bs] = torch.cat(chunks, dim=0)

        for bs in (2, 4, 8):
            max_diff = float((adv_by_bs[1] - adv_by_bs[bs]).abs().max().item())
            self.assertLess(max_diff, 1e-6, f"AQSM output khác nhau theo batch_size={bs}: diff={max_diff}")

        # Kiểm chứng biên L_inf và khoảng [0, 1]
        delta_max = float((adv_by_bs[4] - x).abs().max().item())
        self.assertLessEqual(delta_max, (16.0 / 255.0) + 1e-6)
        self.assertGreaterEqual(float(adv_by_bs[4].min().item()), 0.0)
        self.assertLessEqual(float(adv_by_bs[4].max().item()), 1.0)

    def test_random_sampling_reproducibility_and_cli_sync(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            img_dir = root / "val2017"
            img_dir.mkdir(parents=True, exist_ok=True)
            images_meta = []
            annotations_meta = []
            for idx in range(1, 13):
                fname = f"{idx:012d}.jpg"
                Image.new("RGB", (32, 32), color=(idx * 15 % 255, 40, 80)).save(img_dir / fname)
                images_meta.append({"id": idx, "file_name": fname, "width": 32, "height": 32})
                annotations_meta.append({
                    "id": idx,
                    "image_id": idx,
                    "category_id": 1,
                    "bbox": [4.0, 4.0, 12.0, 12.0],
                    "iscrowd": 0,
                })
            ann_file = root / "instances_val2017.json"
            ann_file.write_text(
                json.dumps({
                    "images": images_meta,
                    "annotations": annotations_meta,
                    "categories": [{"id": c, "name": f"cat_{c}"} for c in range(1, 81)],
                }),
                encoding="utf-8",
            )

            ds_seq = FlexibleCOCODataset(img_dir, ann_file, img_size=32, max_samples=5, sampling_mode="sequential")
            ds_r1 = FlexibleCOCODataset(img_dir, ann_file, img_size=32, max_samples=5, sampling_mode="random", dataset_seed=42)
            ds_r2 = FlexibleCOCODataset(img_dir, ann_file, img_size=32, max_samples=5, sampling_mode="random", dataset_seed=42)
            ds_r3 = FlexibleCOCODataset(img_dir, ann_file, img_size=32, max_samples=5, sampling_mode="random", dataset_seed=99)

            self.assertEqual(ds_seq.image_ids, [1, 2, 3, 4, 5])
            self.assertEqual(ds_r1.image_ids, ds_r2.image_ids)
            self.assertEqual(len(ds_r1.image_ids), 5)
            self.assertNotEqual(ds_r1.image_ids, ds_seq.image_ids)
            self.assertNotEqual(ds_r1.image_ids, ds_r3.image_ids)

            # Kiểm tra CLI action sync và khôi phục lại mặc định sau test
            prev_mode = get_sampling_mode()
            prev_seed = get_dataset_seed()
            try:
                parser = create_base_parser("Test CLI")
                args = parser.parse_args(["--sampling_mode", "random", "--dataset_seed", "77"])
                self.assertEqual(args.sampling_mode, "random")
                self.assertEqual(get_sampling_mode(), "random")
                self.assertEqual(get_dataset_seed(), 77)
            finally:
                os.environ["EDGE_SEC_SAMPLING_MODE"] = prev_mode
                os.environ["EDGE_SEC_DATASET_SEED"] = str(prev_seed)
                update_experiment_paths(sampling_mode=prev_mode, dataset_seed=prev_seed)

    def test_tost_unit_justification_entropy(self):
        ent_a = [0.410, 0.422, 0.405, 0.415, 0.418]
        ent_b = [0.412, 0.420, 0.406, 0.414, 0.417]
        res_generic = compute_paired_tost_equivalence(ent_a, ent_b, bound=0.02, alpha=0.05)
        self.assertNotIn("N_q=300", res_generic["bound_justification"])

        res_anchor = compute_paired_tost_equivalence(
            [11.0, 12.0, 10.5, 11.2],
            [11.1, 11.8, 10.7, 11.0],
            bound=2.0,
            alpha=0.05,
            metric_unit="pp_anchors",
        )
        self.assertIn("N_q=300", res_anchor["bound_justification"])

    def test_pgd_restarts_and_no_low_eps_truncation_default(self):
        self.assertFalse(get_legacy_low_eps_steps())
        wrapper = _TinyWrapper()
        attacker = DETRAttackGenerator(wrapper, epsilon=8.0 / 255.0, alpha=2.0 / 255.0, num_steps=2)
        torch.manual_seed(99)
        x = torch.rand(2, 3, 24, 24)
        ids = [11, 22]

        adv_aqsm = attacker.generate_query_selection_attack(x, steps=2, restarts=2, image_ids=ids)
        adv_van = attacker.generate_vanishing_attack(x, steps=2, restarts=2, image_ids=ids)
        adv_pgd = attacker.generate_standard_task_pgd(x, steps=2, restarts=2, image_ids=ids)
        for adv in (adv_aqsm, adv_van, adv_pgd):
            self.assertEqual(adv.shape, x.shape)
            self.assertTrue(torch.isfinite(adv).all())
            self.assertLessEqual(float((adv - x).abs().max().item()), (8.0 / 255.0) + 1e-6)

    def test_holm_bonferroni_and_repeated_calibration_ci(self):
        adj = holm_bonferroni_adjust({"h1": 0.001, "h2": 0.02, "h3": 0.04})
        self.assertAlmostEqual(adj["h1"], 0.003, places=6)
        self.assertAlmostEqual(adj["h2"], 0.04, places=6)
        self.assertAlmostEqual(adj["h3"], 0.04, places=6)

        ci_lo, ci_hi = _compute_wilson_95ci_pct(3, 60)
        self.assertLess(ci_lo, 5.0)
        self.assertGreater(ci_hi, 5.0)

        rng = np.random.default_rng(123)
        clean_d = rng.normal(loc=40.0, scale=10.0, size=100)
        clean_m = rng.normal(loc=0.05, scale=0.015, size=100)
        adv_d = rng.normal(loc=2.0, scale=0.8, size=70)
        adv_m = rng.normal(loc=0.002, scale=0.001, size=70)
        stab = compute_repeated_calibration_stability(
            clean_dropoffs=clean_d,
            clean_margins=clean_m,
            adv_aqsm_dropoffs=adv_d,
            adv_aqsm_margins=adv_m,
            n_cal=30,
            target_fpr=0.05,
            n_splits=10,
            seed=42,
        )
        self.assertEqual(stab["n_splits"], 10)
        self.assertGreaterEqual(stab["clean_fpr_mean_pct"], 0.0)
        self.assertGreater(stab["aqsm_tpr_mean_pct"], 80.0)
        self.assertGreaterEqual(stab["fused_threshold_cv"], 0.0)

    def test_task6_paired_latency_ci_and_wilcoxon(self):
        from paper_1_aqsm_mechanism.experiments.tasks.task6_latency_profiler import profile_pipeline_latency

        class _ProfilerTinyDETR(_TinyEncoderDETR):
            def __init__(self):
                super().__init__(num_candidates=16, num_queries=8, num_classes=5)
                self.backbone = lambda x, m: [(torch.zeros((x.shape[0], 16, 4, 4)), m)]
                self.encoder_input_proj = [lambda t: t]
                self.encoder = lambda feats, return_dict=True: SimpleNamespace(last_hidden_state=feats)
                self.decoder_input_proj = [lambda t: t]
                self.config = SimpleNamespace(
                    num_feature_levels=1,
                    num_queries=8,
                    anchor_image_size=None,
                    learn_initial_query=False,
                )
                self.generate_anchors = lambda shapes, device=None, dtype=torch.float32: (
                    torch.zeros((1, 16, 4), device=device, dtype=dtype),
                    torch.ones((1, 16, 1), device=device, dtype=dtype),
                )
                self.enc_output = lambda mem: mem
                self.enc_score_head = lambda om: torch.zeros((om.shape[0], om.shape[1], 5), device=om.device)
                self.enc_bbox_head = lambda om: torch.zeros((om.shape[0], om.shape[1], 4), device=om.device)
                self.decoder = lambda **kw: SimpleNamespace(
                    intermediate_logits=torch.zeros((1, 1, 8, 5)),
                    intermediate_reference_points=torch.zeros((1, 1, 8, 4)),
                )

            def forward(self, pixel_values, pixel_mask=None, labels=None, return_dict=True, **kwargs):
                return super().forward(pixel_values, labels=labels, return_dict=return_dict, **kwargs)

        wrapper = _TinyWrapper()
        wrapper.model = _ProfilerTinyDETR().eval()
        wrapper.num_queries = 8
        wrapper.decoder_layers = 1

        with tempfile.TemporaryDirectory() as tmpdir:
            update_experiment_paths(output_dir=Path(tmpdir))
            sample_x = torch.rand(3, 3, 24, 24)
            out = profile_pipeline_latency(
                wrapper=wrapper,
                sample_img=sample_x,
                n_runs=6,
                n_warmup=1,
                cnn_baseline="none",
            )
            self.assertIn("paired_latency_comparisons", out)
            self.assertIn("AQSM_Attack_vs_Clean", out["paired_latency_comparisons"])
            cmp_aq = out["paired_latency_comparisons"]["AQSM_Attack_vs_Clean"]
            self.assertEqual(cmp_aq["n_paired_runs"], 6)
            self.assertEqual(len(cmp_aq["paired_bootstrap_ci95_ms"]), 2)
            self.assertGreaterEqual(cmp_aq["wilcoxon_p"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
