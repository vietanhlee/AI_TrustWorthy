# -*- coding: utf-8 -*-
"""Bộ kiểm thử toàn diện offline (tiny HuggingFace models) cho Paper 6."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import List

import pytest
import torch

from paper_6_qformer_mechanism.attacks.qformer_attacks import (
    QF_ATTACK_REGISTRY,
    QFAttackSpec,
    generate_qformer_adversarial,
)
from paper_6_qformer_mechanism.core.adapters import build_tiny_offline_qformer_adapter
from paper_6_qformer_mechanism.core.causal_qformer_surgery import (
    QFORMER_ARMS,
    run_2x2_qformer_causal_interventions,
)
from paper_6_qformer_mechanism.core.config import load_config
from paper_6_qformer_mechanism.core.dataset_loader import build_synthetic_qformer_dataset
from paper_6_qformer_mechanism.run_all_experiments import run_pipeline
from paper_6_qformer_mechanism.tools.reporting_and_audit import generate_all_tables
from paper_6_qformer_mechanism.utils.io_helpers import save_json

PAPER6_DIR = Path(__file__).resolve().parent.parent


def test_p6_ast_and_self_contained_imports():
    files: List[Path] = [p for p in sorted(PAPER6_DIR.rglob("*.py")) if "__pycache__" not in p.parts]
    assert len(files) >= 12
    forbidden = ("paper_1_", "paper_2_", "paper_3_", "paper_4_", "paper_5_", "paper_7_", "paper_8_", "paper_9_", "edge_sec_pro")
    for p in files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                for target in [mod, *[a.name for a in node.names]]:
                    for bad in forbidden:
                        assert not target.startswith(bad), f"Vi phạm self-contained tại {p}: {target}"


@pytest.mark.parametrize("mod_name", [
    "paper_6_qformer_mechanism.core.config",
    "paper_6_qformer_mechanism.core.dataset_loader",
    "paper_6_qformer_mechanism.core.adapters",
    "paper_6_qformer_mechanism.core.causal_qformer_surgery",
    "paper_6_qformer_mechanism.core.telemetry",
    "paper_6_qformer_mechanism.core.adv_cache",
    "paper_6_qformer_mechanism.attacks.qformer_attacks",
    "paper_6_qformer_mechanism.tools.reporting_and_audit",
    "paper_6_qformer_mechanism.experiments.pipeline",
    "paper_6_qformer_mechanism.run_all_experiments",
])
def test_p6_imports(mod_name: str):
    assert importlib.import_module(mod_name) is not None


def test_p6_exact_2x2_causal_qformer_reconstruction_and_attacks():
    dev = torch.device("cpu")
    ret = build_tiny_offline_qformer_adapter("Salesforce/blip2-itm-vit-g-coco", "blip2_itm", dev, 32, 8)
    gen = build_tiny_offline_qformer_adapter("Salesforce/blip2-opt-2.7b", "blip2_opt", dev, 32, 8)
    ib = build_tiny_offline_qformer_adapter("Salesforce/instructblip-vicuna-7b", "instructblip", dev, 32, 8)
    b1 = build_tiny_offline_qformer_adapter("Salesforce/blip-itm-base-coco", "blip1_itm", dev, 32, 1)

    bundle = build_synthetic_qformer_dataset(3, 3, 32, 3, seed=42)
    t_emb, t_tok = ret.encode_texts_for_itc([f"a photo of a {v}" for v in bundle.vocabulary])
    s = bundle.eval_samples[0]

    # Exact reconstruction 2x2 M_ViT x A_QF
    adv_noise = torch.clamp(s.image_tensor + 0.2 * torch.randn_like(s.image_tensor), 0.0, 1.0)
    res = run_2x2_qformer_causal_interventions(ret, s.image_tensor.unsqueeze(0), adv_noise.unsqueeze(0), t_emb)
    assert res["reconstruction_max_abs_err_clean"] < 1e-4
    assert res["reconstruction_max_abs_err_attack"] < 1e-4
    assert set(res["arms"].keys()) == set(QFORMER_ARMS)

    # Kiểm tra các tấn công Q-Former tuân thủ L_inf
    for atk in QF_ATTACK_REGISTRY:
        target_adp = gen if atk == "itg_pope_flip" else ret
        sp = QFAttackSpec(atk, 16.0 / 255.0, 4.0 / 255.0, 2, seed=42)
        xa, _ = generate_qformer_adversarial(
            target_adp, s, t_emb if target_adp is ret else None, t_tok if target_adp is ret else None,
            [0], [1], sp, pope_prompt="Question: Is there a person? Answer:"
        )
        assert xa.shape == s.image_tensor.shape
        if atk != "gaussian_noise":
            linf = float(torch.max(torch.abs(xa - s.image_tensor)).item())
            assert 0.0 < linf <= 16.0 / 255.0 + 1e-5

    assert b1.extract_qformer_components(s.image_tensor.unsqueeze(0)).query_proj_embeds.shape[0] == 1
    assert ib.evaluate_pope_yes_no(s.image_tensor, "Question: Is there a person? Answer:")["yes_prob"] >= 0.0


def test_p6_anti_hardcode_and_end_to_end_pipeline(tmp_path: Path):
    sdir = tmp_path / "sum"
    tdir = tmp_path / "tab"
    save_json({"dynamics_rows": [{"attack": "query_rank_collapse", "effective_rank_mean": 2.34, "cosine_redundancy_mean": 0.912, "winning_query_turnover_pct": 66.7, "spatial_hit_rate_mean": 0.25, "itc_top1_acc": 0.12, "itm_acc": 0.34}]}, sdir / "task1_qformer_dynamics.json")
    save_json({"arm_summary": {"clean": {"pos_itc_sim_mean": 0.41, "effective_rank_mean": 5.2, "winning_query_turnover_pct": 0.0}}, "anova_2x2_itc_drop": {"main_M_ViT": {"partial_eta_sq": 0.881}, "main_A_QF": {"partial_eta_sq": 0.244}}}, sdir / "task2_causal_qformer_surgery.json")
    save_json({"inversion_rows": [{"eps_255": 4.0, "inversion_rate_pct": 33.3, "delta_r2_cv_linear": 0.008, "vif": 2.1}]}, sdir / "task3_crosstask_inversion.json")
    save_json({"generative_rows": [{"model_tag": "blip2_opt", "condition": "clean", "pope_acc": 0.75, "pope_yes_rate": 0.5, "chair_s": 10.0, "chair_i": 5.0}]}, sdir / "task4_generative_pope_chair.json")
    save_json({"latency_rows": [{"model_tag": "blip2_itm", "clean_mean_ms": 4.2, "adv_mean_ms": 4.3, "tost_p_value": 0.001}]}, sdir / "task5_latency_tost.json")

    gen = generate_all_tables(sdir, tdir, tmp_path)
    assert "0.881" in Path(gen["latex_macros"]).read_text(encoding="utf-8")
    save_json({"dynamics_rows": [{}]}, sdir / "task1_qformer_dynamics.json")
    with pytest.raises(KeyError):
        generate_all_tables(sdir, tdir, tmp_path)

    cfg = load_config(cli_overrides={
        "paths": {"output_dir": str(tmp_path / "out"), "cache_dir": str(tmp_path / "cache"), "fig_dir": str(tmp_path / "fig")},
        "dataset": {"dataset_type": "synthetic", "cohort_size": 3, "calibration_size": 3},
        "models": {"generative_models": ["blip2_opt_2_7b", "instructblip_vicuna_7b"], "tiny_offline_image_size": 32, "tiny_offline_num_queries": 8},
        "attack": {"pgd_steps": 2, "seeds": [42]},
        "evaluation": {"bootstrap_replicates": 50, "latency_warmup": 1, "latency_runs": 4},
        "tiny_offline": True,
        "device": "cpu",
    })
    res = run_pipeline(cfg)
    assert res["outputs"][7]["audit"]["verified"] is True
    assert (cfg.paths.output_dir / "paper6_metrics.tex").exists()
    assert (cfg.paths.fig_dir / "fig2_causal_qformer_surgery.pdf").exists()
