# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.tools.compute_nonparametric_statistics
Mục đích: Bộ tính toán thống kê phi tham số chuẩn Paper 1 cho Paper 2:
  - Đọc dữ liệu raw theo từng ảnh từ `outputs/raw_csv/` (hoặc per_seed_results trong telemetry JSON):
      1. `stage1_multiseed_per_image.csv`: Two-Tier Statistics (Across-Seed Stability + Within-Seed
         Wilcoxon Signed-Rank + Rank-Biserial r_rb + Bootstrap 95% CI + Holm-Bonferroni + ICC(2,1)).
      2. `causal_surgery_per_image.csv`: Repeated-Measures 2x2 ANOVA + Holm-adjusted pairwise contrasts.
      3. `latency_profiler_raw.csv`: Paired TOST Timing Invariance (±1.0ms & ±5% baseline).
  - Xuất báo cáo JSON chuẩn kiểm toán tại `outputs/summary_json/nonparametric_statistics_summary.json`.
"""

import argparse
import csv
import datetime
import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    OUTPUTS_DIR,
    TELEMETRY_SCHEMA_VERSION,
)
from paper_2_phantom_fabrication.utils.io_helpers import compute_sha256_file, save_json
from paper_2_phantom_fabrication.utils.stats import (
    compute_paired_tost_equivalence,
    evaluate_multiseed_statistical_evidence,
    holm_bonferroni_adjust,
    paired_bootstrap_wilcoxon,
    repeated_measures_2x2_anova,
)


def _load_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _analyze_stage1_raw_csv(csv_path: Path, n_boot: int = DEFAULT_BOOTSTRAP_REPLICATES) -> Optional[Dict[str, Any]]:
    rows = _load_csv_rows(csv_path)
    if not rows:
        return None

    # Gom theo (condition, seed) -> list metric (đã sắp xếp theo image_id để ghép cặp chặt)
    grouped: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cond = r.get("condition", "")
        if not cond:
            continue
        seed = int(r["seed"])
        grouped[cond][seed].append({
            "image_id": int(r["image_id"]),
            "phantoms": float(r["phantoms"]),
            "active_detections": float(r.get("active_detections", 0.0)),
            "displacement_rate": float(r.get("displacement_rate", 0.0)),
        })

    if "Clean" not in grouped:
        return None

    def _aligned_by_seed(cond: str, metric: str) -> Dict[int, List[float]]:
        out: Dict[int, List[float]] = {}
        for seed, items in sorted(grouped[cond].items()):
            sorted_items = sorted(items, key=lambda x: x["image_id"])
            out[seed] = [float(x[metric]) for x in sorted_items]
        return out

    clean_ph = _aligned_by_seed("Clean", "phantoms")
    analyses: Dict[str, Any] = {}
    raw_pvals: List[float] = []
    pval_keys: List[str] = []

    for atk in sorted(k for k in grouped.keys() if k != "Clean"):
        atk_ph = _aligned_by_seed(atk, "phantoms")
        common_seeds = sorted(set(clean_ph.keys()) & set(atk_ph.keys()))
        if not common_seeds:
            continue
        ref_map = {s: clean_ph[s] for s in common_seeds}
        cmp_map = {s: atk_ph[s] for s in common_seeds}
        scalar_means = {s: float(np.mean(cmp_map[s])) for s in common_seeds}

        ev = evaluate_multiseed_statistical_evidence(
            baseline_per_image_by_seed=ref_map,
            comparison_per_image_by_seed=cmp_map,
            seed_scalar_summary=scalar_means,
            n_boot=n_boot,
            seed=42,
        )
        key = f"{atk}_vs_Clean_phantoms"
        analyses[key] = ev
        p_pooled = ev["tier2_pooled_image_paired"].get("wilcoxon_p_value")
        if p_pooled is not None:
            raw_pvals.append(float(p_pooled))
            pval_keys.append(key)

    # Đối chứng EQF vs Untargeted_PGD displacement
    if "EQF" in grouped and "Untargeted_PGD" in grouped:
        u_disp = _aligned_by_seed("Untargeted_PGD", "displacement_rate")
        e_disp = _aligned_by_seed("EQF", "displacement_rate")
        common_seeds = sorted(set(u_disp.keys()) & set(e_disp.keys()))
        if common_seeds:
            ref_map = {s: u_disp[s] for s in common_seeds}
            cmp_map = {s: e_disp[s] for s in common_seeds}
            scalar_means = {s: float(np.mean(cmp_map[s])) for s in common_seeds}
            ev = evaluate_multiseed_statistical_evidence(
                baseline_per_image_by_seed=ref_map,
                comparison_per_image_by_seed=cmp_map,
                seed_scalar_summary=scalar_means,
                n_boot=n_boot,
                seed=100,
            )
            key = "EQF_vs_Untargeted_displacement"
            analyses[key] = ev
            p_pooled = ev["tier2_pooled_image_paired"].get("wilcoxon_p_value")
            if p_pooled is not None:
                raw_pvals.append(float(p_pooled))
                pval_keys.append(key)

    if raw_pvals:
        holm_p = holm_bonferroni_adjust(raw_pvals)
        for k, hp in zip(pval_keys, holm_p):
            analyses[k]["tier2_pooled_image_paired"]["holm_p_value"] = float(hp)

    return {
        "source_csv": str(csv_path),
        "source_csv_sha256": compute_sha256_file(csv_path),
        "comparisons": analyses,
    }


def _analyze_causal_csv(csv_path: Path, n_boot: int = DEFAULT_BOOTSTRAP_REPLICATES) -> Optional[Dict[str, Any]]:
    rows = _load_csv_rows(csv_path)
    if not rows:
        return None

    by_attack: Dict[str, Dict[str, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        atk = r.get("attack", "")
        arm = r.get("arm", "")
        if not atk or not arm:
            continue
        by_attack[atk][arm][int(r["image_id"])] = float(r["phantoms"])

    out: Dict[str, Any] = {}
    for atk, arm_map in sorted(by_attack.items()):
        required_arms = ("clean", "memory_only", "query_only", "attack")
        if not all(a in arm_map for a in required_arms):
            continue
        common_ids = sorted(
            set(arm_map["clean"].keys())
            & set(arm_map["memory_only"].keys())
            & set(arm_map["query_only"].keys())
            & set(arm_map["attack"].keys())
        )
        if len(common_ids) < 2:
            continue
        y00 = [arm_map["clean"][i] for i in common_ids]
        y10 = [arm_map["memory_only"][i] for i in common_ids]
        y01 = [arm_map["query_only"][i] for i in common_ids]
        y11 = [arm_map["attack"][i] for i in common_ids]

        anova = repeated_measures_2x2_anova(y00, y11, y10, y01, n_boot=n_boot, seed=42)
        c_atk_vs_clean = paired_bootstrap_wilcoxon(y00, y11, n_boot=n_boot, seed=43)
        c_mem_vs_clean = paired_bootstrap_wilcoxon(y00, y10, n_boot=n_boot, seed=44)
        c_qry_vs_clean = paired_bootstrap_wilcoxon(y00, y01, n_boot=n_boot, seed=45)
        holm_p = holm_bonferroni_adjust([
            c_atk_vs_clean["wilcoxon_p_value"],
            c_mem_vs_clean["wilcoxon_p_value"],
            c_qry_vs_clean["wilcoxon_p_value"],
        ])
        c_atk_vs_clean["holm_p_value"] = float(holm_p[0])
        c_mem_vs_clean["holm_p_value"] = float(holm_p[1])
        c_qry_vs_clean["holm_p_value"] = float(holm_p[2])

        out[atk] = {
            "n_images": len(common_ids),
            "repeated_measures_2x2_anova": anova,
            "paired_contrasts": {
                "attack_vs_clean": c_atk_vs_clean,
                "memory_only_vs_clean": c_mem_vs_clean,
                "query_only_vs_clean": c_qry_vs_clean,
            },
        }

    return {
        "source_csv": str(csv_path),
        "source_csv_sha256": compute_sha256_file(csv_path),
        "by_attack": out,
    }


def _analyze_latency_csv(csv_path: Path) -> Optional[Dict[str, Any]]:
    rows = _load_csv_rows(csv_path)
    if len(rows) < 2:
        return None
    clean_ms = [float(r["clean_forward_ms"]) for r in rows]
    eqf_ms = [float(r["eqf_forward_ms"]) for r in rows]
    dqf_ms = [float(r["dqf_forward_ms"]) for r in rows]
    bound_5pct = max(0.05 * float(np.mean(clean_ms)), 0.1)

    return {
        "source_csv": str(csv_path),
        "source_csv_sha256": compute_sha256_file(csv_path),
        "n_samples": len(rows),
        "tost_eqf_vs_clean_1ms": compute_paired_tost_equivalence(eqf_ms, clean_ms, bound=1.0),
        "tost_dqf_vs_clean_1ms": compute_paired_tost_equivalence(dqf_ms, clean_ms, bound=1.0),
        "tost_eqf_vs_clean_5pct": compute_paired_tost_equivalence(eqf_ms, clean_ms, bound=bound_5pct),
        "tost_dqf_vs_clean_5pct": compute_paired_tost_equivalence(dqf_ms, clean_ms, bound=bound_5pct),
    }


def _fallback_from_telemetry_json(telemetry_path: Path, n_boot: int) -> Optional[Dict[str, Any]]:
    """Nếu chưa có raw CSV (ví dụ trên telemetry legacy), tính lại từ per_seed_results trong JSON."""
    if not telemetry_path.exists():
        return None
    with telemetry_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    t1 = data.get("table1_benchmarks", data.get("stage1_benchmark", {}))
    per_seed = t1.get("per_seed_results", [])
    if not per_seed:
        return None

    u_disp_map: Dict[int, List[float]] = {}
    e_disp_map: Dict[int, List[float]] = {}
    for s_rec in per_seed:
        seed = int(s_rec.get("seed", 0))
        rt = s_rec.get("rtdetr_metrics", {})
        u_raw = rt.get("Untargeted_PGD", {}).get("displacement_rates_raw")
        e_raw = rt.get("EQF", {}).get("displacement_rates_raw")
        if u_raw and e_raw:
            u_disp_map[seed] = [float(x) for x in u_raw]
            e_disp_map[seed] = [float(x) for x in e_raw]

    if not u_disp_map:
        return None

    common_seeds = sorted(set(u_disp_map.keys()) & set(e_disp_map.keys()))
    scalar_means = {s: float(np.mean(e_disp_map[s])) for s in common_seeds}
    ev = evaluate_multiseed_statistical_evidence(
        baseline_per_image_by_seed={s: u_disp_map[s] for s in common_seeds},
        comparison_per_image_by_seed={s: e_disp_map[s] for s in common_seeds},
        seed_scalar_summary=scalar_means,
        n_boot=n_boot,
        seed=42,
    )
    return {
        "source_json": str(telemetry_path),
        "source_json_sha256": compute_sha256_file(telemetry_path),
        "comparisons": {"EQF_vs_Untargeted_displacement": ev},
    }


def compute_all_nonparametric_statistics(
    outputs_dir: Path,
    n_boot: int = DEFAULT_BOOTSTRAP_REPLICATES,
) -> Dict[str, Any]:
    """Tính toàn bộ thống kê phi tham số 2 tầng và lưu vào outputs/summary_json/."""
    out_dir = Path(outputs_dir).resolve()
    raw_dir = out_dir / "raw_csv"
    summary_dir = out_dir / "summary_json"
    summary_dir.mkdir(parents=True, exist_ok=True)

    stage1_stats = _analyze_stage1_raw_csv(raw_dir / "stage1_multiseed_per_image.csv", n_boot=n_boot)
    if stage1_stats is None:
        stage1_stats = _fallback_from_telemetry_json(out_dir / "paper2_complete_telemetry.json", n_boot=n_boot)

    causal_stats = _analyze_causal_csv(raw_dir / "causal_surgery_per_image.csv", n_boot=n_boot)
    latency_stats = _analyze_latency_csv(raw_dir / "latency_profiler_raw.csv")

    report = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "bootstrap_replicates": int(n_boot),
        "statistical_protocol": (
            "Two-Tier Statistics (Paper 1 & Paper 2): Tier 1 across-seed descriptive stability "
            "(Mean, Sample SD ddof=1, Min, Max, Range, CV%) + Tier 2 within-seed per-image paired "
            "Wilcoxon signed-rank, rank-biserial r_rb, percentile bootstrap 95% CI, Holm-Bonferroni, "
            "ICC(2,1), Repeated-Measures 2x2 ANOVA, and Paired TOST equivalence."
        ),
        "stage1_multiseed_nonparametric": stage1_stats,
        "causal_surgery_nonparametric": causal_stats,
        "latency_tost_equivalence": latency_stats,
    }

    out_path = summary_dir / "nonparametric_statistics_summary.json"
    save_json(report, out_path)
    print(f"[NONPARAMETRIC STATS] Đã lưu báo cáo thống kê 2 tầng tại: {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Paper 2 Two-Tier Nonparametric Statistics")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR), help="Thư mục outputs")
    parser.add_argument("--n_boot", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES, help="Số lần lấy mẫu bootstrap")
    args = parser.parse_args()
    compute_all_nonparametric_statistics(Path(args.output_dir), n_boot=args.n_boot)


if __name__ == "__main__":
    main()
