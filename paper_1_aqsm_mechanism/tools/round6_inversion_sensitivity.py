"""
Phân tích độ nhạy ngưỡng nghịch đảo thứ hạng và đối chiếu proxy Cosine Drift (Round 6).
Chạy hoàn toàn trên CPU từ dữ liệu JSON đã lưu ở local (outputs/summary_json_r18 và r50),
xuất artifact JSON chính thức vào outputs/summary_json/round6_inversion_sensitivity.json.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


# Đường dẫn gốc thư mục outputs của Paper 1
OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUT_JSON_PATH = OUTPUTS_DIR / "summary_json" / "round6_inversion_sensitivity.json"

# Ánh xạ key mức nhiễu epsilon giữa matched_budget_sweep.json và round4_upgrades_*.json
EPS_KEY_PAIRS: List[Tuple[str, str]] = [
    ("eps_0.5", "0.5/255"),
    ("eps_1", "1/255"),
    ("eps_2", "2/255"),
    ("eps_4", "4/255"),
    ("eps_8", "8/255"),
    ("eps_16", "16/255"),
]

# Các ngưỡng lề (percentage points) để kiểm định độ nhạy
THRESHOLDS_PP: List[float] = [0.0, 1.0, 2.0, 5.0]

# Tập 5 tấn công công bố / khớp mục tiêu (loại AQSM và các control)
PUBLISHED_OBJMATCH_5: List[str] = [
    "tog_vanishing",
    "dag_mislabel",
    "enc_attn",
    "enc_tog_vanishing",
    "taskpgd",
]


def load_active_11_families(model_subdir: str, r4_filename: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Đọc và hợp nhất 11 họ nhiễu hoạt động (bỏ box_misalign null control) từ 2 file JSON."""
    sub_dir = OUTPUTS_DIR / model_subdir
    mb_data = json.loads((sub_dir / "matched_budget_sweep.json").read_text(encoding="utf-8"))
    r4_data = json.loads((sub_dir / r4_filename).read_text(encoding="utf-8"))

    families: Dict[str, Dict[str, Dict[str, float]]] = {}

    for fam_key, fam_dict in mb_data["sweep_results"].items():
        if fam_key == "box_misalign":
            continue
        families[fam_key] = {}
        for ek_mb, _ in EPS_KEY_PAIRS:
            row = fam_dict[ek_mb]
            families[fam_key][ek_mb] = {
                "mAP@50": float(row["mAP@50"]),
                "turnover_pp": float(row["unweighted_turnover_pct"]),
                "cosine_drift_pct": (1.0 - float(row["post_encoder_cosine"])) * 100.0,
            }

    for fam_key, fam_dict in r4_data["published_and_objective_matched_sweep_t20"].items():
        families[fam_key] = {}
        for ek_mb, ek_r4 in EPS_KEY_PAIRS:
            row = fam_dict[ek_r4] if ek_r4 in fam_dict else fam_dict[ek_mb]
            families[fam_key][ek_mb] = {
                "mAP@50": float(row["mAP@50"]),
                "turnover_pp": float(row["unweighted_turnover_pct"]),
                "cosine_drift_pct": (1.0 - float(row["post_encoder_cosine"])) * 100.0,
            }

    return families


def count_inversions(
    families: Dict[str, Dict[str, Dict[str, float]]],
    group: List[str],
    metric_key: str,
    threshold_pp: float,
) -> Dict[str, Any]:
    """Đếm số cặp nghịch đảo cùng mức epsilon ở ngưỡng threshold_pp (trên cả mAP@50 và proxy)."""
    pairs = list(itertools.combinations(group, 2))
    eps_list = [ek_mb for ek_mb, _ in EPS_KEY_PAIRS]
    total = len(pairs) * len(eps_list)
    inv_count = 0

    for ek in eps_list:
        for fam_a, fam_b in pairs:
            ma = families[fam_a][ek]["mAP@50"]
            mb = families[fam_b][ek]["mAP@50"]
            va = families[fam_a][ek][metric_key]
            vb = families[fam_b][ek][metric_key]
            # Nghịch đảo khi một tấn công làm giảm mAP mạnh hơn ít nhất threshold_pp
            # nhưng lại có giá trị proxy thấp hơn ít nhất threshold_pp.
            if (ma < mb - threshold_pp and va < vb - threshold_pp) or (
                mb < ma - threshold_pp and vb < va - threshold_pp
            ):
                inv_count += 1

    return {
        "inversions": inv_count,
        "total_pairs": total,
        "rate_pct": round(100.0 * inv_count / total, 2) if total > 0 else 0.0,
    }


def evaluate_model(model_subdir: str, r4_filename: str) -> Dict[str, Any]:
    """Chạy đầy đủ bảng độ nhạy ngưỡng cho 3 tập họ và 3 cặp tiêu biểu."""
    families = load_active_11_families(model_subdir, r4_filename)
    all_11 = sorted(families.keys())
    attack_only_9 = [f for f in all_11 if f not in ("gaussian_noise", "mem_reg_aqsm")]

    cohorts = {
        "all_11_families_330_pairs": all_11,
        "attack_only_9_families_216_pairs": attack_only_9,
        "published_objmatch_5_families_60_pairs": PUBLISHED_OBJMATCH_5,
    }

    result: Dict[str, Any] = {"cohorts": {}, "key_pairs": {}}

    for cohort_name, grp in cohorts.items():
        result["cohorts"][cohort_name] = {}
        for metric_label, metric_key in [
            ("top300_turnover_pp", "turnover_pp"),
            ("post_encoder_cosine_drift_pct", "cosine_drift_pct"),
        ]:
            result["cohorts"][cohort_name][metric_label] = {
                f"margin_{thr:.1f}pp": count_inversions(families, grp, metric_key, thr)
                for thr in THRESHOLDS_PP
            }

    key_pair_specs = {
        "tog_vs_dag": ["tog_vanishing", "dag_mislabel"],
        "enc_bce_vs_tog": ["enc_tog_vanishing", "tog_vanishing"],
        "enc_bce_vs_dag": ["enc_tog_vanishing", "dag_mislabel"],
        "enc_bce_vs_e2e_pgd": ["enc_tog_vanishing", "taskpgd"],
    }
    for pair_name, pair_fams in key_pair_specs.items():
        result["key_pairs"][pair_name] = {
            f"margin_{thr:.1f}pp": count_inversions(families, pair_fams, "turnover_pp", thr)
            for thr in THRESHOLDS_PP
        }

    return result


def main() -> None:
    """Thực thi phân tích cho cả RT-DETR-R18VD và RT-DETR-R50VD và lưu JSON."""
    payload = {
        "description": (
            "Round 6 threshold-sensitivity and baseline-proxy (post-encoder cosine drift) "
            "inversion audit across 330 all-11, 216 attack-only (excluding Gaussian & Mem-Reg), "
            "and 60 published/objective-matched pairs (N=500, T=20)."
        ),
        "r18vd": evaluate_model("summary_json_r18", "round4_upgrades_r18.json"),
        "r50vd": evaluate_model("summary_json_r50", "round4_upgrades_r50.json"),
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Round 6 sensitivity artifact: {OUT_JSON_PATH}")

    for mk in ("r18vd", "r50vd"):
        print(f"=== {mk.upper()} ===")
        atk9 = payload[mk]["cohorts"]["attack_only_9_families_216_pairs"]
        t2_turn = atk9["top300_turnover_pp"]["margin_2.0pp"]
        t2_cos = atk9["post_encoder_cosine_drift_pct"]["margin_2.0pp"]
        print(
            f"  Atk-9 (216) @2pp: Turnover={t2_turn['inversions']}/216 ({t2_turn['rate_pct']}%) "
            f"vs CosineDrift={t2_cos['inversions']}/216 ({t2_cos['rate_pct']}%)"
        )
        for kp, kv in payload[mk]["key_pairs"].items():
            s = " | ".join(f"{t}:{kv[f'margin_{t:.1f}pp']['inversions']}/6" for t in THRESHOLDS_PP)
            print(f"  {kp:<20}: {s}")


if __name__ == "__main__":
    main()
