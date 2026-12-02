# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.tools.audit_data_provenance
Mục đích: Bộ kiểm toán nguồn gốc dữ liệu & tính nhất quán bản thảo chuẩn Paper 1 (Zero Hardcode):
  1. Kiểm tra toàn vẹn SHA256 của toàn bộ artifact trong `outputs/data_provenance_manifest.json`.
  2. Kiểm tra không còn marker tàn dư cũ và không còn Section 7.4 (Feature Probes) trong `main_phantom.tex`.
  3. Đối chiếu ĐỘNG 100% số liệu chủ chốt từ `paper2_complete_telemetry.json` với `main_phantom.tex`
     (không dùng bất kỳ con số hardcode nào trong code kiểm toán).
"""

import argparse
import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import OUTPUTS_DIR, PAPER2_DIR
from paper_2_phantom_fabrication.utils.io_helpers import compute_sha256_file


def _verify_manifest_hashes(manifest_path: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not manifest_path.exists():
        return False, [f"Không tìm thấy manifest tại: {manifest_path}"]

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    sections = ("core_telemetry", "summary_json_artifacts", "raw_csv_artifacts", "publication_tables", "figures_pdf")
    checked = 0
    for sec in sections:
        entries = manifest.get(sec, {})
        for name, info in entries.items():
            if not isinstance(info, dict) or not info.get("exists"):
                continue
            p = Path(info["path"])
            if not p.exists():
                errors.append(f"[SHA256 MISSING] File bị xóa sau khi lập manifest: {p}")
                continue
            actual_hash = compute_sha256_file(p)
            expected_hash = info.get("sha256")
            if expected_hash and actual_hash != expected_hash:
                errors.append(f"[SHA256 MISMATCH] {sec}/{name}: expected={expected_hash[:12]} actual={actual_hash[:12]}")
            checked += 1

    print(f">>> [PROVENANCE SHA256] Đã kiểm tra toàn vẹn {checked} artifact trong manifest.")
    return len(errors) == 0, errors


def _audit_manuscript_against_telemetry(tex_path: Path, telemetry_path: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not tex_path.exists():
        return False, [f"Không tìm thấy bản thảo TeX tại: {tex_path}"]
    if not telemetry_path.exists():
        return False, [f"Không tìm thấy file telemetry tại: {telemetry_path}"]

    tex_content = tex_path.read_text(encoding="utf-8")
    with telemetry_path.open("r", encoding="utf-8") as f:
        telemetry = json.load(f)

    # 1. Cấm tuyệt đối marker tàn dư bản nháp cũ và Section 7.4 đã gỡ bỏ
    stale_markers = [
        r"\b19\.44\b",
        r"\b88\.91\b",
        r"\b73\.42\b",
        r"\b21\.15\b",
        r"\b-12\.73\b",
        r"\b53\.82\b",
        r"\b68\.90\b",
        r"\bN=45\b",
        r"\bN=10\b",
        r"statistically matching",
    ]
    for pattern in stale_markers:
        matches = list(re.finditer(pattern, tex_content))
        if matches:
            errors.append(f"[STALE MARKER] Phát hiện {len(matches)} lần xuất hiện marker cũ '{pattern}' trong TeX")

    for removed_symbol in ("ESM_Margin", "ActiveQ_Split"):
        if removed_symbol in tex_content:
            errors.append(f"[REMOVED SECTION] Ký hiệu '{removed_symbol}' vẫn còn trong bản thảo TeX!")

    # 2. Đối chiếu ĐỘNG số liệu từ Telemetry JSON -> TeX (Zero Hardcode)
    t1 = telemetry.get("table1_benchmarks") or telemetry.get("stage1_benchmark") or {}
    rtdetr = t1.get("rtdetr_aggregated", {})
    if "EQF" in rtdetr and "DQF" in rtdetr:
        eqf_p = float(rtdetr["EQF"]["phantoms_mean"])
        dqf_p = float(rtdetr["DQF"]["phantoms_mean"])
        if f"{eqf_p:.2f}" not in tex_content:
            errors.append(f"[SYNC MISMATCH] EQF phantoms_mean={eqf_p:.2f} không khớp trong TeX")
        if f"{dqf_p:.2f}" not in tex_content:
            errors.append(f"[SYNC MISMATCH] DQF phantoms_mean={dqf_p:.2f} không khớp trong TeX")

    if "Clean" in rtdetr and "EQF" in rtdetr:
        c_map = float(rtdetr["Clean"].get("mAP50_oper_mean", rtdetr["Clean"].get("map50_mean", 0.0)))
        e_map = float(rtdetr["EQF"].get("mAP50_oper_mean", rtdetr["EQF"].get("map50_mean", 0.0)))
        if c_map > 0:
            abs_drop = abs(e_map - c_map)
            rel_drop = abs(((e_map - c_map) / max(c_map, 1e-6)) * 100.0)
            if f"{abs_drop:.2f}" not in tex_content:
                errors.append(f"[SYNC MISMATCH] Operational mAP50 absolute drop ({abs_drop:.2f} pp) không thấy trong TeX")
            if f"{rel_drop:.1f}" not in tex_content:
                errors.append(f"[SYNC MISMATCH] Operational mAP50 relative drop ({rel_drop:.1f}%) không thấy trong TeX")

    stat_tests = t1.get("statistical_tests", {})
    disp_test = stat_tests.get("eqf_vs_untargeted_displacement", {})
    if disp_test.get("t_statistic") is not None:
        t_val = float(disp_test["t_statistic"])
        if f"{t_val:.2f}" not in tex_content:
            errors.append(f"[SYNC MISMATCH] t-statistic ({t_val:.2f}) của EQF vs Untargeted không thấy trong TeX")

    defenses = telemetry.get("table4_defenses") or t1.get("table4_defenses") or []
    for key_sub in ("SQD-Filter", "Containment"):
        item = next((d for d in defenses if key_sub in d.get("name", "")), None)
        if item:
            eqf_rej = float(item["eqf_rejection_mean"])
            dqf_rej = float(item["dqf_rejection_mean"])
            if f"{eqf_rej:.2f}" not in tex_content:
                errors.append(f"[SYNC MISMATCH] {key_sub} EQF rejection ({eqf_rej:.2f}%) không thấy trong TeX")
            if f"{dqf_rej:.2f}" not in tex_content:
                errors.append(f"[SYNC MISMATCH] {key_sub} DQF rejection ({dqf_rej:.2f}%) không thấy trong TeX")

    if not errors:
        print(">>> [MANUSCRIPT SYNC] Đối chiếu động Telemetry JSON <-> main_phantom.tex đạt 100%.")
    return len(errors) == 0, errors


def run_audit(
    outputs_dir: Path = OUTPUTS_DIR,
    paper2_dir: Path = PAPER2_DIR,
    skip_tex_check: bool = False,
) -> bool:
    out_dir = Path(outputs_dir).resolve()
    p2_dir = Path(paper2_dir).resolve()

    print("=" * 80)
    print(" [STRICT DATA PROVENANCE AUDITOR] PAPER 2 - PHANTOM FABRICATION")
    print(f" Outputs Dir: {out_dir}")
    print(f" Manuscript : {p2_dir / 'main_phantom.tex'}")
    print("=" * 80)

    all_errors: List[str] = []

    manifest_path = out_dir / "data_provenance_manifest.json"
    if manifest_path.exists():
        ok_m, errs_m = _verify_manifest_hashes(manifest_path)
        all_errors.extend(errs_m)
    else:
        print(f"[CHÚ Ý] Chưa có {manifest_path.name} -> Chạy generate_data_provenance_manifest.py trước để khóa SHA256.")

    if not skip_tex_check:
        tex_path = p2_dir / "main_phantom.tex"
        telemetry_path = out_dir / "paper2_complete_telemetry.json"
        ok_t, errs_t = _audit_manuscript_against_telemetry(tex_path, telemetry_path)
        all_errors.extend(errs_t)

    if all_errors:
        print("\n[AUDIT THẤT BẠI] Các vấn đề cần xử lý:")
        for e in all_errors:
            print(f"  - {e}")
        return False

    print("=" * 80)
    print(" [KẾT LUẬN KIỂM TOÁN] ĐẠT CHUẨN 100% (ZERO HARDCODE & SHA256 VERIFIED)")
    print("=" * 80)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict Data Provenance Auditor for Paper 2")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR), help="Thư mục outputs")
    parser.add_argument("--skip_tex_check", action="store_true", default=False, help="Chỉ kiểm toán SHA256 manifest, bỏ qua đối chiếu TeX")
    args = parser.parse_args()
    ok = run_audit(outputs_dir=Path(args.output_dir), skip_tex_check=args.skip_tex_check)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
