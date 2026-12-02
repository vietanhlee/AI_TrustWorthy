# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.tools.run_multimodel_benchmark
Mục đích: Trình chạy đa kiến trúc 1 lệnh (chuẩn Paper 1 `run_multimodel_benchmark.py`):
  - Hỗ trợ chạy tuần tự nhiều kiến trúc RT-DETR (`--models r18,r50,rtdetrv2_r18`).
  - Tự động tách thư mục đầu ra `outputs/<model_tag>/` tránh ghi đè chéo.
  - Tổng hợp kết quả so sánh đa kiến trúc vào `outputs/multimodel_comparison_summary.json`
    và `outputs/tables/table_multimodel_comparison.md`.
"""

import argparse
import datetime
import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import (
    COCO_ANN_FILE,
    COCO_VAL_DIR,
    OUTPUTS_DIR,
    PAPER2_DIR,
    get_model_tag,
    resolve_model_name,
)
from paper_2_phantom_fabrication.utils.io_helpers import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 2 Multi-Model Architecture Benchmark Runner")
    parser.add_argument("--models", type=str, default="r18,r50", help="Danh sách kiến trúc RT-DETR (vd: r18,r50,rtdetrv2_r18)")
    parser.add_argument("--folder_image", type=str, default=str(COCO_VAL_DIR), help="Thư mục ảnh COCO")
    parser.add_argument("--annotations", type=str, default=str(COCO_ANN_FILE) if Path(COCO_ANN_FILE).exists() else "", help="File annotations JSON")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR), help="Thư mục gốc lưu kết quả")
    parser.add_argument("--max_samples", type=int, default=300, help="Số ảnh mỗi seed")
    parser.add_argument("--seeds", type=str, default="42,123,456", help="Danh sách seeds")
    parser.add_argument("--tasks", type=str, default="1,4,5,6,8", help="Các task chạy cho mỗi kiến trúc")
    parser.add_argument("--batch_size", type=int, default=0, help="Batch size (0=auto)")
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị")
    parser.add_argument("--skip_cache_gen", action="store_true", default=True, help="Mặc định On-The-Fly để tiết kiệm đĩa khi chạy đa mô hình")
    parser.add_argument("--random_start", action="store_true", default=False, help="Bật PGD random start")
    parser.add_argument("--pgd_steps", type=int, default=15, help="Số bước lặp PGD")
    parser.add_argument("--sampling_mode", type=str, default="sequential", choices=["sequential", "random"])
    parser.add_argument("--yolo_model", type=str, default="", help="Checkpoint YOLOv8 tùy chỉnh")
    parser.add_argument("--yolo_nms_free_model", type=str, default="", help="Checkpoint YOLOv10 tùy chọn")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    base_out = Path(args.output_dir).resolve()
    base_out.mkdir(parents=True, exist_ok=True)
    orchestrator = PAPER2_DIR / "run_all_experiments.py"

    comparison_records: Dict[str, Any] = {}

    for m in models:
        resolved = resolve_model_name(m)
        m_tag = get_model_tag(resolved)
        model_out = base_out / f"model_{m_tag}"
        model_out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, str(orchestrator),
            "--model", resolved,
            "--folder_image", str(args.folder_image),
            "--output_dir", str(model_out),
            "--max_samples", str(args.max_samples),
            "--seeds", str(args.seeds),
            "--tasks", str(args.tasks),
            "--device", str(args.device),
            "--pgd_steps", str(args.pgd_steps),
            "--sampling_mode", str(args.sampling_mode),
            "--skip_paper_compile",
        ]
        if args.annotations:
            cmd.extend(["--annotations", str(args.annotations)])
        if args.yolo_model:
            cmd.extend(["--yolo_model", str(args.yolo_model)])
        if args.yolo_nms_free_model:
            cmd.extend(["--yolo_nms_free_model", str(args.yolo_nms_free_model)])
        if args.batch_size > 0:
            cmd.extend(["--batch_size", str(args.batch_size)])
        if args.skip_cache_gen:
            cmd.append("--skip_cache_gen")
        if args.random_start:
            cmd.append("--random_start")

        print("=" * 80)
        print(f" [MULTI-MODEL] ĐANG CHẠY KIẾN TRÚC: {resolved} ({m_tag})")
        print(f" Lệnh: {' '.join(cmd)}")
        print("=" * 80)

        res = subprocess.run(cmd, cwd=str(WORKSPACE_DIR), check=False)
        t1_json = model_out / "summary_json" / "table1_multiseed_benchmark.json"
        if not t1_json.exists():
            t1_json = model_out / "stage1_benchmark_telemetry.json"

        rec: Dict[str, Any] = {
            "model_name": resolved,
            "model_tag": m_tag,
            "output_dir": str(model_out),
            "return_code": int(res.returncode),
        }
        if t1_json.exists():
            with t1_json.open("r", encoding="utf-8") as f:
                t1 = json.load(f)
            rt = t1.get("rtdetr_aggregated", {})
            rec["clean_map50"] = rt.get("Clean", {}).get("map50_mean")
            rec["eqf_map50"] = rt.get("EQF", {}).get("map50_mean")
            rec["eqf_phantoms"] = rt.get("EQF", {}).get("phantoms_mean")
            rec["eqf_asr"] = rt.get("EQF", {}).get("asr_mean")
            rec["dqf_phantoms"] = rt.get("DQF", {}).get("phantoms_mean")
            rec["dqf_asr"] = rt.get("DQF", {}).get("asr_mean")
        comparison_records[m_tag] = rec

    summary = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "models": models,
        "max_samples": args.max_samples,
        "seeds": args.seeds,
        "results": comparison_records,
    }
    save_json(summary, base_out / "multimodel_comparison_summary.json")

    # Xuất bảng Markdown tổng hợp nhanh
    md_lines = [
        "# Paper 2 Multi-Model Architecture Comparison",
        "",
        "| Model | Clean mAP@50 (%) | EQF mAP@50 (%) | EQF ASR (%) | EQF Phantoms/Img | DQF ASR (%) | DQF Phantoms/Img |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for tag, r in comparison_records.items():
        def _f(v: Any) -> str:
            return f"{float(v):.2f}" if isinstance(v, (int, float)) else "--"
        md_lines.append(
            f"| {r['model_name']} | {_f(r.get('clean_map50'))} | {_f(r.get('eqf_map50'))} | "
            f"{_f(r.get('eqf_asr'))} | {_f(r.get('eqf_phantoms'))} | {_f(r.get('dqf_asr'))} | {_f(r.get('dqf_phantoms'))} |"
        )
    tables_dir = base_out / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "table_multimodel_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[HOÀN TẤT MULTI-MODEL] Tổng hợp lưu tại: {base_out / 'multimodel_comparison_summary.json'}")


if __name__ == "__main__":
    main()
