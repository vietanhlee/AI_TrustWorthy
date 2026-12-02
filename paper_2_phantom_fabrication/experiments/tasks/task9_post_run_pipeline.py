# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.tasks.task9_post_run_pipeline
Mục đích: CLI Task 9 - Tự động hóa toàn diện chuỗi hậu xử lý thực nghiệm khoa học Paper 2
(Thống kê phi tham số, Báo cáo Markdown, Macro LaTeX động, Bảng xuất bản, Data Provenance Manifest,
Kiểm toán nguồn gốc, Biên dịch PDF và Kiểm thử pytest).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import RESULTS_DIR, update_experiment_paths
from paper_2_phantom_fabrication.experiments.engines.post_run_engine import run_post_experiment_pipeline
from paper_2_phantom_fabrication.utils.cli import create_base_parser


def main() -> None:
    parser = create_base_parser("Post-Run Scientific Pipeline (Tables, Provenance, Report, Verify)", task_name="Task 9")
    parser.add_argument(
        "--telemetry_path",
        type=str,
        default="",
        help="Đường dẫn file JSON telemetry đầy đủ. Nếu trống, tự động tìm kiếm.",
    )
    parser.add_argument(
        "--skip_paper_compile",
        action="store_true",
        default=False,
        help="Bỏ qua biên dịch pdflatex (ví dụ khi chạy trên Kaggle/cloud không cài pdflatex).",
    )
    parser.add_argument(
        "--expected_pages",
        type=int,
        default=24,
        help="Số trang kỳ vọng của bản thảo PDF (mặc định: 24 trang).",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    update_experiment_paths(output_dir=out_dir)

    telemetry_file: Path
    if args.telemetry_path and Path(args.telemetry_path).exists():
        telemetry_file = Path(args.telemetry_path).resolve()
    else:
        candidates = [
            out_dir / "paper2_complete_telemetry.json",
            RESULTS_DIR / "paper2_complete_telemetry.json",
            out_dir / "stage1_benchmark_telemetry.json",
        ]
        found = next((c for c in candidates if c.exists()), None)
        telemetry_file = found if found is not None else (out_dir / "paper2_complete_telemetry.json")

    paper2_dir = Path(__file__).resolve().parent.parent.parent
    project_root = paper2_dir.parent
    submission_dir = project_root / "SUBMISSION_PDFS"

    success = run_post_experiment_pipeline(
        telemetry_path=telemetry_file,
        paper2_dir=paper2_dir,
        submission_dir=submission_dir,
        project_root=project_root,
        skip_compile=args.skip_paper_compile,
        expected_pages=args.expected_pages,
    )

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
