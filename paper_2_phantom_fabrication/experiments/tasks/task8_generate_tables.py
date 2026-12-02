# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.experiments.tasks.task8_generate_tables
Mục đích: CLI Task 8 (chuẩn Paper 1) - Tự động sinh toàn bộ bảng xuất bản LaTeX (.tex),
CSV (.csv) và Markdown (.md) vào `outputs/tables/` với cơ chế Strict Provenance (Zero Hardcode).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.experiments.config import update_experiment_paths
from paper_2_phantom_fabrication.tools.generate_publication_tables import generate_all_tables
from paper_2_phantom_fabrication.utils.cli import create_base_parser


def main() -> None:
    parser = create_base_parser("Generate Publication Tables (.tex, .csv, .md) - Zero Hardcode", task_name="Task 8")
    parser.add_argument(
        "--telemetry_path",
        type=str,
        default="",
        help="Đường dẫn file telemetry JSON (mặc định đọc tự động từ output_dir)",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    update_experiment_paths(output_dir=out_dir)

    print("=" * 80)
    print(" [TASK 8] XUẤT TOÀN BỘ BẢNG XUẤT BẢN KHOA HỌC (STRICT PROVENANCE)")
    print(f" Thư mục kết quả: {out_dir}")
    print("=" * 80)

    t_path = Path(args.telemetry_path).resolve() if args.telemetry_path else None
    summary = generate_all_tables(outputs_dir=out_dir, telemetry_path=t_path)
    print(f"\n[HOÀN TẤT TASK 8] Đã xuất {len(summary['generated_tables'])} bảng vào: {summary['tables_dir']}")


if __name__ == "__main__":
    main()
