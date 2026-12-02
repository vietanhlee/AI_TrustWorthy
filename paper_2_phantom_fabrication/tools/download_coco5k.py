# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.tools.download_coco5k
Mục đích: Tự động tải và giải nén bộ dữ liệu COCO val2017 (5,000 ảnh + instances_val2017.json)
theo đúng chuẩn của Paper 1 phục vụ chạy thực nghiệm trên Google Colab / Linux Server.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def download_coco_val2017(target_dir: Path) -> Path:
    root = Path(target_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    val_dir = root / "val2017"
    ann_file = root / "annotations" / "instances_val2017.json"

    n_existing = len(list(val_dir.glob("*.jpg"))) if val_dir.exists() else 0
    if n_existing < 5000:
        print(f"[COCO5K] Đang tải val2017.zip vào {root} (hiện có {n_existing}/5000 ảnh)...", flush=True)
        cmd = (
            f"cd \"{root}\" && curl -fSL -O http://images.cocodataset.org/zips/val2017.zip "
            f"&& unzip -q -o val2017.zip && rm -f val2017.zip"
        )
        res = subprocess.run(cmd, shell=True)
        if res.returncode != 0:
            raise RuntimeError("Không thể tải hoặc giải nén COCO val2017.zip!")
    else:
        print(f"[COCO5K] Đã sẵn có {n_existing} ảnh tại {val_dir}.", flush=True)

    if not ann_file.exists():
        print(f"[COCO5K] Đang tải annotations_trainval2017.zip vào {root}...", flush=True)
        cmd = (
            f"cd \"{root}\" && curl -fSL -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip "
            f"&& unzip -q -o annotations_trainval2017.zip && rm -f annotations_trainval2017.zip"
        )
        res = subprocess.run(cmd, shell=True)
        if res.returncode != 0:
            raise RuntimeError("Không thể tải hoặc giải nén annotations_trainval2017.zip!")
    else:
        print(f"[COCO5K] Đã sẵn có annotations tại {ann_file}.", flush=True)

    final_n = len(list(val_dir.glob("*.jpg")))
    print(f"[COCO5K OK] Sẵn sàng {final_n} ảnh COCO val2017 + {ann_file}", flush=True)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Download COCO val2017 dataset (5,000 images)")
    parser.add_argument("--dest", type=str, default="/content/coco5k", help="Thư mục đích lưu coco5k")
    args = parser.parse_args()
    download_coco_val2017(Path(args.dest))


if __name__ == "__main__":
    main()
