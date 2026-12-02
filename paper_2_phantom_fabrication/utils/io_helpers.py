# -*- coding: utf-8 -*-
"""
Module: paper_2_phantom_fabrication.utils.io_helpers
Mục đích: Cung cấp các tiện ích xử lý vào/ra tệp tin (I/O Helpers) chuẩn hóa:
  - Lưu và nạp JSON nghiêm ngặt (tự động chuyển NaN/Inf sang null, tương thích NumPy/PyTorch/Path).
  - Ghi CSV chuẩn UTF-8 cho cả dạng rows lẫn list of dicts (per-image raw CSV).
  - Tính mã băm SHA256 xác thực nguồn gốc dữ liệu (Data Provenance).
  - Định dạng thời gian thực thi (format_duration).
"""

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch


def to_serializable(obj: Any) -> Any:
    """Chuyển đổi đệ quy NumPy, PyTorch, Path, bool và xử lý NaN/Inf sang kiểu Python thuần."""
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64, np.float16, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return to_serializable(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return to_serializable(obj.detach().cpu().tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(x) for x in obj]
    if isinstance(obj, set):
        return [to_serializable(x) for x in sorted(list(obj), key=str)]
    return obj


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> None:
    """Lưu dữ liệu ra file JSON chuẩn nghiêm ngặt (allow_nan=False), tự tạo thư mục cha."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    serializable_data = to_serializable(data)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(serializable_data, f, indent=indent, ensure_ascii=False, allow_nan=False)


def load_json(path: Union[str, Path]) -> Dict[str, Any]:
    """Nạp dữ liệu từ file JSON."""
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def write_csv_rows(path: Union[str, Path], header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """Ghi dữ liệu dạng bảng ra file CSV chuẩn UTF-8."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_dicts_to_csv(
    records: Sequence[Dict[str, Any]],
    path: Union[str, Path],
    fieldnames: Optional[Sequence[str]] = None,
) -> Path:
    """Ghi danh sách bản ghi dict (dữ liệu thô từng ảnh) ra file CSV chuẩn UTF-8."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        cols = list(fieldnames) if fieldnames else []
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if cols:
                writer.writerow(cols)
        return p

    if fieldnames is None:
        ordered_keys: List[str] = []
        seen = set()
        for rec in records:
            for k in rec.keys():
                if k not in seen:
                    seen.add(k)
                    ordered_keys.append(k)
        cols = ordered_keys
    else:
        cols = list(fieldnames)

    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            clean = {k: to_serializable(rec.get(k)) for k in cols}
            writer.writerow(clean)
    return p


def compute_sha256_file(path: Union[str, Path]) -> str:
    """Tính mã băm SHA256 của một tệp tin bất kỳ phục vụ kiểm toán nguồn gốc dữ liệu."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    digest = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def format_duration(seconds: float) -> str:
    """Định dạng thời gian tính bằng giây thành chuỗi thân thiện với người đọc."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        m = int(seconds // 60)
        s = seconds % 60
        return f"{m}m {s:.1f}s"
    else:
        h = int(seconds // 3600)
        rem = seconds % 3600
        m = int(rem // 60)
        s = rem % 60
        return f"{h}h {m}m {s:.0f}s"
