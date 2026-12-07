# -*- coding: utf-8 -*-
"""Tiện ích I/O nguyên tử, băm SHA-256 và chuẩn hóa JSON/CSV an toàn (Zero NaN)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Union

import numpy as np


def sanitize_for_json(obj: Any) -> Any:
    """Chuyển đổi đệ quy NumPy/Path/NaN sang kiểu nguyên thủy hợp lệ của JSON chuẩn."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(x) for x in obj]
    return obj


def save_json(data: Any, path: Union[str, Path]) -> Path:
    """Ghi tệp JSON nguyên tử (atomic write) không cho phép NaN/Inf."""
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(sanitize_for_json(data), f, indent=2, ensure_ascii=False, allow_nan=False)
    tmp_path.replace(target)
    return target


def load_json(path: Union[str, Path]) -> Any:
    """Đọc tệp JSON với thông báo lỗi rõ ràng nếu thiếu artifact nguồn."""
    target = Path(path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Thiếu artifact JSON nguồn: {target}")
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(records: Iterable[Dict[str, Any]], path: Union[str, Path]) -> Path:
    """Lưu danh sách bản ghi chi tiết từng ảnh ra định dạng JSONL."""
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(sanitize_for_json(row), ensure_ascii=False, allow_nan=False) + "\n")
    return target


def save_csv(rows: Sequence[Dict[str, Any]], path: Union[str, Path]) -> Path:
    """Xuất bảng thực nghiệm dạng CSV UTF-8."""
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        target.write_text("", encoding="utf-8")
        return target
    fieldnames: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(target, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: sanitize_for_json(row.get(k)) for k in fieldnames})
    return target


def compute_sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    """Tính mã băm SHA-256 của một tệp nhị phân/văn bản."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_sha256_bytes(payload: bytes) -> str:
    """Tính mã băm SHA-256 từ chuỗi byte."""
    return hashlib.sha256(payload).hexdigest()


