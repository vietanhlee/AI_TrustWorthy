"""Append-only JSONL audit stream for reproducible Paper 2 experiments."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from paper_2_phantom_fabrication.utils.io_helpers import to_serializable


class AuditLogger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: Dict[str, Any]) -> None:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **to_serializable(record),
        }
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
