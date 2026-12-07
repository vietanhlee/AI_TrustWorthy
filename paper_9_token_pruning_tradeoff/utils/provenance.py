"""SHA-256 provenance manifest writer for Paper 9."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance_manifest(
    out_dir: Path,
    config_dict: Dict[str, Any],
    artifact_paths: Iterable[Path],
) -> Path:
    manifest = {
        "config": config_dict,
        "artifacts": [
            {"path": str(p), "sha256": _sha256_file(p)}
            for p in artifact_paths
            if Path(p).exists()
        ],
    }
    manifest_path = Path(out_dir) / "provenance_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest_path
