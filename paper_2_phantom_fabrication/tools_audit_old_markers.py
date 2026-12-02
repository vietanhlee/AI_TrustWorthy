# -*- coding: utf-8 -*-
"""
Script: paper_2_phantom_fabrication/tools_audit_old_markers.py
Mục đích: Backward-compatibility shim trỏ thẳng sang `tools/audit_data_provenance.py`
(Zero Hardcode Strict Data Provenance Auditor chuẩn Paper 1).
"""

import sys
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from paper_2_phantom_fabrication.tools.audit_data_provenance import main, run_audit

__all__ = ["run_audit", "main"]

if __name__ == "__main__":
    main()
