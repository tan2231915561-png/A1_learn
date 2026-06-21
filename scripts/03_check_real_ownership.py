#!/usr/bin/env python3
"""A1_Base real-robot network and low-level ownership check."""

from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[2]
CHECK = ROOT / "scripts" / "a1_control_ownership_check.py"

if not CHECK.exists():
    raise SystemExit(f"missing ownership checker: {CHECK}")

sys.path.insert(0, str(CHECK.parent))
runpy.run_path(str(CHECK), run_name="__main__")

