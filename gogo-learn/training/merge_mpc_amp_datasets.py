#!/usr/bin/env python3
"""Merge validated A1 actual-state AMP datasets into one complete dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gogo_learn.dreamwaq.mpc_amp_merge import merge_mpc_amp_datasets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True,
                        help="Source v3 manifest. Repeat for each dataset.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = merge_mpc_amp_datasets(args.source, args.output)
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
