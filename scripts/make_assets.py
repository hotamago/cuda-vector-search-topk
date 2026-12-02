"""Regenerate every figure and the headline table of the report and slides from the official sessions.

Run this before scripts/build_docs.sh when the sessions below change. Needs matplotlib.
Run: .venv/bin/python scripts/make_assets.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# E2 to E6 in one Kaggle session (T09). It has no cpu_opt or v4_half row at E1.
MATRIX = ROOT / "results/raw/20261119T045734Z_tu_af193d4.csv"
# E1 with both CPU baselines and every GPU version in one session (T03).
HEADLINE = ROOT / "results/raw/20261121T205402Z_thuong_dbf8f19.csv"


def run(*args: object) -> None:
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def main() -> None:
    run("scripts/make_figures.py", MATRIX, "--only", "e2", "e3", "e4")
    run("scripts/make_figures.py", HEADLINE, "--only", "e1")
    run("scripts/make_tables.py", HEADLINE)


if __name__ == "__main__":
    main()
