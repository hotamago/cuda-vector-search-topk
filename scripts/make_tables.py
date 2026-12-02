"""Turn one benchmark session CSV into LaTeX table bodies for the report and slides.

Only measured, verified rows are used. Speedup is computed against cpu_seq and, when the session
has it, against cpu_opt (benchmark-protocol.md asks for both), always within the same session.
Run: python3 scripts/make_tables.py results/raw/SESSION.csv
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["cpu_seq", "cpu_opt", "v0_naive", "v1_tiled", "v2_blocktopk", "v3_fused", "v4_half",
         "v5_stream"]
HEADLINE = {"n": "1000000", "d": "128", "b": "64", "k": "10", "dist": "gauss", "data": "synthetic"}


def vn(x: float, digits: int) -> str:
    """Vietnamese number style used in the report text: decimal comma, no thousands separator
    (an English 8,374.15 reads as 8.37 to a Vietnamese reader)."""
    return f"{x:.{digits}f}".replace(".", ",")


def ratio(x: float) -> str:
    # One decimal hides a slowdown below 0.1, e.g. cpu_seq against cpu_opt is 0.03.
    return vn(x, 1 if x >= 1 else 2) + r"$\times$"


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = set(HEADLINE) | {"impl", "ms_median", "status", "verified", "device", "git_sha"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: not a benchmark CSV; missing {sorted(required - set(reader.fieldnames or []))}")
        return [r for r in reader if r["status"] == "OK" and r["verified"] == "PASS"]


def headline_table(rows: list[dict]) -> str | None:
    match = [r for r in rows if all(r[k] == v for k, v in HEADLINE.items())]
    # CPU baselines report device=cpu, so only the GPU rows must share one device.
    gpu_devices = {r["device"] for r in match if not r["impl"].startswith("cpu_")}
    if len(gpu_devices) > 1 or len({r["git_sha"] for r in match}) > 1:
        raise ValueError("headline rows mix devices or commits")
    groups = defaultdict(list)
    for r in match:
        groups[r["impl"]].append(float(r["ms_median"]))
    if "cpu_seq" not in groups:
        return None
    if "cpu_opt" not in groups:
        # The report table has a cpu_opt column; a session without it would shift the columns.
        raise ValueError("headline session has no verified cpu_opt row; use a session with both "
                         "CPU baselines (scripts/t03_bench.sh)")
    base = statistics.median(groups["cpu_seq"])
    opt = statistics.median(groups["cpu_opt"])
    lines = []
    for impl in ORDER:
        if impl in groups:
            ms = statistics.median(groups[impl])
            gflops = 2 * 1e6 * 128 * 64 / (ms / 1e3) / 1e9
            name = impl.replace("_", r"\_")
            lines.append(f"{name} & {vn(ms, 2)} & {ratio(base / ms)} & {ratio(opt / ms)} & "
                         f"{vn(gflops, 1)} \\\\")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="one benchmark CSV from one Kaggle session")
    args = parser.parse_args()
    rows = load_rows(args.csv)
    print(f"{len(rows)} verified rows")
    body = headline_table(rows)
    if body is None:
        print("no cpu_seq row for the headline configuration; nothing written")
        return
    for d in ("report", "slides"):
        target = ROOT / d / "tables/headline.tex"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8", newline="\n")
    print("wrote tables/headline.tex in report and slides")


if __name__ == "__main__":
    main()
