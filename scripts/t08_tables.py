"""LaTeX table body for E8 (T08) in the report and slides, from one run of scripts/e8_bench.sh.

Usage: python3 scripts/t08_tables.py results/raw/<stem>.csv
Writes report/tables/e8.tex and slides/tables/e8.tex: one row per (N, B) with v3_fused (database
already on the GPU; OOM when it does not fit), the harness's one-off copy of X for v3, and both
streaming versions with the rate at which they get through X. It also prints what the log says
about the machine (host memory, PCIe links), the v5 setup lines and the stress summaries.
Only rows with status=OK and verified=PASS give timings; a configuration timed several times is
reduced to the median of its medians, as in make_tables.py.
"""

import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPLS = ("v3_fused", "v5_stream", "v5_stream_2gpu")


def num(x: float) -> str:
    """Vietnamese decimal comma, about three significant digits."""
    s = f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 1000 else f"{x:.0f}"
    return s.replace(".", ",")


def load(path: Path) -> tuple[dict, dict]:
    """(impl, n, b) -> rows that passed, and (impl, n, b) -> set of statuses seen."""
    ok, status = defaultdict(list), defaultdict(set)
    with path.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["impl"] not in IMPLS or int(r["d"]) != 128 or int(r["k"]) != 10:
                continue
            key = (r["impl"], int(r["n"]), int(r["b"]))
            status[key].add(r["status"])
            if r["status"] == "OK" and r["verified"] == "PASS":
                ok[key].append(r)
    return ok, status


def median(rows: list, field: str) -> float:
    return statistics.median(float(r[field]) for r in rows)


def table(ok: dict, status: dict) -> str:
    lines = []
    configs = sorted({(n, b) for _, n, b in status}, key=lambda c: (c[0], c[1] != 64, c[1]))
    for n, b in configs:
        x_gb = n * 128 * 4 / 1e9
        cells = [f"{n:,}".replace(",", "\\,"), str(b)]
        v3 = ok.get(("v3_fused", n, b))
        if v3:
            cells += [num(median(v3, "ms_median")), num(median(v3, "h2d_ms"))]
        else:
            seen = status.get(("v3_fused", n, b), set()) - {"OK"}
            cells += ["/".join(sorted(seen)) or "--", "--"]
        times = {}
        for impl in IMPLS[1:]:
            rows = ok.get((impl, n, b))
            if rows:
                times[impl] = median(rows, "ms_median")
                cells += [num(times[impl]), num(x_gb / (times[impl] / 1e3))]
            else:
                seen = status.get((impl, n, b), set()) - {"OK"}
                cells += ["/".join(sorted(seen)) or "--", "--"]
        if len(times) == 2:
            cells.append(num(times["v5_stream"] / times["v5_stream_2gpu"]))
        else:
            cells.append("--")
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def report_log(log: Path) -> None:
    if not log.exists():
        return
    keep = re.compile(r"MemTotal|MemAvailable|Model name|^\d+, Tesla|GPU\d|^N = |STRESS|setup|page-lock|"
                      r"E8 BENCH|SMOKE")
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if keep.search(line):
            print("log:", line.strip())


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    csv_path = Path(sys.argv[1])
    ok, status = load(csv_path)
    body = table(ok, status)
    for out in (ROOT / "report/tables/e8.tex", ROOT / "slides/tables/e8.tex"):
        out.write_text(body, encoding="utf-8", newline="\n")
        print("wrote", out.relative_to(ROOT))
    print(body, end="")
    report_log(csv_path.with_name(csv_path.stem + "_log.txt"))


if __name__ == "__main__":
    main()
