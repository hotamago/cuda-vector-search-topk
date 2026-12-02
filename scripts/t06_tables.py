"""LaTeX table bodies for the v3 subsection of the report, from one run of scripts/t06_bench.sh.

Usage: python3 scripts/t06_tables.py results/raw/<stem>.csv [results/raw/<power stem>.csv]
Reads <stem>.csv (CUDA-event timings) and <stem>_kernels.csv (nsys per-kernel times) and writes
report/tables/v3_*.tex. The optional second run, from scripts/t06_power.sh, gives v3_power.tex.
       python3 scripts/t06_tables.py --session results/raw/<bench_matrix session>.csv
writes v3_v2.tex, the comparison of v1, v2 and v3 within one benchmark session.
Only rows with status=OK and verified=PASS are used. When a configuration was timed several times
in the run, the median of the medians is reported.
"""

import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEAK_FLOPS = 8.1e12  # T4 FP32 peak and memory bandwidth, as in docs/de-tai.md and model.tex
PEAK_BW = 320e9
N, D, K = 1_000_000, 128, 10


def num(x: float) -> str:
    """Vietnamese decimal comma, about three significant digits."""
    s = f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 1000 else f"{x:.0f}"
    return s.replace(".", ",")


def load(stem: Path):
    with stem.with_suffix(".csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "OK" and r["verified"] == "PASS"]
    kern = defaultdict(list)  # (impl, n, b, k) -> per-launch {kernel name: median ms}
    kpath = stem.parent / (stem.name + "_kernels.csv")
    with kpath.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cfg = dict(zip(*[iter(r["config"].split())] * 2))
            key = (r["impl"], int(cfg["n"]), int(cfg["b"]), int(cfg["k"]))
            kern[key].append((r["Name"], float(r["Med (ns)"]) / 1e6))
    return rows, kern


def kernel_ms(kern, impl, n, b, k, pattern: str) -> float | None:
    """Median over the run of one kernel's median time."""
    times = [ms for name, ms in kern.get((impl, n, b, k), []) if re.search(pattern, name)]
    return statistics.median(times) if times else None


def event_ms(rows, impl, n, b, k, dist="gauss") -> float | None:
    times = [float(r["ms_median"]) for r in rows if r["impl"] == impl and int(r["n"]) == n and
             int(r["d"]) == D and int(r["b"]) == b and int(r["k"]) == k and r["dist"] == dist]
    return statistics.median(times) if times else None


def ws_mb(rows, impl, n, b, k) -> float | None:
    vals = [float(r["workspace_mb"]) for r in rows if r["impl"] == impl and int(r["n"]) == n and
            int(r["b"]) == b and int(r["k"]) == k]
    return max(vals) if vals else None


def batch_table(rows, kern) -> str:
    """Roofline check: measured kernels against the bandwidth/compute bound of each schedule. v1's
    score kernel is timed inside v1, between low-power selection kernels; power_table shows what
    that does to the comparison."""
    lines = []
    for b in sorted({int(r["b"]) for r in rows if r["impl"] == "v3_fused" and int(r["n"]) == N and
                     int(r["k"]) == K}):
        flops = 2.0 * b * N * D
        i1, i2 = flops / (4.0 * N * D + 8.0 * b * N), flops / (4.0 * N * D)
        lb1 = max(flops / PEAK_FLOPS, (4.0 * N * D + 8.0 * b * N) / PEAK_BW) * 1e3
        lb2 = max(flops / PEAK_FLOPS, 4.0 * N * D / PEAK_BW) * 1e3
        score = kernel_ms(kern, "v1_tiled", N, b, K, r"^score_tiled")
        fused = kernel_ms(kern, "v3_fused", N, b, K, r"fused<")
        merge = kernel_ms(kern, "v3_fused", N, b, K, r"^merge_chunks") or 0.0
        total = event_ms(rows, "v3_fused", N, b, K)
        if score is None or fused is None or total is None:
            continue
        v3 = fused + merge
        lines.append(f"{b} & {num(i1)} & {num(i2)} & {num(lb1)} & {num(lb2)} & {num(score)} & "
                     f"{num(v3)} & {num(total)} & {num(flops / (v3 / 1e3) / 1e12)} \\\\")
    return "\n".join(lines) + "\n"


def k_table(rows, kern) -> str:
    """Event times only: nsys ran at another moment, when the T4 may have had other clocks. The
    merge share is a ratio within one nsys run, so it does not suffer from that."""
    lines = []
    for k in sorted({int(r["k"]) for r in rows if r["impl"] == "v3_fused" and int(r["n"]) == N and
                     int(r["b"]) == 64 and r["dist"] == "gauss"}):
        names = [name for name, _ in kern.get(("v3_fused", N, 64, k), []) if "fused<" in name]
        fused = kernel_ms(kern, "v3_fused", N, 64, k, r"fused<")
        merge = kernel_ms(kern, "v3_fused", N, 64, k, r"^merge_chunks") or 0.0
        if not names or fused is None:
            continue
        ty, rq = (int(v) for v in re.search(r"fused<\(int\)(\d+), \(int\)(\d+)", names[0]).groups())
        times = [event_ms(rows, "v3_fused", N, 64, k, dist) for dist in ("gauss", "clustered", "ties")]
        cells = " & ".join(num(t) if t is not None else "--" for t in times)
        share = f"{merge / (fused + merge) * 100:.1f}".replace(".", ",")
        lines.append(f"{k} & {ty * rq} & {cells} & {share}\\% & "
                     f"{num(ws_mb(rows, 'v3_fused', N, 64, k))} \\\\")
    return "\n".join(lines) + "\n"


def n_table(rows) -> str:
    lines = []
    for n in sorted({int(r["n"]) for r in rows if r["impl"] == "v3_fused" and int(r["b"]) == 64 and
                     int(r["k"]) == K}):
        cells = []
        for impl in ("v1_tiled", "v3_fused"):
            t, w = event_ms(rows, impl, n, 64, K), ws_mb(rows, impl, n, 64, K)
            cells += [num(t) if t is not None else "--", num(w) if w is not None else "--"]
        lines.append(f"$10^{{{len(str(n)) - 1}}}$ & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def ablation_table(rows) -> str:
    """Each variant row was timed right after a default v3 row with the same arguments. Median and,
    in parentheses, min of the launches: on the T4 the min is the launch with the highest clock."""
    pairs = defaultdict(dict)  # (b, k) -> variant -> (v3 row, variant row)
    for prev, cur in zip(rows, rows[1:]):
        m = re.fullmatch(r"v3_fused_(contig|noprefetch)", cur["impl"])
        same = all(prev[c] == cur[c] for c in ("n", "d", "b", "k", "dist"))
        if m and prev["impl"] == "v3_fused" and same:
            pairs[(int(cur["b"]), int(cur["k"]))][m[1]] = (prev, cur)
    cell = lambda r: f"{num(float(r['ms_median']))} ({num(float(r['ms_min']))})"
    lines = []
    for (b, k), by in sorted(pairs.items(), key=lambda e: (e[0][1], e[0][0])):
        cells = []
        for v in ("contig", "noprefetch"):
            cells += [cell(by[v][0]), cell(by[v][1])] if v in by else ["--", "--"]
        lines.append(f"{b} & {k} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def power_table(stem: Path) -> str:
    """scripts/t06_power.sh: v1's score kernel and v3 under the same back-to-back load. The SM clock
    is the median of the 100 ms samples taken under load (at least 55 W) inside each profiled run;
    runs too short for 10 such samples get none."""
    def secs(text: str) -> float:
        h, m, sec = text.split(":")
        return int(h) * 3600 + int(m) * 60 + float(sec)

    clocks = []
    with (stem.parent / (stem.name + "_clocks.csv")).open(encoding="utf-8") as f:
        for r in list(csv.reader(f))[1:]:
            clocks.append((secs(r[0].split()[1]), int(r[1].split()[0]), float(r[4].split()[0])))
    windows = {}
    for line in (stem.parent / (stem.name + "_log.txt")).read_text(encoding="utf-8").splitlines():
        m = re.match(r"@ (start|end) (\S+) (\S+) (.*)", line)
        if m:
            windows.setdefault((m[3], m[4]), {})[m[1]] = secs(m[2][:15])
    kern = defaultdict(list)
    with (stem.parent / (stem.name + "_kernels.csv")).open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if re.search(r"^score_tiled|fused<", r["Name"]):
                kern[(r["impl"], r["config"])].append(float(r["Med (ns)"]) / 1e6)

    def run(impl, tag):
        w = windows.get((impl, tag), {})
        ms = kern.get((impl, tag))
        if not ms or "end" not in w:
            return ["--"] * 3
        sm = [c[1] for c in clocks if w["start"] <= c[0] <= w["end"] and c[2] >= 55]
        if len(sm) < 10:
            return [num(ms[0]), "--", "--"]
        mhz = statistics.median(sm)
        return [num(ms[0]), f"{mhz:.0f}", num(ms[0] * mhz / 1e3)]

    lines = []
    for b, k in ((64, 10), (64, 1), (1024, 10)):
        for rep in (1, 2, 3):
            tag = f"n {N} d {D} b {b} k {k} rep {rep}"
            v1 = run("v1_scoreonly", tag) if k == K else ["--"] * 3
            lines.append(f"{b} & {k} & {rep} & " + " & ".join(v1 + run("v3_fused", tag)) + " \\\\")
    return "\n".join(lines) + "\n"


def v2_table(path: Path) -> str:
    """v1, v2 and v3 from one benchmark session (bench_matrix.sh): all three ran back to back
    under the same clock conditions, which a comparison across sessions would not give."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "OK" and r["verified"] == "PASS"]
    configs = [(N, 64, K), (N, 1, K), (N, 4, K), (N, 16, K), (N, 256, K), (N, 1024, K), (N, 64, 1),
               (N, 64, 32), (N, 64, 100), (N, 64, 256), (N, 64, 1024), (10 * N, 64, K)]
    lines = []
    for n, b, k in configs:
        t = {i: event_ms(rows, i, n, b, k) for i in ("v1_tiled", "v2_blocktopk", "v3_fused")}
        if t["v3_fused"] is None:
            continue
        cells = [num(x) if x is not None else "--" for x in t.values()]
        ratio = t["v2_blocktopk"] / t["v3_fused"] if t["v2_blocktopk"] else None
        cells.append(f"{num(ratio)}$\\times$" if ratio else "--")
        lines.append(f"$10^{{{len(str(n)) - 1}}}$ & {b} & {k} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--session":
        body = v2_table(Path(sys.argv[2]))
        (ROOT / "report/tables/v3_v2.tex").write_text(body, encoding="utf-8", newline="\n")
        print(f"--- tables/v3_v2.tex\n{body}", end="")
        return
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    stem = Path(sys.argv[1]).with_suffix("")
    rows, kern = load(stem)
    print(f"{len(rows)} verified rows from {stem.name}")
    out = ROOT / "report/tables"
    out.mkdir(exist_ok=True)
    tables = [("v3_batch", batch_table(rows, kern)), ("v3_k", k_table(rows, kern)),
              ("v3_n", n_table(rows)), ("v3_ablation", ablation_table(rows))]
    if len(sys.argv) == 3:
        tables.append(("v3_power", power_table(Path(sys.argv[2]).with_suffix(""))))
    for name, body in tables:
        (out / f"{name}.tex").write_text(body, encoding="utf-8")
        print(f"--- tables/{name}.tex\n{body}", end="")


if __name__ == "__main__":
    main()
