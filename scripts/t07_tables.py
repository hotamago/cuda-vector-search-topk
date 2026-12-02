"""LaTeX table bodies for the v4 subsection of the report, from one run of scripts/t07_bench.sh.

Usage: python3 scripts/t07_tables.py results/raw/<stem>.csv
Reads <stem>.csv (CUDA-event timings) and <stem>_kernels.csv (nsys per-kernel times) and writes
report/tables/v4_kernels.tex and report/tables/v4_sweep.tex. It also prints the SM clock during each
timed run of sections 1 and 2 of t07_bench.sh, from <stem>_log.txt and <stem>_clocks.csv.
Only rows with status=OK and verified=PASS are used; a configuration timed several times in the
run is reduced to the median of its medians, as in make_tables.py.
"""

import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N, D, K = 1_000_000, 128, 10


def num(x: float) -> str:
    """Vietnamese decimal comma, about three significant digits."""
    s = f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 1000 else f"{x:.0f}"
    return s.replace(".", ",")


def load_runs(path: Path) -> dict:
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["status"] == "OK" and r["verified"] == "PASS":
                key = (r["impl"], int(r["n"]), int(r["d"]), int(r["b"]), int(r["k"]), r["dist"])
                groups[key].append(r)
    return groups


def load_kernels(path: Path) -> dict:
    """(impl, b) -> {'fused': median ns, 'convert': median ns}; configs are 'n .. d .. b .. k ..'."""
    out = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            b = int(re.search(r"\bb (\d+)", r["config"]).group(1))
            name = r["Name"]
            kind = "fused" if "fused<" in name else "convert" if name.startswith("to_half") else None
            if kind:
                out[(r["impl"], b)][kind] = float(r["Med (ns)"])
    return out


def query_tiles(b: int) -> int:
    """Query tiles of the shape v3 and v4 pick for K = 10 (SHAPES in v3_fused.cu): X is read once
    per tile, so this is how often a kernel streams the whole database."""
    tq = 64 if b >= 33 else 32 if b >= 17 else 16 if b >= 5 else 4
    return -(-b // tq)


def kernels_table(kern: dict) -> str:
    x_bytes = {"v3_fused": 4.0 * N * D, "v4_half": 2.0 * N * D}
    lines = []
    for b in sorted({b for _, b in kern}):
        v3, v4 = kern.get(("v3_fused", b), {}), kern.get(("v4_half", b), {})
        if "fused" not in v3 or "fused" not in v4:
            continue
        t3, t4 = v3["fused"] / 1e6, v4["fused"] / 1e6
        reads = query_tiles(b)
        bw3 = reads * x_bytes["v3_fused"] / (t3 / 1e3) / 1e9
        bw4 = reads * x_bytes["v4_half"] / (t4 / 1e3) / 1e9
        lines.append(f"{b} & {reads} & {num(t3)} & {num(t4)} & {num(t4 / t3)} & {num(bw3)} & {num(bw4)} \\\\")
    return "\n".join(lines) + "\n"


def sweep_table(runs: dict) -> str:
    """One row per configuration measured for both versions: event medians, ratio, v4 recall."""
    lines = []
    configs = sorted({k[1:] for k in runs if k[0] == "v4_half"},
                     key=lambda c: (c[4] != "gauss", c[0], c[1], c[2], c[3], c[4]))
    for n, d, b, k, dist in configs:
        r3, r4 = runs.get(("v3_fused", n, d, b, k, dist)), runs.get(("v4_half", n, d, b, k, dist))
        if not r3 or not r4:
            continue
        m3 = statistics.median(float(r["ms_median"]) for r in r3)
        m4 = statistics.median(float(r["ms_median"]) for r in r4)
        recall = min(float(r["recall"]) for r in r4)
        lines.append(f"{n:,}".replace(",", "\\,") +
                     f" & {d} & {b} & {k} & {dist} & {num(m3)} & {num(m4)} & {num(m4 / m3)} & "
                     f"{recall:.3f}".replace(".", ",") + " \\\\")
    return "\n".join(lines) + "\n"


# The order in which scripts/t07_bench.sh times its runs in sections 1 and 2.
SECTION1 = [impl for _ in range(3) for impl in ("v3_fused", "v4_half", "v4_half_convert")]
SECTION2_B = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]


def seconds(hms: str) -> int:
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s


def clock_runs(log: Path, clocks: Path) -> list[tuple[str, str, list[float]]]:
    """(section label, impl, SM MHz samples while the GPU draws >= 40 W) per timed run. A run's
    window is from its '@ time' line to the next one; samples come every 500 ms."""
    lines = log.read_text(encoding="utf-8").splitlines()
    sec = None
    stamps = {"1": [], "2": []}
    for line in lines:
        m = re.match(r"### (\d)\.", line)
        if m:
            sec = m.group(1)
        m = re.match(r"@ (\d\d:\d\d:\d\d)", line)
        if m and sec in stamps:
            stamps[sec].append(seconds(m.group(1)))
    samples = []
    with clocks.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, skipinitialspace=True):
            try:
                t = seconds(r["timestamp"].split()[1][:8])
                mhz = float(r["clocks.current.sm [MHz]"].split()[0])
                watts = float(r["power.draw [W]"].split()[0])
            except (KeyError, ValueError, IndexError):
                continue
            if watts >= 40:
                samples.append((t, mhz))
    labels = [("E1", impl) for impl in SECTION1]
    labels += [(f"B={b}", impl) for b in SECTION2_B for impl in ("v3_fused", "v4_half")]
    times = stamps["1"] + stamps["2"]
    out = []
    for i, (label, impl) in enumerate(labels[:len(times)]):
        t0 = times[i]
        t1 = times[i + 1] if i + 1 < len(times) else t0 + 10
        out.append((label, impl, [mhz for t, mhz in samples if t0 <= t < t1]))
    return out


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    kpath = path.with_name(path.stem + "_kernels.csv")
    target = ROOT / "report/tables"
    target.mkdir(parents=True, exist_ok=True)
    (target / "v4_kernels.tex").write_text(kernels_table(load_kernels(kpath)), encoding="utf-8",
                                           newline="\n")
    (target / "v4_sweep.tex").write_text(sweep_table(load_runs(path)), encoding="utf-8", newline="\n")
    kern = load_kernels(kpath)
    conv = [v["convert"] for (impl, _), v in kern.items() if impl == "v4_half" and "convert" in v]
    if conv:
        print(f"conversion kernel: {num(statistics.median(conv) / 1e6)} ms")
    print("wrote report/tables/v4_kernels.tex and v4_sweep.tex")
    log, clocks = path.with_name(path.stem + "_log.txt"), path.with_name(path.stem + "_clocks.csv")
    if log.exists() and clocks.exists():
        runs = clock_runs(log, clocks)
        e1 = [m for label, _, ms in runs if label == "E1" for m in ms]
        if e1:
            print(f"SM clock during E1 rounds (>= 40 W): {min(e1):.0f}-{max(e1):.0f} MHz, "
                  f"{len(e1)} samples")
        for label, impl, ms in runs:
            if ms:
                print(f"  {label:7} {impl:16} median {statistics.median(ms):5.0f} MHz ({len(ms)} samples)")


if __name__ == "__main__":
    main()
