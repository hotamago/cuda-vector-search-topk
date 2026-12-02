"""Draw the four required figures (docs/benchmark-protocol.md) from one benchmark session CSV.

Only rows with status=OK and verified=PASS are used, and the session must come from one device and
one commit, because T4 clocks drift between sessions (see docs/benchmark-protocol.md).
Run: .venv/bin/python scripts/make_figures.py results/raw/SESSION.csv
Writes e1_versions, e2_scaling_n, e3_roofline, e4_k as .pdf (report) and .png (slides/slides.tex
loads PNG) into report/figures and slides/figures.
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Fixed colour and marker per version: an entity keeps its identity in every figure, and the
# marker keeps the figures readable in grey-scale print.
STYLE = {
    "cpu_seq": ("#6b6b66", "s"), "cpu_opt": ("#a3a29b", "D"),
    "v0_naive": ("#2a78d6", "o"), "v1_tiled": ("#eb6834", "^"),
    "v2_blocktopk": ("#1baf7a", "v"), "v3_fused": ("#6250d6", "P"),
    "v4_half": ("#e87ba4", "X"), "v5_stream": ("#eda100", "*"),
}
ORDER = list(STYLE)
GPU = [i for i in ORDER if i.startswith("v")]
# T4 datasheet peaks, the same numbers used in docs/de-tai.md section 3.
PEAK_GFLOPS, PEAK_GBPS = 8100.0, 320.0
BASE = {"n": 1000000, "d": 128, "b": 64, "k": 10, "dist": "gauss", "data": "synthetic"}
# v3 and later keep S on chip; v0 to v2 write S and read it back.
FUSED = {"v3_fused", "v4_half"}
# Bytes per stored database element; v4 stores X in FP16.
ELEM_BYTES = {"v4_half": 2.0}
# v5 times host-device transfers too (benchmark-protocol.md), so it is not comparable here.
KERNEL_ONLY = [i for i in GPU if i != "v5_stream"]
NEEDED = {"impl", "n", "d", "b", "k", "dist", "data", "device", "git_sha", "status", "verified",
          "ms_median", "ms_min", "ms_max"}


def load(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = NEEDED - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path}: not a benchmark CSV; missing {sorted(missing)}")
        rows = [r for r in reader if r["status"] == "OK" and r["verified"] == "PASS"]
    # CPU baselines report device=cpu, so only GPU rows must share one device.
    if len({r["device"] for r in rows if not r["impl"].startswith("cpu_")}) > 1:
        raise SystemExit(f"{path}: GPU rows come from several devices; use one session")
    if len({r["git_sha"] for r in rows}) > 1:
        raise SystemExit(f"{path}: rows come from several commits; use one session")
    for r in rows:
        for key in ("n", "d", "b", "k"):
            r[key] = int(r[key])
        for key in ("ms_median", "ms_min", "ms_max", "gflops"):
            r[key] = float(r[key])
    return rows


def sweep(rows: list[dict], var: str, **fixed) -> dict[str, list[tuple[int, float, float, float]]]:
    """impl -> sorted [(x, median, min, max)] with every BASE field fixed except `var`."""
    want = {**BASE, **fixed}
    want.pop(var)
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if all(r[k] == v for k, v in want.items()):
            out[r["impl"]][r[var]].append(r)
    return {i: sorted((x, *combine(rs)) for x, rs in v.items()) for i, v in out.items()}


def combine(rs: list[dict]) -> tuple[float, float, float]:
    """A configuration repeated in one session (E1 recurs in E2 to E5) is reduced as in
    make_tables.py: median of the medians, so figures and tables print the same number."""
    return (statistics.median(r["ms_median"] for r in rs), min(r["ms_min"] for r in rs),
            max(r["ms_max"] for r in rs))


def style_axes(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", color="#e4e3dc", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def line_figure(series: dict, xlabel: str, path_name: str, logx: bool, outdirs) -> bool:
    for i in series:
        if i in KERNEL_ONLY and len(series[i]) == 1:
            print(f"{path_name}: {i} has one point only, left out")
    impls = [i for i in KERNEL_ONLY if i in series and len(series[i]) > 1]
    if not impls:
        print(f"skip {path_name}: no sweep in this session")
        return False
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for impl in impls:
        xs, med, lo, hi = zip(*series[impl])
        color, marker = STYLE[impl]
        ax.plot(xs, med, color=color, marker=marker, markersize=6, linewidth=1.8, label=impl)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
    if logx:
        ax.set_xscale("log")
    ax.set_yscale("log")
    style_axes(ax, xlabel, "Thời gian trung vị (ms, log)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, path_name, outdirs)
    return True


def e1(rows, outdirs) -> bool:
    reps = defaultdict(list)
    for r in rows:
        if all(r[k] == v for k, v in BASE.items()):
            reps[r["impl"]].append(r)
    groups = {i: combine(rs)[0] for i, rs in reps.items()}
    impls = [i for i in ORDER if i in groups and i != "v5_stream"]
    if not impls:
        print("skip e1_versions.pdf: no headline rows")
        return False
    base = groups.get("cpu_seq")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ms = [groups[i] for i in impls]
    bars = ax.bar(impls, ms, color=[STYLE[i][0] for i in impls], width=0.6,
                  edgecolor="white", linewidth=2)
    for bar, value in zip(bars, ms):
        # Decimal comma and no thousands separator, as in the report text and tables.
        label = f"{value:.1f} ms".replace(".", ",")
        if base:
            label += f"\n{base / value:.0f}×"
        ax.annotate(label, (bar.get_x() + bar.get_width() / 2, value), ha="center", va="bottom",
                    fontsize=7, xytext=(0, 2), textcoords="offset points", color="#2b2b28")
    ax.set_yscale("log")
    # Log bars need an explicit floor, or the fastest version looks like an empty bar.
    ax.set_ylim(bottom=min(ms) / 4, top=max(ms) * 8)
    style_axes(ax, "", "Thời gian trung vị (ms, log)")
    ax.grid(False, axis="x")
    ax.tick_params(axis="x", labelrotation=20, labelsize=8)
    save(fig, "e1_versions.pdf", outdirs)
    return True


def intensity(impl: str, n: int, d: int, b: int, k: int) -> float:
    """Ideal arithmetic intensity (FLOP/byte) of the scheme, docs/de-tai.md section 3: X read
    once. Real kernels reread X once per query tile, so this is an upper bound."""
    flop = 2.0 * b * n * d
    traffic = ELEM_BYTES.get(impl, 4.0) * n * d + 4.0 * b * d + 8.0 * b * k
    if impl not in FUSED:
        traffic += 8.0 * b * n  # write S once and read it back once
    return flop / traffic


def e3(rows, outdirs) -> bool:
    series = sweep(rows, "b")
    impls = [i for i in KERNEL_ONLY if i in series]
    if not impls:
        print("skip e3_roofline.pdf: no batch sweep")
        return False
    fig, ax = plt.subplots(figsize=(6, 4))
    pts = {i: [(intensity(i, BASE["n"], BASE["d"], b, BASE["k"]),
                2.0 * BASE["n"] * BASE["d"] * b / (ms / 1e3) / 1e9, b)
               for b, ms, _, _ in series[i]] for i in impls}
    xs = [x for p in pts.values() for x, _, _ in p]
    lo, hi = min(xs) / 2, max(xs) * 2
    grid = [lo * (hi / lo) ** (t / 200) for t in range(201)]
    ax.plot(grid, [min(PEAK_GFLOPS, PEAK_GBPS * x) for x in grid], color="#2b2b28", linewidth=1.4)
    ridge = PEAK_GFLOPS / PEAK_GBPS
    ax.axvline(ridge, color="#a3a29b", linewidth=0.8, linestyle="--")
    ax.annotate(f"điểm gãy {ridge:.0f} FLOP/byte", (ridge, PEAK_GFLOPS * 1.1), fontsize=7,
                ha="center", color="#5c5c57")
    for impl in impls:
        color, marker = STYLE[impl]
        x, y, b = zip(*pts[impl])
        ax.plot(x, y, color=color, marker=marker, markersize=6, linewidth=1.0, label=impl)
        if impl != "v3_fused":  # one labelled series is enough to read B off the x position
            continue
        for xi, yi, bi in zip(x, y, b):
            ax.annotate(f"B={bi}", (xi, yi), fontsize=6, xytext=(4, -8),
                        textcoords="offset points", color="#5c5c57")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(top=PEAK_GFLOPS * 2)
    style_axes(ax, "Cường độ số học lý tưởng (FLOP/byte, log)", "GFLOP/s đạt được (log)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "e3_roofline.pdf", outdirs)
    return True


def save(fig, name: str, outdirs) -> None:
    fig.tight_layout()
    for d in outdirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / name)
        fig.savefig(d / name.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="one benchmark CSV from one Kaggle session")
    parser.add_argument("--out", type=Path, nargs="+",
                        default=[ROOT / "report/figures", ROOT / "slides/figures"],
                        help="output directories")
    # E1 needs every version in one session (cpu_opt included), the sweeps need the E2-E6 matrix;
    # the official sessions differ, so each figure can be drawn from its own session.
    parser.add_argument("--only", nargs="+", choices=["e1", "e2", "e3", "e4"],
                        default=["e1", "e2", "e3", "e4"], help="figures to draw")
    args = parser.parse_args()
    rows = load(args.csv)
    print(f"{len(rows)} verified rows from {args.csv.name}")
    outdirs = args.out
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    draw = {
        "e1": lambda: e1(rows, outdirs),
        "e2": lambda: line_figure(sweep(rows, "n"), "Số vector N (log)", "e2_scaling_n.pdf", True,
                                  outdirs),
        "e3": lambda: e3(rows, outdirs),
        "e4": lambda: line_figure(sweep(rows, "k"), "K (log)", "e4_k.pdf", True, outdirs),
    }
    drawn = [name for name in args.only if draw[name]()]
    if len(drawn) < len(args.only):
        # A silently skipped figure leaves a stale or missing file that the report still includes.
        raise SystemExit(f"{args.csv.name}: could not draw {sorted(set(args.only) - set(drawn))}")


if __name__ == "__main__":
    main()
