"""Require one verified CSV record per expected invocation, including repeated implementations."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


def check_results(path: Path, expected: list[str], allow_unimplemented: list[str],
                  allow_unsupported: list[str] = ()) -> None:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"impl", "status", "verified"}.issubset(reader.fieldnames or []):
            raise ValueError("missing impl/status/verified columns")
        rows = list(reader)
    actual = Counter(row["impl"] for row in rows)
    if actual != Counter(expected):
        raise ValueError(f"expected records {dict(Counter(expected))}, got {dict(actual)}")
    for row in rows:
        state = (row["status"], row["verified"])
        if state == ("OK", "PASS"):
            continue
        # Only explicitly named stubs may skip; implemented versions must never silently skip.
        if row["impl"] in allow_unimplemented and state == ("NOT_IMPLEMENTED", "SKIP"):
            continue
        # A version that needs hardware the machine lacks, such as a second GPU.
        if row["impl"] in allow_unsupported and state == ("UNSUPPORTED", "SKIP"):
            continue
        raise ValueError(f"{row['impl']}: status={state[0]}, verified={state[1]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("expected", nargs="+")
    parser.add_argument("--allow-unimplemented", action="append", default=[])
    parser.add_argument("--allow-unsupported", action="append", default=[])
    args = parser.parse_args()
    try:
        check_results(args.csv, args.expected, args.allow_unimplemented, args.allow_unsupported)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"CUDA CHECK: FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
