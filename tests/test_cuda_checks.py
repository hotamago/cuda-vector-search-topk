"""Regression tests for false GPU passes; no CUDA device is needed."""

import csv
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cuda_checks", ROOT / "scripts/check_cuda_results.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
BASH = os.environ.get("TEST_BASH") or (
    "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else shutil.which("bash"))

# The fake executable intentionally returns zero even for skipped or absent records,
# matching the failure mode that exit-code-only gates used to miss.
FAKE = r'''
import csv, os, sys
from pathlib import Path
a = sys.argv[1:]
if "--list" in a:
    sys.exit(0)
def arg(key):
    return a[a.index(key) + 1]
impl = arg("--impl")
names = ["v0_naive", "v1_tiled", "v2_blocktopk", "v3_fused", "v4_half", "v5_stream",
         "v5_stream_2gpu"]
mode = os.environ.get("FAKE_MODE", "OK")
with open("calls.txt", "a") as f:
    f.write(" ".join(a) + "\n")
if mode == "missing_csv":
    sys.exit(0)
p = Path(arg("--csv"))
header = not p.exists()
with p.open("a", newline="") as f:
    w = csv.writer(f)
    if header:
        w.writerow(["impl", "status", "verified"])
    for name in names if impl == "all" else [impl]:
        if mode == "missing_v2" and name == "v2_blocktopk":
            continue
        state = ("OK", "PASS")
        if name == "v5_stream_2gpu" and mode == "ONE_GPU":
            state = ("UNSUPPORTED", "SKIP")
        if name == "v5_stream" and mode == "V5_UNSUPPORTED":
            state = ("UNSUPPORTED", "SKIP")
        if name == "v2_blocktopk" and mode in ("UNSUPPORTED", "OOM", "NOT_IMPLEMENTED"):
            state = (mode, "SKIP")
        if name == "v2_blocktopk" and mode in ("FAIL", "SKIP"):
            state = ("OK", mode)
        w.writerow([name, *state])
        if mode == "duplicate" and name == "v2_blocktopk":
            w.writerow([name, *state])
sys.exit(1 if mode == "exit_error" else 0)
'''


@unittest.skipUnless(BASH and Path(BASH).exists(), "Bash is required for script regression tests")
class ScriptChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cuda_checks_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "scripts").mkdir()
        (self.root / "bin").mkdir()
        for name in ("smoke_cuda.sh", "t05_bench.sh", "t05_stress.sh", "check_cuda_results.py"):
            text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            (self.root / "scripts" / name).write_bytes(text.encode())
        (self.root / "fake.py").write_text(FAKE, encoding="utf-8")
        exe = self.root / "bin/vs_cuda"
        exe.write_bytes(b'#!/usr/bin/env bash\nexec "$PYTHON" fake.py "$@"\n')
        exe.chmod(0o755)

    def run_script(self, script, mode="OK", *args):
        env = dict(os.environ, PYTHON=Path(sys.executable).as_posix(), FAKE_MODE=mode)
        return subprocess.run([BASH, f"scripts/{script}", *args], cwd=self.root,
                              env=env, capture_output=True, text=True, timeout=120)

    def test_smoke_accepts_verified_versions(self):
        result = self.run_script("smoke_cuda.sh")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("SMOKE: PASS", result.stdout)
        calls = (self.root / "calls.txt").read_text().splitlines()
        self.assertEqual(len(calls), 23)
        self.assertTrue(any("--n 200000" in c and "--k 256" in c for c in calls))
        self.assertEqual(sum("--impl v5_stream_2gpu" in c for c in calls), 4)

    def test_smoke_allows_only_the_two_gpu_version_to_be_unsupported(self):
        result = self.run_script("smoke_cuda.sh", "ONE_GPU")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result = self.run_script("smoke_cuda.sh", "V5_UNSUPPORTED")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("SMOKE: PASS", result.stdout)

    def test_smoke_rejects_zero_exit_without_verified_v2(self):
        for mode in ("UNSUPPORTED", "OOM", "NOT_IMPLEMENTED", "SKIP", "FAIL",
                     "missing_csv", "missing_v2", "duplicate", "exit_error"):
            with self.subTest(mode=mode):
                result = self.run_script("smoke_cuda.sh", mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("SMOKE: PASS", result.stdout)

    def test_bench_requires_all_four_records(self):
        result = self.run_script("t05_bench.sh", "OK", "bench.csv")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        checks.check_results(self.root / "bench.csv",
                             ["v1_tiled", "v2_blocktopk", "v2_blocktopk", "v1_tiled"], [])
        before = (self.root / "bench.csv").read_bytes()
        result = self.run_script("t05_bench.sh", "OK", "bench.csv")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.root / "bench.csv").read_bytes(), before)

    def test_bench_rejects_skips_and_missing_output(self):
        for mode in ("UNSUPPORTED", "OOM", "NOT_IMPLEMENTED", "SKIP", "FAIL",
                     "missing_csv", "missing_v2", "duplicate", "exit_error"):
            with self.subTest(mode=mode):
                result = self.run_script("t05_bench.sh", mode, f"{mode}.csv")
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("T05 BENCH: PASS", result.stdout)

    def test_stress_covers_supported_boundaries(self):
        result = self.run_script("t05_stress.sh", "OK", "2")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("T05 STRESS: PASS (145 runs)", result.stdout)
        calls = [line.split() for line in (self.root / "calls.txt").read_text().splitlines()]
        cases = {(int(c[c.index("--n") + 1]), int(c[c.index("--k") + 1])) for c in calls}
        for n in (8191, 8192, 8193, 16385, 200000):
            for k in (129, 256):
                self.assertIn((n, k), cases)
        self.assertTrue(all(1 <= k <= min(n, 256) for n, k in cases))

    def test_stress_rejects_skip(self):
        result = self.run_script("t05_stress.sh", "UNSUPPORTED", "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("T05 STRESS: PASS", result.stdout)


class CsvChecks(unittest.TestCase):
    def test_empty_or_wrong_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results.csv"
            for content in ("", "kernel,ms\nscore,1\n", "impl,status,verified\n"):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    checks.check_results(path, ["v2_blocktopk"], [])


if __name__ == "__main__":
    unittest.main()
