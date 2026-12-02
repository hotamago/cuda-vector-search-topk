"""Run a job on a Kaggle GPU from the command line, without opening a browser.

Packs the working tree into one script, pushes it as a private kernel, waits, downloads the
output and copies result CSVs into results/raw/. See docs/kaggle.md.

  python3 scripts/kaggle_run.py smoke
  python3 scripts/kaggle_run.py bench --member son
  python3 scripts/kaggle_run.py bench --export-only   # write the script for manual upload
"""

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOB_DIR = ROOT / "kaggle/_job"
OUT_DIR = ROOT / "kaggle/_out"
PACK = ("Makefile", "src", "tests", "scripts/smoke_cuda.sh", "scripts/check_no_libs.sh",
        "scripts/bench_matrix.sh", "scripts/t04_bench.sh", "scripts/t06_bench.sh",
        "scripts/stress_cuda.sh", "scripts/t06_power.sh", "scripts/t05_bench.sh",
        "scripts/check_cuda_results.py", "scripts/t05_stress.sh",
        "scripts/t05_kernels.sh", "scripts/t07_bench.sh", "scripts/t03_bench.sh",
        "scripts/e7_bench.sh", "scripts/fetch_dataset.py", "scripts/e8_bench.sh")
JOBS = {
    "smoke": {"stop_on_error": True,
              "commands": ["make -s test", "make -s cuda", "scripts/smoke_cuda.sh"]},
    "bench": {"stop_on_error": False,
              "commands": ["make -s cpu", "make -s cuda",
                           "scripts/smoke_cuda.sh",
                           "scripts/bench_matrix.sh @WORK@/results.csv"]},
    "t04": {"stop_on_error": True,
            "commands": ["make -s test", "make -s cuda",
                         "scripts/t04_bench.sh @WORK@/results.csv"]},
    "t05": {"stop_on_error": True,
            "commands": ["python3 -m unittest discover -s tests -p test_cuda_checks.py",
                         "make -s test", "make -s cuda", "scripts/smoke_cuda.sh",
                         "scripts/t05_stress.sh",
                         "scripts/t05_bench.sh @WORK@/results.csv"]},
    "t05-check": {"stop_on_error": True,
                  "commands": ["python3 -m unittest discover -s tests -p test_cuda_checks.py",
                               "make -s test", "make -s cuda", "scripts/smoke_cuda.sh",
                               "scripts/t05_stress.sh"]},
    "t05-kernels": {"stop_on_error": True,
                    "commands": ["make -s test", "make -s cuda",
                                 "scripts/t05_kernels.sh @WORK@/results.csv"]},
    "t06": {"stop_on_error": True,
            "commands": ["make -s test", "make -s cuda", "scripts/smoke_cuda.sh",
                         "scripts/t06_bench.sh @WORK@/results.csv"]},
    # Correctness of v4 alone: smoke and the randomised stress test, no timing.
    "t07-check": {"stop_on_error": True,
                  "commands": ["make -s test", "make -s cuda", "scripts/smoke_cuda.sh",
                               "scripts/stress_cuda.sh v4_half"]},
    # Correctness of v4, then v4 against v3 in one session (scripts/t07_bench.sh).
    "t07": {"stop_on_error": True,
            "commands": ["make -s test", "make -s cuda", "scripts/smoke_cuda.sh",
                         "scripts/t07_bench.sh @WORK@/results.csv"]},
    # Randomised correctness test of v3, then the power-cap check of scripts/t06_power.sh.
    "t06p": {"stop_on_error": True,
             "commands": ["make -s test", "make -s cuda", "scripts/smoke_cuda.sh",
                          "scripts/stress_cuda.sh v3_fused",
                          "scripts/t06_power.sh @WORK@/results.csv"]},
    # cpu_opt against cpu_seq and every GPU version at E1, in one session.
    "t03": {"stop_on_error": True,
            "commands": ["make -s test", "make -s cuda", "scripts/smoke_cuda.sh",
                         "scripts/t03_bench.sh @WORK@/results.csv"]},
    # Real datasets are downloaded inside the session, outside /kaggle/working so they are not
    # copied back as output.
    # v5 on one and two GPUs, with a database larger than one GPU's memory (scripts/e8_bench.sh).
    "t08": {"stop_on_error": True,
            "commands": ["make -s test", "make -s cuda", "scripts/smoke_cuda.sh",
                         "scripts/e8_bench.sh @WORK@/results.csv"]},
    "e7": {"stop_on_error": True, "internet": True,
           "commands": ["make -s test", "make -s cuda", "scripts/smoke_cuda.sh",
                        "scripts/e7_bench.sh @WORK@/results.csv /tmp/vs_data"]},
}


def git_sha() -> str:
    p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                       text=True)
    sha = p.stdout.strip() or "nogit"
    dirty = subprocess.run(["git", "status", "--porcelain", *PACK,
                            "scripts/kaggle_run.py", "kaggle/job_template.py"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def exec_scripts(info: tarfile.TarInfo) -> tarfile.TarInfo:
    # Windows checkouts carry no exec bit, so packed scripts would fail with "Permission denied".
    if info.name.endswith(".sh"):
        info.mode = 0o755
    return info


def payload() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for item in PACK:
            path = ROOT / item
            if path.is_file() and path.suffix == ".sh":
                # Windows checkout CRLF breaks Linux shebangs ("bash\r").
                data = path.read_bytes().replace(b"\r\n", b"\n")
                info = exec_scripts(tar.gettarinfo(str(path), arcname=item))
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                tar.add(path, arcname=item, filter=exec_scripts)
    return base64.b64encode(buf.getvalue()).decode()


def write_job(name: str, member: str, sha: str) -> Path:
    job = dict(JOBS[name], sha=sha, member=member)
    template = (ROOT / "kaggle/job_template.py").read_text(encoding="utf-8")
    code = template.replace("@@PAYLOAD@@", payload()).replace("@@JOB@@", repr(job))
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    path = JOB_DIR / "job.py"
    path.write_text(code, encoding="utf-8")
    return path


def kaggle_env() -> dict:
    """Use KAGGLE_API_TOKEN if set, else .token/.kaggle beside or above the repository."""
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN"):
        for path in (ROOT / ".token/.kaggle", ROOT.parent / ".token/.kaggle"):
            if path.is_file():
                env["KAGGLE_API_TOKEN"] = path.read_text(encoding="utf-8").strip()
                break
    return env


def kaggle_bin() -> str:
    found = shutil.which("kaggle")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / ("kaggle.exe" if os.name == "nt" else "kaggle")
    if local.is_file():
        return str(local)
    sys.exit("kaggle CLI not found: uv tool install kaggle --with six (see docs/kaggle.md)")


def kaggle(*args: str) -> str:
    p = subprocess.run([kaggle_bin(), *args], capture_output=True, text=True, env=kaggle_env())
    if p.returncode:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{p.stdout}{p.stderr}")
    return p.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=JOBS)
    ap.add_argument("--member", default="unknown", help="your short name, recorded in the CSV")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--accelerator", default="NvidiaTeslaT4")
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--timeout-min", type=int, default=120)
    a = ap.parse_args()

    sha = git_sha()
    code = write_job(a.job, a.member, sha)
    print(f"job script: {code.relative_to(ROOT)} ({code.stat().st_size // 1024} KiB), sha {sha}")
    if a.export_only:
        return
    kaggle_bin()

    user = re.search(r"username:?\s*(\S+)", kaggle("config", "view"))
    if not user:
        sys.exit("cannot determine Kaggle username; configure ~/.kaggle/kaggle.json")
    slug = f"hpc-vs-{a.job}"
    ref = f"{user.group(1)}/{slug}"
    meta = {"id": ref, "title": slug, "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true",
            "enable_internet": "true" if JOBS[a.job].get("internet") else "false",
            "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}
    (JOB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(kaggle("kernels", "push", "-p", str(JOB_DIR), "--accelerator", a.accelerator).strip())

    deadline = time.time() + a.timeout_min * 60
    state = ""
    while time.time() < deadline:
        time.sleep(a.poll)
        text = kaggle("kernels", "status", ref).lower()
        state = next((s for s in ("complete", "error", "cancel") if s in text), "running")
        print(datetime.now().strftime("%H:%M:%S"), text.strip())
        if state != "running":
            break
    if state == "running":
        sys.exit(f"timed out; check later with: kaggle kernels status {ref}")

    run_dir = OUT_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    # The Kaggle CLI uses the Windows console encoding for its output path.
    # Download through an ASCII temp path, then move into the Unicode workspace.
    with tempfile.TemporaryDirectory(prefix="kaggle_output_") as temp_dir:
        kaggle("kernels", "output", ref, "-p", temp_dir)
        for src in Path(temp_dir).iterdir():
            if src.is_file():
                shutil.copy2(src, run_dir / src.name)
    print("output:", run_dir.relative_to(ROOT))
    csv_file = run_dir / "results.csv"
    if csv_file.exists():
        stem = ROOT / "results/raw" / f"{run_dir.name}_{a.member}_{sha}"
        # The log and the per-kernel times travel with the CSV so every number stays traceable.
        for src, suffix in ((csv_file, ".csv"), (run_dir / "kernels.csv", "_kernels.csv"),
                            (run_dir / "clocks.csv", "_clocks.csv"), (run_dir / "job.log", "_log.txt")):
            if src.exists():
                shutil.copy(src, f"{stem}{suffix}")
                print("results:", Path(f"{stem}{suffix}").relative_to(ROOT))
    code_file = run_dir / "exit_code.txt"
    rc = int(code_file.read_text()) if code_file.exists() else 1
    if state != "complete" or rc:
        sys.exit(f"job failed (state={state}, exit={rc}); see {run_dir / 'job.log'}")


if __name__ == "__main__":
    main()
