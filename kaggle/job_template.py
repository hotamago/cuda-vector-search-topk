"""Runs on a Kaggle GPU session. scripts/kaggle_run.py fills in the two placeholders below.

The source tree travels inside this file, so the session needs no repository token, and no internet
except for jobs that fetch real datasets (e7). Everything worth keeping is written to
/kaggle/working and downloaded afterwards.
"""

import base64
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

PAYLOAD = "@@PAYLOAD@@"
JOB = @@JOB@@

work = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd() / "_work"
src = Path("/tmp/vs_src")
src.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz").extractall(src)
work.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, VS_GIT_SHA=JOB["sha"], VS_MEMBER=JOB["member"])
env["PATH"] = "/usr/local/cuda/bin:" + env["PATH"]
log = open(work / "job.log", "w", encoding="utf-8")


def sh(cmd: str) -> int:
    print("$", cmd, flush=True)
    log.write(f"$ {cmd}\n")
    p = subprocess.run(cmd, shell=True, cwd=src, env=env, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    print(p.stdout, flush=True)
    log.write(p.stdout + f"[exit {p.returncode}]\n")
    log.flush()
    return p.returncode


sh("nvidia-smi; nvcc --version")
status = 0
for cmd in JOB["commands"]:
    cmd = cmd.replace("@WORK@", str(work))
    rc = sh(cmd)
    if rc:
        status = rc
        if JOB["stop_on_error"]:
            break
(work / "exit_code.txt").write_text(str(status))
log.close()
sys.exit(status)
