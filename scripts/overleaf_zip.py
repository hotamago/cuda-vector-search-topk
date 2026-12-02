"""Pack report/ and slides/ as Overleaf-uploadable zips (compiler: XeLaTeX) into dist/overleaf/.

Only git-tracked files are included, so commit figures and tables first.
"""

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    out_dir = ROOT / "dist/overleaf"
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in ("report", "slides"):
        src = ROOT / d
        files = subprocess.run(
            ["git", "ls-files", "-z"], cwd=src, capture_output=True, text=True, check=True
        ).stdout.split("\0")
        files = [f for f in files if f]
        out = out_dir / f"{d}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(src / f, f)
        print(f"{out.relative_to(ROOT)}: {len(files)} files")
