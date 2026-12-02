"""Download a real embedding dataset and convert it to .fvecs for --base-fvecs/--query-fvecs (T02).

  python3 scripts/fetch_dataset.py glove-100             # data/glove-100_{base,query}.fvecs
  python3 scripts/fetch_dataset.py sift-128 --out /tmp/vs_data

Sources are the ann-benchmarks HDF5 files: 'train' becomes the base set and 'test' the queries.
Size and SHA-256 pin the exact upstream bytes, so every run converts the same data; a changed
upstream file is an error, not a silent new experiment. Data stays out of git (.gitignore).
Needs h5py and numpy (preinstalled on Kaggle).
"""

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    # GloVe word vectors, compared by angle: the natural fit for cosine top-K.
    "glove-100": ("http://ann-benchmarks.com/glove-100-angular.hdf5", 485413888,
                  "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4"),
    # SIFT image descriptors: same N and D as E1, so only the data distribution changes.
    "sift-128": ("http://ann-benchmarks.com/sift-128-euclidean.hdf5", 525128288,
                 "dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984"),
}
ROWS_PER_CHUNK = 1 << 16


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, size: int, digest: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size == size and sha256(dest) == digest:
        print(f"cached: {dest}")
        return
    print(f"downloading {url}")
    part = dest.with_name(dest.name + ".part")
    try:
        # The host answers 403 to urllib's default "Python-urllib" User-Agent.
        req = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        got_size, got = part.stat().st_size, sha256(part)
        if got_size != size or got != digest:
            sys.exit(f"{url}: got {got_size} bytes, sha256 {got}; expected {size} bytes, "
                     f"{digest}. The upstream file changed; re-pin it in DATASETS only on purpose.")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


# Always rewritten from the verified HDF5 (about a second): a size check alone could reuse a
# stale .fvecs that no longer matches the pinned source.
def write_fvecs(dset, dest: Path) -> tuple:
    import numpy as np

    n, d = dset.shape
    part = dest.with_name(dest.name + ".part")
    try:
        with open(part, "wb") as f:
            for start in range(0, n, ROWS_PER_CHUNK):
                block = np.asarray(dset[start:start + ROWS_PER_CHUNK], dtype="<f4")
                rec = np.empty((block.shape[0], d + 1), dtype="<f4")
                rec.view("<i4")[:, 0] = d
                rec[:, 1:] = block
                rec.tofile(f)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return n, d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=DATASETS)
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    try:
        import h5py
    except ImportError:
        sys.exit("needs h5py and numpy: pip install h5py numpy")

    url, size, digest = DATASETS[a.dataset]
    a.out.mkdir(parents=True, exist_ok=True)
    hdf5 = a.out / url.rsplit("/", 1)[1]
    fetch(url, size, digest, hdf5)
    with h5py.File(hdf5, "r") as h:
        for split, role in (("train", "base"), ("test", "query")):
            dest = a.out / f"{a.dataset}_{role}.fvecs"
            n, d = write_fvecs(h[split], dest)
            print(f"{role}: {dest} n={n} d={d}")


if __name__ == "__main__":
    main()
