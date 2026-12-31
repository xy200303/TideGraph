"""Canonical directed CSR inputs. Keep original archives outside the repository."""

from pathlib import Path
from hashlib import sha256
import gzip
import tarfile
import json
import sys
from urllib.request import urlretrieve
import numpy as np

SNAP = "https://snap.stanford.edu/data/"
URLS = {
    name: SNAP + name + ".txt.gz"
    for name in ("ca-GrQc", "facebook_combined", "web-Google", "roadNet-CA")
}
URLS["citationCiteseer"] = (
    "https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/citationCiteseer.tar.gz"
)
SCALE = {"1M": 50000, "10M": 500000, "100M": 5000000}
SEED = 621137


def sha(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def empirical(name, folder):
    import scipy.sparse as sp

    url = URLS[name]
    path = folder / url.split("/")[-1]
    if not path.exists():
        urlretrieve(url, path)
    if name == "citationCiteseer":
        from scipy.io import mmread

        with tarfile.open(path, "r:gz") as tar:
            mat = mmread(tar.extractfile(name + "/" + name + ".mtx")).tocsr()
    else:
        with gzip.open(path, "rb") as f:
            pairs = np.loadtxt(f, dtype=np.int32)
        ids, keys = np.unique(pairs.ravel(), return_inverse=True)
        u, v = keys.reshape((-1, 2)).T
        mat = sp.csr_matrix(
            (np.ones(len(u), np.uint8), (u, v)), shape=(ids.size, ids.size)
        )
        if name != "web-Google":
            mat = mat.maximum(mat.T)
    mat.setdiag(0)
    mat.eliminate_zeros()
    mat.sum_duplicates()
    mat.sort_indices()
    return (
        mat.indptr.astype(np.int32),
        mat.indices.astype(np.int32),
        {"url": url, "archive_sha256": sha(path)},
    )


def synthetic(n):
    """Four linked SCCs. Each row has 20 distinct non-self targets."""
    rng = np.random.default_rng(SEED)
    nblock = n // 4
    indptr = np.arange(0, (n + 1) * 20, 20, dtype=np.int32)
    indices = np.empty((n, 20), dtype=np.int32)
    for i in range(0, n, 50000):
        count = min(50000, n - i)
        u = np.arange(i, i + count, dtype=np.int32)
        base = u // nblock * nblock
        a = indices[i : i + count]
        a[:, 0] = base + (u + 1) % nblock
        for j in range(1, 20):
            a[:, j] = base + rng.integers(0, nblock, size=count, dtype=np.int32)
            while True:
                bad = (a[:, j] == u) | (a[:, :j] == a[:, j, None]).any(axis=1)
                if not bad.any():
                    break
                a[bad, j] = base[bad] + rng.integers(
                    0, nblock, size=bad.sum(), dtype=np.int32
                )
        cross = (u % 128 == 0) & (base < 3 * nblock)
        a[cross, -1] = u[cross] + nblock
        a.sort(axis=1)
    return indptr, indices.ravel(), {"seed": SEED, "scc": 4}


def prepare(folder, name):
    if name in SCALE:
        ptr, idx, meta = synthetic(SCALE[name])
    else:
        ptr, idx, meta = empirical(name, folder)
    root = folder / name
    root.mkdir(exist_ok=True)
    source = int(np.argmax(np.diff(ptr)))
    for key, a in [("indptr", ptr), ("indices", idx)]:
        a.astype("<i4", copy=False).tofile(root / key)
        meta[key + "_sha256"] = sha(root / key)
    meta.update(
        name=name,
        nodes=len(ptr) - 1,
        arcs=len(idx),
        source=source,
        bytes=ptr.nbytes + idx.nbytes,
    )
    (root / "input.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(name, len(ptr) - 1, len(idx), source, flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or [*URLS, *SCALE]:
        prepare(folder, name)
