"""Paths, polite parallel downloads and provenance for the small derived files kept under data/phase2/.

Only derived, regional series are cached (never raw global files). Every cached file carries a source and licence
header (CSV: comment lines; NPZ: a `meta` JSON entry).
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "phase2"
REAL = ROOT / "data" / "real"
RESULTS = ROOT / "results" / "phase2"

BOX = {"lat": (35.0, 44.0), "lon": (66.0, 81.0)}   # study window (degrees); covers Kyrgyzstan and Tajikistan


def http_get(url: str, timeout: int = 120, retries: int = 4) -> bytes:
    """GET with retries; raises the last error. Hosts refused by the sandbox proxy raise immediately (HTTP 403 CONNECT)."""
    last = None
    for k in range(retries):
        try:
            return urllib.request.urlopen(url, timeout=timeout).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
            last = e
        except Exception as e:      # noqa: BLE001 (network errors are retried)
            last = e
            if "403" in str(e):
                raise
        time.sleep(1.5 * (k + 1))
    raise last


def parallel(fn, items, workers: int = 12):
    """Map `fn` over `items` with a thread pool, preserving order."""
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_npz(path: Path, meta: dict, **arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def load_npz(path: Path):
    import numpy as np
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return meta, {k: z[k] for k in z.files if k != "meta"}


def read_csv_comments(path: Path):
    """(header_comment_lines, rows) of a CSV whose provenance header lines start with '#'; gz handled."""
    import gzip
    path = Path(path)
    txt = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    lines = txt.splitlines()
    head = [l for l in lines if l.startswith("#")]
    return head, [l for l in lines if l and not l.startswith("#")]
