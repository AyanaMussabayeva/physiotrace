"""Shared helpers for the paper examples: paths, checked downloads, comparison with the paper."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected"
CACHE = Path(os.environ.get("PHYSIOTRACE_CACHE", Path.home() / ".cache" / "physiotrace-paper"))


def blas_threads(n: int = 1) -> None:
    """Run linear algebra on the number of BLAS threads the paper's run used (one for most audits).

    Weakly regularized probes (C = 10) converge to slightly different solutions
    when BLAS splits sums differently; with the paper's thread count they match.
    """
    global _BLAS_LIMIT
    from threadpoolctl import threadpool_limits
    _BLAS_LIMIT = threadpool_limits(n, user_api="blas")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, path: Path, expected_sha256: str | None = None) -> Path:
    """Download ``url`` to ``path`` unless it is already there, then check its SHA-256."""
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        print(f"downloading {url}", flush=True)
        urllib.request.urlretrieve(url, partial)
        partial.replace(path)
    if expected_sha256 is not None and sha256(path) != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}; delete it and download again")
    return path


def verify_sums(root: Path, sums_file: Path, relative_paths) -> None:
    """Check the listed files under ``root`` against a PhysioNet ``SHA256SUMS.txt``."""
    sums = dict(line.split()[::-1] for line in Path(sums_file).read_text().splitlines() if line.strip())
    bad = [p for p in relative_paths if sums.get(p) is None or sha256(root / p) != sums[p]]
    if bad:
        raise ValueError(f"{len(bad)} files do not match {sums_file.name}, e.g. {bad[:3]}")


def compare(rows: list[dict], tolerance: float) -> int:
    """Print ours vs. paper; non-zero exit code if a difference exceeds its row's ``tolerance`` (default given)."""
    table = pd.DataFrame(rows)
    table["abs_difference"] = (table["ours"] - table["paper"]).abs()
    limit = table.pop("tolerance").fillna(tolerance) if "tolerance" in table else tolerance
    with pd.option_context("display.width", 200, "display.max_rows", None):
        print(table.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    failed = table["abs_difference"] > limit
    print(f"\nlargest absolute difference: {table.abs_difference.max():.2e}; "
          f"{int(failed.sum())} of {len(table)} numbers outside tolerance")
    return int(failed.any())
