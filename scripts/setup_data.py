"""Fetch Firsching's simplicial 4-polytopes and the 5-polytopes with 9 vertices into data/.

Usage:  python scripts/setup_data.py
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Rational realisations of every simplicial 4-polytope with n vertices, most of
# them inscribed in S^3. Numbering follows Frank Lutz's enumeration.
# Index: https://firsching.ch/polytopes
FIRSCHING_BASE = "ftp://ftp.imp.fu-berlin.de/pub/moritz/inscribe"
FIRSCHING_FILES = {
    n: f"polytopalsimplicialspheres{n}_4.txt" for n in range(5, 11)
}

# Every combinatorial type of 5-polytope with 9 vertices, one facet list per
# line, from Fukuda, Miyata and Moriyama, Discrete Comput. Geom. 49 (2013)
# 359-381, Theorem 1.2(b): 47,923 types, 322 of them simplicial. Their page
# https://www-imai.is.s.u-tokyo.ac.jp/~hmiyata/oriented_matroids/ is offline,
# so the file comes from the Wayback Machine capture of 22 July 2011.
FMM_URL = (
    "http://web.archive.org/web/20110722081954id_/"
    "http://www-imai.is.s.u-tokyo.ac.jp/~hmiyata/oriented_matroids/polytope_n9d5.zip"
)
FMM_FILE = "polytope_n9d5.txt"
FMM_TYPES, FMM_SIMPLICIAL = 47923, 322


def fetch(url: str, target: Path, *, timeout: int = 300) -> bool:
    """Download with curl; urllib stalls on this FTP server."""
    if target.exists() and target.stat().st_size > 0:
        print(f"  have {target.name} ({target.stat().st_size:,} bytes)")
        return True
    try:
        subprocess.run(
            ["curl", "-sS", "--max-time", str(timeout), "-o", str(target), url],
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"  FAILED {url}: {exc}")
        return False
    if not target.exists() or target.stat().st_size == 0:
        target.unlink(missing_ok=True)
        print(f"  FAILED {url}: empty response")
        return False
    print(f"  got {target.name} ({target.stat().st_size:,} bytes)")
    return True


def download_firsching() -> int:
    DATA_DIR.mkdir(exist_ok=True)
    print(f"fetching Firsching realisations into {DATA_DIR} ...")
    ok = 0
    for n, name in sorted(FIRSCHING_FILES.items()):
        if fetch(f"{FIRSCHING_BASE}/{name}", DATA_DIR / name):
            ok += 1
    return ok


def download_fmm() -> bool:
    DATA_DIR.mkdir(exist_ok=True)
    print(f"fetching the 5-polytopes with 9 vertices into {DATA_DIR} ...")
    target = DATA_DIR / FMM_FILE
    if not target.exists():
        archive = DATA_DIR / "polytope_n9d5.zip"
        if not fetch(FMM_URL, archive):
            return False
        with zipfile.ZipFile(archive) as zf:
            zf.extract(FMM_FILE, DATA_DIR)
        archive.unlink()
    lines = [line for line in target.read_text().splitlines() if line.strip()]
    simplicial = sum(
        all(len(f.split(",")) == 5 for f in re.findall(r"\[([^\[\]]*)\]", line))
        for line in lines
    )
    print(f"  {FMM_FILE}: {len(lines):,} types, {simplicial} simplicial")
    if (len(lines), simplicial) != (FMM_TYPES, FMM_SIMPLICIAL):
        print(f"  FAILED: expected {FMM_TYPES:,} types, {FMM_SIMPLICIAL} simplicial")
        return False
    return True


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    status = 0
    got = download_firsching()
    if got != len(FIRSCHING_FILES):
        print(
            f"\n{got}/{len(FIRSCHING_FILES)} files retrieved. "
            f"Check the file names listed at {FIRSCHING_BASE}."
        )
        status = 1
    if not download_fmm():
        print(f"\nCould not retrieve {FMM_FILE} from {FMM_URL}.")
        status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
