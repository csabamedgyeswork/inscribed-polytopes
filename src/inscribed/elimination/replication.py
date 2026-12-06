"""Rebuild the stored level-2 certificates of a case with the convexity routes, resumably.

``Replication`` reads every ``LABEL.certificate.json.gz`` of ``results/certificates/dD-nNN``
(written by :class:`~inscribed.elimination.Campaign` with Clarabel), takes its facets and
volume bound, and proves the same bound again with the routes of
:mod:`inscribed.sos.convexity`. Each new certificate passes every exact check, the type
check against an exact catalogue of Firsching's list (built once under OUT) or the cyclic
polytope. The stored certificates are only read. One JSON line per type goes to
OUT/dD-nNN/ledger.jsonl; with ``write`` the certificates go to OUT/dD-nNN/certificates in
the format of :mod:`inscribed.certify.archive`.
"""

from __future__ import annotations

import gzip
import io
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from multiprocessing.pool import Pool
from pathlib import Path

from ..certify import ConvexityVerifier, ExactCertificate, archive, cyclic_types
from ..combinatorics import OrientedComplex
from ..enumeration import FirschingSource
from ..sos import DEFAULT_ROUTES
from .catalogue import TypeCatalogue
from .convex import prove

SUFFIX = ".certificate.json.gz"


@dataclass(frozen=True)
class AtMost:
    """The verifier threshold of a replicated certificate: its bound is at most the stored
    one. A class rather than a closure so that it pickles."""

    bound: Fraction

    def __call__(self, value: Fraction) -> bool:
        return value <= self.bound


@dataclass(frozen=True)
class ReplicaEntry:
    label: str
    bound: str
    status: str
    route: str | None
    margin: float | None
    stored_margin: float | None
    sha256: str | None
    seconds: float
    attempts: tuple[tuple[str, float], ...] = ()
    error: str | None = None

    @classmethod
    def from_json(cls, data: dict) -> ReplicaEntry:
        return cls(**{**data, "attempts": tuple(tuple(a) for a in data.get("attempts", ()))})


_CONTEXT: dict = {}


def _init(directory: str, prefix: str, d: int, n: int) -> None:
    _CONTEXT["catalogue"] = TypeCatalogue(Path(directory), prefix, d, n)


def _replicate(job) -> tuple[ReplicaEntry, bytes | None]:
    path, routes, write = job
    started = time.time()
    stored = ExactCertificate.from_json(json.loads(gzip.decompress(Path(path).read_bytes())))
    summary = Path(path.removesuffix(SUFFIX) + ".summary.json")
    stored_margin = json.loads(summary.read_text()).get("margin") if summary.exists() else None
    bound = stored.volume_bound
    verifier = ConvexityVerifier(resolvers=(cyclic_types, _CONTEXT["catalogue"].resolver),
                                 threshold=AtMost(bound))
    cx = OrientedComplex(stored.d, stored.n, tuple(tuple(f) for f in stored.facets))
    proof = prove(cx, stored.label, bound, routes, verifier)
    cc = proof.certificate
    entry = ReplicaEntry(stored.label, str(bound), "proved" if cc else "failed", proof.route,
                         None if proof.margin is None else round(proof.margin, 6),
                         None if stored_margin is None else round(stored_margin, 6),
                         None if cc is None else cc.digest(), round(time.time() - started, 2),
                         proof.attempts, "; ".join(proof.errors) or None)
    return entry, archive.encode(cc) if write and cc else None


class Replication:
    """Every stored certificate of one case, proved again with ``routes`` on ``workers``
    processes. A type with a proved line in the ledger at the same bound is skipped."""

    def __init__(self, d: int, n: int, source: Path, out: Path, *,
                 routes: tuple[str, ...] = DEFAULT_ROUTES, workers: int = 1,
                 write: bool = False, log: Callable[[str], None] = print):
        self.d, self.n, self.source, self.routes = d, n, Path(source), routes
        self.out = Path(out) / f"d{d}-n{n:02d}"
        self.workers, self.write, self.log = workers, write, log
        self.catalogue = TypeCatalogue(self.out / "types", f"firsching-{n}", d, n)

    @property
    def ledger(self) -> Path:
        return self.out / "ledger.jsonl"

    def stored(self) -> list[Path]:
        return sorted(self.source.glob(f"*{SUFFIX}"))

    def entries(self) -> dict[str, ReplicaEntry]:
        """The last line of each label; a line cut short by a killed run is ignored."""
        out: dict[str, ReplicaEntry] = {}
        if self.ledger.exists():
            for line in self.ledger.read_text().splitlines():
                try:
                    entry = ReplicaEntry.from_json(json.loads(line))
                except (ValueError, TypeError):
                    continue
                out[entry.label] = entry
        return out

    def _append(self, entry: ReplicaEntry) -> None:
        cut = False
        if self.ledger.exists() and self.ledger.stat().st_size:
            with self.ledger.open("rb") as fh:
                fh.seek(-1, io.SEEK_END)
                cut = fh.read(1) != b"\n"
        with self.ledger.open("a") as fh:
            fh.write(("\n" if cut else "") + json.dumps(asdict(entry), separators=(",", ":"))
                     + "\n")

    def _save(self, label: str, raw: bytes) -> None:
        target = self.out / "certificates" / f"{label}{archive.SUFFIX}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.with_suffix(".part").write_bytes(raw)
        target.with_suffix(".part").rename(target)

    def prepare(self) -> None:
        """Build the exact catalogue of Firsching's list for the type check, once."""
        if not self.catalogue.shard_path(0).exists():
            self.catalogue.build(FirschingSource()._lines(self.n), self.workers, self.log)

    def run(self) -> dict[str, int]:
        self.out.mkdir(parents=True, exist_ok=True)
        self.prepare()
        entries = self.entries()
        paths = [p for p in self.stored()
                 if (e := entries.get(p.name.removesuffix(SUFFIX))) is None
                 or e.status != "proved"]
        self.log(f"d={self.d} n={self.n}: {len(self.stored())} stored certificates, "
                 f"{len(paths)} to replicate")
        counts: dict[str, int] = {}
        c = self.catalogue
        jobs = [(str(p), self.routes, self.write) for p in paths]
        with Pool(self.workers, initializer=_init,
                  initargs=(str(c.directory), c.prefix, c.d, c.n)) as pool:
            for k, (e, raw) in enumerate(pool.imap_unordered(_replicate, jobs), 1):
                self._append(e)
                if raw is not None:
                    self._save(e.label, raw)
                counts[e.status] = counts.get(e.status, 0) + 1
                tried = ", ".join(f"{r} {m:+.4f}" for r, m in e.attempts)
                self.log(f"[{time.strftime('%H:%M:%S')}] {k}/{len(paths)} {e.label}: "
                         f"{e.status} ({tried}; {e.seconds:.1f}s)")
        return counts

    def summary(self) -> dict:
        """Counts by status and route, the time per type, and the new margins against the
        stored ones."""
        entries = list(self.entries().values())
        margins = [(e.margin, e.stored_margin) for e in entries
                   if e.status == "proved" and e.margin is not None]
        seconds = sorted(e.seconds for e in entries)
        ratios = sorted(new / old for new, old in margins if old)
        return {
            "d": self.d, "n": self.n, "types": len(entries),
            "status": dict(Counter(e.status for e in entries)),
            "route": dict(Counter(str(e.route) for e in entries)),
            "seconds_total": round(sum(seconds), 1),
            "seconds_mean": round(sum(seconds) / len(seconds), 3) if seconds else None,
            "seconds_median": seconds[len(seconds) // 2] if seconds else None,
            "seconds_max": seconds[-1] if seconds else None,
            "margin_min": min((new for new, _ in margins), default=None),
            "margin_ratio_median": ratios[len(ratios) // 2] if ratios else None,
        }
