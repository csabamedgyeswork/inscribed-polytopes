"""The convexity-certificate campaign: one exact certificate per rival type, recorded in a ledger.

Certificates are not stored. Each proved type is one ledger line with its bound, the route
that succeeded, the margin, the type fingerprint and the SHA-256 of the certificate; the
search is deterministic, so ``verify`` rebuilds the certificate from the committed catalogue,
checks it in exact arithmetic and compares the hash. A rebuilt certificate that passes every
check is a valid proof for its type even if its hash differs (another solver build): the
solver only proposes the rational data. ``archive`` writes the rebuilt certificates in the
compact format of :mod:`inscribed.certify.archive` for deposit, and ``check_archive`` checks
such files exactly without a solver.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import tarfile
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from multiprocessing.pool import Pool
from pathlib import Path

from ..certify import ConvexityCertificate, ConvexityVerifier, archive
from ..certify.convexity import canonical_json
from ..combinatorics import OrientedComplex
from ..sos import DEFAULT_ROUTES, ROUTE_REGISTRY, ConvexitySearch
from ..store.provenance import capture
from .cases import Case
from .catalogue import SHARD, TypeCatalogue, winners
from .maximisers import BelowMaximiser, Maximiser

DONE = ("proved", "winner")
INDEX_HEADER = "label\troute\tsha256\tledger\tbytes"


def single_threaded_blas() -> None:
    """One BLAS thread per process for the worker pools created afterwards: they are spawned
    and read these variables when they load numpy. Each solve is small, so threads in every
    worker only contend for the cores."""
    for name in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")


def below_two_pentagons(bound: Fraction) -> bool:
    """Exactly: bound < 25 (10 + 2 sqrt 5) / 384 = 0.942196..., the volume of two orthogonal
    regular pentagons. With x = 384 bound / 25 - 10 this is x < 2 sqrt 5."""
    x = Fraction(384, 25) * bound - 10
    return x < 0 or x * x < 20


@dataclass(frozen=True)
class LedgerEntry:
    label: str
    bound: str
    status: str
    route: str | None
    margin: float | None
    sha256: str | None
    type_fp: str
    seconds: float
    attempts: tuple[tuple[str, float], ...] = ()
    error: str | None = None

    @classmethod
    def from_json(cls, data: dict) -> LedgerEntry:
        return cls(**{**data, "attempts": tuple(tuple(a) for a in data.get("attempts", ()))})


class Ledger:
    """Append-only JSON lines in shards of 10,000 labels; a later line for a label replaces an
    earlier one. A complete shard is rewritten sorted and gzipped. Only the parent writes. A
    line cut short by a killed run is ignored, so that type is simply run again."""

    def __init__(self, directory: Path, catalogue: TypeCatalogue):
        self.directory, self.catalogue = Path(directory), catalogue

    def _stem(self, label: str) -> Path:
        lo = self.catalogue.index(label) // SHARD * SHARD
        return self.directory / f"{self.catalogue.prefix}-{lo:06d}-{lo + SHARD - 1:06d}"

    def entries(self) -> dict[str, LedgerEntry]:
        out: dict[str, LedgerEntry] = {}
        for path in sorted(self.directory.glob("*.jsonl*")):
            raw = path.read_bytes()
            text = (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode()
            for line in text.splitlines():
                try:
                    entry = LedgerEntry.from_json(json.loads(line))
                except (ValueError, TypeError):
                    continue
                out[entry.label] = entry
        return out

    def append(self, entry: LedgerEntry) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        stem = self._stem(entry.label)
        sealed = stem.with_suffix(".jsonl.gz")
        plain = stem.with_suffix(".jsonl")
        if sealed.exists():
            plain.write_bytes(gzip.decompress(sealed.read_bytes()))
            sealed.unlink()
        cut = False
        if plain.exists() and plain.stat().st_size:
            with plain.open("rb") as fh:
                fh.seek(-1, io.SEEK_END)
                cut = fh.read(1) != b"\n"
        with plain.open("a") as fh:
            fh.write(("\n" if cut else "") + json.dumps(asdict(entry), separators=(",", ":"))
                     + "\n")

    def seal(self) -> list[Path]:
        """Gzip every shard in which every label of the catalogue has a finished entry."""
        entries, sealed, total = self.entries(), [], len(self.catalogue)
        for plain in sorted(self.directory.glob("*.jsonl")):
            lo = int(plain.stem.rsplit("-", 2)[1])
            labels = [self.catalogue.label(k) for k in range(lo, min(lo + SHARD, total))]
            if not all(entries.get(label) and entries[label].status in DONE for label in labels):
                continue
            text = "".join(json.dumps(asdict(entries[label]), separators=(",", ":")) + "\n"
                           for label in labels)
            buffer = io.BytesIO()
            with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as fh:
                fh.write(text.encode())
            plain.with_suffix(".jsonl.gz").write_bytes(buffer.getvalue())
            plain.unlink()
            sealed.append(plain)
        return sealed


@dataclass(frozen=True)
class Outcome:
    entry: LedgerEntry
    certificate: ConvexityCertificate | None


_CONTEXT: dict = {}


def _init(directory: str, prefix: str, d: int, n: int,
          maximisers: tuple[Maximiser, ...]) -> None:
    catalogue = TypeCatalogue(Path(directory), prefix, d, n)
    _CONTEXT.update(catalogue=catalogue, maximisers=maximisers, verifier=ConvexityVerifier(
        resolvers=(catalogue.resolver,), threshold=BelowMaximiser(maximisers)))


@dataclass(frozen=True)
class AtMost:
    """A verifier threshold: the certified bound is at most ``bound``. A class rather than a
    closure so that it pickles."""

    bound: Fraction

    def __call__(self, value: Fraction) -> bool:
        return value <= self.bound


@dataclass(frozen=True)
class Proof:
    """The outcome of searching the routes for one type: the certificate that passed every
    exact check and its route and margin, or None; every attempt and error on the way."""

    certificate: ConvexityCertificate | None
    route: str | None
    margin: float | None
    attempts: tuple[tuple[str, float], ...]
    errors: tuple[str, ...]


def prove(cx: OrientedComplex, label: str, bound: Fraction, routes: tuple[str, ...],
          verifier: ConvexityVerifier) -> Proof:
    """Search the routes in order; the first certificate that passes every exact check wins.
    An error in a route is recorded and the next route is tried, so one type cannot stop a
    campaign."""
    attempts: list[tuple[str, float]] = []
    errors: list[str] = []
    try:
        search = ConvexitySearch(cx, bound, label)
    except Exception as exc:
        return Proof(None, None, None, (), (f"setup: {type(exc).__name__}: {exc}",))
    for route in routes:
        try:
            solution = search.solve(route)
            attempts.append((route, round(solution.margin, 6)))
            if not solution.margin > 0:
                continue
            cc = search.round_exact(solution, route)
            if verifier.check(cc).ok:
                return Proof(cc, route, solution.margin, tuple(attempts), tuple(errors))
        except Exception as exc:
            errors.append(f"{route}: {type(exc).__name__}: {exc}")
    return Proof(None, None, None, tuple(attempts), tuple(errors))


def certify(label: str, bound: Fraction, routes: tuple[str, ...] = DEFAULT_ROUTES) -> Outcome:
    """Prove one type of the catalogue below ``bound``, unless it is the type of a
    maximiser."""
    catalogue, verifier = _CONTEXT["catalogue"], _CONTEXT["verifier"]
    started = time.time()

    def entry(status, proof=Proof(None, None, None, (), ())):
        cc = proof.certificate
        return LedgerEntry(label, str(bound), status, proof.route,
                           None if proof.margin is None else round(proof.margin, 6),
                           None if cc is None else cc.digest(), catalogue.fingerprint(label),
                           round(time.time() - started, 1), proof.attempts,
                           "; ".join(proof.errors) or None)

    facets = catalogue.facets(label)
    if any(m.matches(facets, catalogue.n) for m in _CONTEXT["maximisers"]):
        return Outcome(entry("winner"), None)
    proof = prove(catalogue.complex(label), label, bound, routes, verifier)
    return Outcome(entry("proved" if proof.certificate else "failed", proof), proof.certificate)


def _certify_job(job):
    """The outcome, with the certificate only if ``keep``: unpickling its Fractions in the
    parent would otherwise cost more than the solve."""
    label, bound, routes, keep = job
    outcome = certify(label, bound, routes)
    return outcome if keep else Outcome(outcome.entry, None)


def _failures(cc: ConvexityCertificate, bound: Fraction) -> list[str]:
    """Every exact check of a stored certificate against the catalogue; empty if it holds."""
    catalogue, verifier = _CONTEXT["catalogue"], _CONTEXT["verifier"]
    if cc.label not in catalogue:
        return ["label not in the catalogue"]
    failures = [] if cc.bound == bound else [f"bound {cc.bound} is not {bound}"]
    if tuple(cc.certificate.facets) != catalogue.facets(cc.label):
        failures.append("facets differ from the catalogue")
    return failures + verifier.check(cc).failures()


def _check_file(job):
    path, bound = job
    raw = Path(path).read_bytes()
    cc = ConvexityCertificate.from_json(json.loads(gzip.decompress(raw) if path.endswith(".gz")
                                                   else raw))
    return cc.label, not _failures(cc, bound), bool(cc.multipliers), cc.digest()


def _archive_job(job):
    label, bound, route = job
    cc = certify(label, bound, (route,)).certificate
    return label, None if cc is None else (cc.digest(), archive.encode(cc))


def _certify_archive_job(job):
    """``_certify_job`` that also writes a proved certificate to ``target`` in the archive
    format, in the worker; returns the outcome without the certificate and the file size."""
    label, bound, routes, target = job
    outcome = certify(label, bound, routes)
    if outcome.certificate is None:
        return Outcome(outcome.entry, None), None
    raw = archive.encode(outcome.certificate)
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".part").write_bytes(raw)
    path.with_suffix(".part").rename(path)
    return Outcome(outcome.entry, None), len(raw)


def _check_archived(job):
    """Decode the file at (path, offset, size) and check it; the SHA-256 is recomputed."""
    name, path, offset, size, bound = job
    with open(path, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(size)
    try:
        cc, claimed = archive.decode(raw)
    except Exception as exc:
        return name, None, None, [f"unreadable: {type(exc).__name__}: {exc}"]
    sha = cc.digest()
    failures = [] if sha == claimed else ["SHA-256 differs from the file header"]
    return name, cc.label, sha, failures + _failures(cc, bound)


def _fixed_metadata(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    return info


def archived_files(paths: Iterable[Path]) -> Iterator[tuple[str, Path, int, int]]:
    """(name, path, offset, size) of every certificate in folders, files and .tar bundles."""
    for path in map(Path, paths):
        if path.is_dir():
            yield from archived_files(sorted(p for p in path.rglob("*") if p.is_file() and (
                p.name.endswith(archive.SUFFIX) or p.suffix == ".tar")))
        elif path.suffix == ".tar":
            with tarfile.open(path) as tar:
                for m in tar:
                    if m.isfile() and m.name.endswith(archive.SUFFIX):
                        yield f"{path}:{m.name}", path, m.offset_data, m.size
        else:
            yield str(path), path, 0, path.stat().st_size


class ConvexCampaign:
    """Every type of a catalogue except the types of the maximisers, at one bound below the
    volume of a maximiser, resumably."""

    def __init__(self, catalogue: TypeCatalogue, ledger: Ledger, bound: Fraction,
                 maximisers: Sequence[Maximiser], *, workers: int = 1,
                 log: Callable[[str], None] = print):
        self.maximisers = tuple(maximisers)
        if not BelowMaximiser(self.maximisers)(bound):
            raise ValueError(f"bound {bound} is not below the volume of a maximiser")
        self.catalogue, self.ledger, self.bound = catalogue, ledger, bound
        self.workers, self.log = workers, log

    @classmethod
    def for_case(cls, case: Case, *, results: Path | None = None, ledger: Path | None = None,
                 workers: int = 1, log: Callable[[str], None] = print) -> ConvexCampaign:
        """The campaign of a case on its committed catalogue, by default in its results
        folder."""
        root = results or case.results
        catalogue = TypeCatalogue(root / "types", case.prefix, case.d, case.n)
        return cls(catalogue, Ledger(ledger or root / "ledger", catalogue), case.bound,
                   case.maximisers, workers=workers, log=log)

    def _pool(self) -> Pool:
        c = self.catalogue
        return Pool(self.workers, initializer=_init,
                    initargs=(str(c.directory), c.prefix, c.d, c.n, self.maximisers))

    def done(self, entry: LedgerEntry | None, label: str) -> bool:
        return (entry is not None and entry.status in DONE and Fraction(entry.bound) == self.bound
                and entry.type_fp == self.catalogue.fingerprint(label))

    def pending(self, labels: Iterable[str], retry_failed: bool = False) -> list[str]:
        entries = self.ledger.entries()
        return [label for label in labels if not self.done(entries.get(label), label)
                and (retry_failed or label not in entries or entries[label].status != "failed"
                     or Fraction(entries[label].bound) != self.bound)]

    def run(self, labels: list[str], *, routes: tuple[str, ...] = DEFAULT_ROUTES,
            retry_failed: bool = False, out: Path | None = None) -> dict[str, int]:
        """Certify every pending label. With ``out``, each proved certificate is also written
        as in ``archive``, by the worker that proved it, before its ledger line."""
        todo = self.pending(labels, retry_failed)
        self.log(f"{len(labels)} labels, {len(labels) - len(todo)} already done")
        counts: dict[str, int] = {}
        index = None if out is None else out / "index.tsv"
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
        with self._pool() as pool:
            results: Iterator[tuple[Outcome, int | None]]
            if out is None:
                plain = [(label, self.bound, routes, False) for label in todo]
                results = ((o, None) for o in pool.imap_unordered(_certify_job, plain))
            else:
                kept = [(label, self.bound, routes, str(self._archive_path(out, label)))
                        for label in todo]
                results = pool.imap_unordered(_certify_archive_job, kept)
            for k, (outcome, size) in enumerate(results, 1):
                e = outcome.entry
                if index is not None and size is not None:
                    with index.open("a") as fh:
                        fh.write(f"{e.label}\t{e.route}\t{e.sha256}\tmatch\t{size}\n")
                self.ledger.append(e)
                counts[e.status] = counts.get(e.status, 0) + 1
                tried = ", ".join(f"{r} {m:+.4f}" for r, m in e.attempts)
                self.log(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {e.label}: "
                         f"{e.status} ({tried}; {e.seconds:.0f}s)")
        self.ledger.seal()
        return counts

    def _archive_path(self, out: Path, label: str) -> Path:
        return out / "certificates" / self.ledger._stem(label).name / f"{label}{archive.SUFFIX}"

    def verify(self, labels: list[str], write: Path | None = None) -> dict[str, list[str]]:
        """Rebuild the certificate of every label with its recorded route and check it exactly.
        Returns the labels that passed with the recorded hash, passed with another hash,
        failed, or have no proved entry."""
        entries = self.ledger.entries()
        result: dict[str, list[str]] = {"match": [], "differ": [], "failed": [], "missing": [],
                                        "winner": []}
        jobs = []
        for label in labels:
            e = entries.get(label)
            if e is not None and e.status == "winner":
                result["winner"].append(label)
            elif e is None or not self.done(e, label):
                result["missing"].append(label)
            else:
                jobs.append((label, self.bound, (e.route,), write is not None))
        with self._pool() as pool:
            for outcome in pool.imap_unordered(_certify_job, jobs):
                label, cc = outcome.entry.label, outcome.certificate
                if outcome.entry.status != "proved":
                    result["failed"].append(label)
                    continue
                match = outcome.entry.sha256 == entries[label].sha256
                result["match" if match else "differ"].append(label)
                if write is not None:
                    write.mkdir(parents=True, exist_ok=True)
                    (write / f"{label}.cert.json").write_bytes(canonical_json(cc.to_json()))
        self.log(" ".join(f"{k}: {len(v)}" for k, v in result.items()))
        return result

    def archive(self, labels: list[str], out: Path) -> dict[str, list[str]]:
        """Rebuild the proved labels as OUT/certificates/SHARD/LABEL.cert.xz, resumably, and
        bundle each shard into OUT/SHARD.tar once every proved label of it is written.
        OUT/index.tsv gives the label, route, SHA-256, ledger match and size of each file."""
        entries = self.ledger.entries()
        proved = {label for label, e in entries.items()
                  if e.status == "proved" and self.done(e, label)}

        def shard(label: str) -> str:
            return self.ledger._stem(label).name

        def path(label: str) -> Path:
            return self._archive_path(out, label)

        todo = [label for label in dict.fromkeys(labels) if label in proved
                and not path(label).exists() and not (out / f"{shard(label)}.tar").exists()]
        out.mkdir(parents=True, exist_ok=True)
        index = out / "index.tsv"
        self.log(f"{len(labels)} labels, {len(todo)} to write, out {out}")
        result: dict[str, list[str]] = {"match": [], "differ": [], "failed": []}
        jobs = [(label, self.bound, entries[label].route) for label in todo]
        with self._pool() as pool, index.open("a") as fh:
            for k, (label, built) in enumerate(pool.imap_unordered(_archive_job, jobs), 1):
                if built is None:
                    result["failed"].append(label)
                    self.log(f"{k}/{len(todo)} {label}: failed to rebuild")
                    continue
                sha, raw = built
                match = "match" if sha == entries[label].sha256 else "differ"
                result[match].append(label)
                fh.write(f"{label}\t{entries[label].route}\t{sha}\t{match}\t{len(raw)}\n")
                fh.flush()
                target = path(label)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.with_suffix(".part").write_bytes(raw)
                target.with_suffix(".part").rename(target)
                self.log(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {label}: "
                         f"{len(raw) / 1024:.0f} KB, {match}")
        self._bundle(out, proved, shard, path)
        rows: dict[str, str] = {}
        for line in index.read_text().splitlines():
            if not line.startswith(INDEX_HEADER):
                rows[line.split("\t", 1)[0]] = line
        index.write_text(INDEX_HEADER + "\n" + "".join(
            rows[label] + "\n" for label in sorted(rows, key=self.catalogue.index)))
        self.log(" ".join(f"{k}: {len(v)}" for k, v in result.items()))
        return result

    def _bundle(self, out: Path, proved: set[str], shard: Callable[[str], str],
                path: Callable[[str], Path]) -> None:
        """Tar every shard folder that holds all proved labels of its shard, in label order and
        with fixed metadata, then remove the folder."""
        groups: dict[str, list[str]] = {}
        for label in sorted(proved, key=self.catalogue.index):
            groups.setdefault(shard(label), []).append(label)
        for name, members in groups.items():
            tar_path = out / f"{name}.tar"
            if tar_path.exists() or not all(path(label).exists() for label in members):
                continue
            part = tar_path.with_suffix(".tar.part")
            with tarfile.open(part, "w", format=tarfile.PAX_FORMAT) as tar:
                for label in members:
                    tar.add(path(label), arcname=f"{name}/{label}{archive.SUFFIX}",
                            filter=_fixed_metadata)
            part.rename(tar_path)
            shutil.rmtree(path(members[0]).parent)
            self.log(f"bundled {tar_path.name}: {len(members)} certificates")

    def check_archive(self, paths: list[Path], expected: list[str] | None = None
                      ) -> dict[str, list[str]]:
        """Check every archived certificate exactly. A hash that differs from the ledger is
        reported but is no failure; every label in ``expected`` must pass."""
        entries = self.ledger.entries()
        result: dict[str, list[str]] = {"passed": [], "differ": [], "failed": [],
                                        "missing": []}
        jobs = ((name, p, offset, size, self.bound)
                for name, p, offset, size in archived_files(paths))
        started = time.time()
        with self._pool() as pool:
            for k, (name, label, sha, failures) in enumerate(
                    pool.imap_unordered(_check_archived, jobs, chunksize=4), 1):
                if failures:
                    result["failed"].append(label or name)
                    self.log(f"{name}: FAILED {', '.join(failures)}")
                    continue
                result["passed"].append(label)
                if label not in entries or entries[label].sha256 != sha:
                    result["differ"].append(label)
                if k % 1000 == 0:
                    self.log(f"[{time.strftime('%H:%M:%S')}] {k} checked")
        passed = set(result["passed"])
        result["missing"] = [label for label in expected or () if label not in passed]
        self.log(" ".join(f"{k}: {len(v)}" for k, v in result.items())
                 + f" ({time.time() - started:.0f}s)")
        return result

    def rivals(self, audit: dict) -> list[str] | None:
        """Every label but the winners, if the audit establishes the catalogue facts."""
        found = winners(audit)
        if not (audit.get("spheres") and audit.get("pairwise_distinct") and found
                and audit.get("catalogue_sha256") == self.catalogue.sha256()):
            self.log("the audit does not establish the catalogue facts")
            return None
        return [label for label in self.catalogue.labels() if label not in found]

    def complete(self, audit: dict) -> bool:
        """The computations of the paper: the audit holds, and every label but the winners
        has a certificate that is rebuilt and passes every exact check."""
        rivals = self.rivals(audit)
        if rivals is None:
            return False
        result = self.verify(rivals)
        ok = not result["failed"] and not result["missing"] and not result["winner"]
        self.log("COMPLETE: every type other than the winners is eliminated" if ok
                 else "INCOMPLETE")
        return ok

    def import_certificates(self, paths: list[Path], margins: dict[str, float] | None = None
                            ) -> dict[str, int]:
        """Record stored certificates that pass every exact check and whose facets are exactly
        the catalogue's, so that the campaign skips them and ``verify`` can rebuild them."""
        entries, counts = self.ledger.entries(), {"imported": 0, "rejected": 0, "skipped": 0}
        jobs = []
        for p in paths:
            label = p.name.split(".")[0]
            if self.done(entries.get(label), label):
                counts["skipped"] += 1
            else:
                jobs.append((str(p), self.bound))
        with self._pool() as pool:
            for label, ok, convex, sha in pool.imap_unordered(_check_file, jobs, chunksize=4):
                if not ok:
                    counts["rejected"] += 1
                    self.log(f"{label}: rejected")
                    continue
                route = "convex" if convex else "bare"
                margin = (margins or {}).get(label)
                self.ledger.append(LedgerEntry(label, str(self.bound), "proved", route, margin,
                                               sha, self.catalogue.fingerprint(label), 0.0,
                                               ((route, margin),) if margin is not None else ()))
                counts["imported"] += 1
        self.ledger.seal()
        return counts

    def stats(self) -> dict:
        entries = self.ledger.entries()
        counts: dict[str, int] = {}
        for e in entries.values():
            counts[e.status] = counts.get(e.status, 0) + 1
        size = sum(p.stat().st_size for p in self.ledger.directory.glob("*.jsonl*"))
        return {"types": len(self.catalogue), "entries": len(entries), "status": counts,
                "ledger_bytes": size}

    def manifest(self, data_sha256: str) -> dict:
        return {"bound": str(self.bound), "data_sha256": data_sha256,
                "maximisers": [m.describe() for m in self.maximisers],
                "catalogue_sha256": self.catalogue.sha256(), "types": len(self.catalogue),
                "routes": [asdict(r) for r in ROUTE_REGISTRY.values()], "denominator": 10**9,
                "versions": {**capture(), "scs": __import__("scs").__version__}}
