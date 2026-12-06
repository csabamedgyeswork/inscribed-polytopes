"""Eliminate every rival type of d = 4, n = 7..10 with convexity certificates, resumably.

    python scripts/eliminate_convex.py -n 9 catalogue --workers 12   # exact facets of all types
    python scripts/eliminate_convex.py -n 9 audit --workers 12       # distinct types, winners
    python scripts/eliminate_convex.py -n 9 run --workers 12         # every pending type
    python scripts/eliminate_convex.py -n 9 run --range 0 100 --routes convex
    python scripts/eliminate_convex.py -n 9 verify --sample 200 --workers 12
    python scripts/eliminate_convex.py -n 9 verify --labels firsching-9-7 --write /tmp/certs
    python scripts/eliminate_convex.py -n 9 verify --complete --workers 12
    python scripts/eliminate_convex.py -n 9 stats
    python scripts/eliminate_convex.py -n 9 archive --workers 12       # .cert.xz files to --out
    python scripts/eliminate_convex.py -n 9 check OUT --complete --workers 12  # no solver
    python scripts/eliminate_convex.py import DIR [DIR ...]          # stored n = 10 pilot files

-n defaults to 10. Everything is written to results/certificates/d4-nNN/: the exact type
catalogue (types/), audit.json, manifest.json and the ledger (ledger/). The case table
(inscribed.elimination.cases) gives the bound and the maximisers, the types that are not
eliminated. Certificates are not stored; ``verify`` rebuilds them from the catalogue, the
bound and the recorded route, and checks them exactly. ``archive`` rebuilds them into
.cert.xz files under --out, bundled per ledger shard into .tar files for deposit; ``check``
checks such folders, files or .tar bundles in exact arithmetic. The input is Firsching's list
data/polytopalsimplicialspheresN_4.txt (scripts/setup_data.py), needed only by
``catalogue``; its SHA-256 is pinned.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from inscribed.elimination import CASES, ConvexCampaign, single_threaded_blas
from inscribed.elimination.catalogue import write_json
from inscribed.enumeration import FirschingSource
from inscribed.sos import DEFAULT_ROUTES, ROUTES


def data_lines(n: int, sha256: str) -> list[str]:
    path = FirschingSource().path(n)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise SystemExit(f"{path}: SHA-256 differs from Firsching's published list")
    return FirschingSource()._lines(n)


def margins_from_summaries(directory: Path) -> dict[str, float]:
    """The margin of the proving attempt in the LABEL.json summaries of the pilot runs."""
    out = {}
    for path in directory.glob("*[0-9].json"):
        summary = json.loads(path.read_text())
        if summary.get("status", "").startswith("proved"):
            out[summary["label"]] = summary["attempts"][-1]["margin"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["catalogue", "audit", "import", "run", "verify",
                                            "archive", "check", "stats"])
    parser.add_argument("paths", nargs="*", type=Path,
                        help="certificate folders for import; folders, files or .tar for check")
    parser.add_argument("-n", type=int, choices=sorted(CASES), default=10,
                        help="number of vertices")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--range", nargs=2, type=int, metavar=("START", "STOP"))
    parser.add_argument("--labels", nargs="*", default=[])
    parser.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--routes", nargs="+", choices=ROUTES, default=list(DEFAULT_ROUTES))
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--write", type=Path, help="also save rebuilt certificates here")
    parser.add_argument("--out", type=Path,
                        help="archive folder, default ~/Desktop/inscribed-certificates-d4-nNN")
    parser.add_argument("--results", type=Path, help="default results/certificates/d4-nNN")
    parser.add_argument("--ledger", type=Path,
                        help="ledger folder, default RESULTS/ledger; another folder (with its "
                             "manifest.json) leaves the committed ledger untouched")
    args = parser.parse_args()
    single_threaded_blas()

    case = CASES[args.n]
    root = args.results or case.results
    campaign = ConvexCampaign.for_case(case, results=root, ledger=args.ledger,
                                       workers=args.workers)
    catalogue = campaign.catalogue
    if args.command == "catalogue":
        print("catalogue sha256", catalogue.build(data_lines(case.n, case.data_sha256),
                                                  args.workers))
        return 0
    if not len(catalogue):
        raise SystemExit(f"no catalogue in {catalogue.directory}; run the catalogue command")
    if args.command == "audit":
        audit = catalogue.audit(case.maximisers, args.workers)
        write_json(root / "audit.json", audit)
        print(json.dumps(audit, indent=1))
        return 0 if audit["pairwise_distinct"] and audit["winners"] else 1

    labels = list(args.labels)
    if args.range:
        labels += [catalogue.label(k) for k in range(*args.range)]
    if args.sample:
        labels += random.Random(args.seed).sample(catalogue.labels(), args.sample)
    labels = list(dict.fromkeys(labels))

    if args.command == "import":
        files = [p for d in args.paths for p in sorted(d.glob("*.cert.json*"))]
        margins = {k: v for d in args.paths for k, v in margins_from_summaries(d).items()}
        print(campaign.import_certificates(files, margins))
    elif args.command == "run":
        manifest = root if args.ledger is None else args.ledger.parent
        write_json(manifest / "manifest.json", campaign.manifest(case.data_sha256))
        print(campaign.run(labels or catalogue.labels(), routes=tuple(args.routes),
                           retry_failed=args.retry_failed))
    elif args.command == "verify":
        if args.complete:
            return 0 if campaign.complete(json.loads((root / "audit.json").read_text())) else 1
        result = campaign.verify(labels, args.write)
        return 0 if not result["failed"] and not result["missing"] else 1
    elif args.command == "archive":
        out = args.out or case.archive
        return 1 if campaign.archive(labels or catalogue.labels(), out)["failed"] else 0
    elif args.command == "check":
        expected = None
        if args.complete:
            expected = campaign.rivals(json.loads((root / "audit.json").read_text()))
            if expected is None:
                return 1
        result = campaign.check_archive(args.paths or [args.out or case.archive], expected)
        return 0 if not result["failed"] and not result["missing"] else 1
    print(json.dumps(campaign.stats(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
