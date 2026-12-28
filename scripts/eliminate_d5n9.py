"""Eliminate every rival simplicial type of d = 5, n = 9 with convexity certificates, resumably.

    python scripts/eliminate_d5n9.py catalogue              # oriented facets of the 322 types
    python scripts/eliminate_d5n9.py audit                  # distinct types, the winner
    python scripts/eliminate_d5n9.py run                    # every pending type
    python scripts/eliminate_d5n9.py run --labels fmm-9-17 --routes sym
    python scripts/eliminate_d5n9.py run --retry-failed --routes sym-fine
    python scripts/eliminate_d5n9.py stats
    python scripts/eliminate_d5n9.py verify --complete
    python scripts/eliminate_d5n9.py archive                # .cert.xz files to --out
    python scripts/eliminate_d5n9.py check OUT --complete   # no solver

Everything is written to results/certificates/d5-n09/: the type catalogue (types/),
source_lines.json, audit.json, manifest.json and the ledger (ledger/). ``run`` appends one
ledger line per finished type, so a stopped run continues where it stopped; a type that was
running when it stopped is simply run again. Failed types are skipped unless
``--retry-failed``. The bound and the maximiser are those of inscribed.elimination.D5N9.

The certificates are too large for the repository (tens of MB each). ``run`` writes each
proved one at once to --out, by default ~/Desktop/inscribed-certificates-d5-n09, as
certificates/SHARD/LABEL.cert.xz with a line in index.tsv; ``archive`` rebuilds any proved
label missing there and bundles the folder into SHARD.tar for deposit.

The input is data/polytope_n9d5.txt of Fukuda, Miyata and Moriyama (scripts/setup_data.py),
needed only by ``catalogue``; its SHA-256 is pinned. Its simplicial lines, those whose facets
all have five vertices, are the 322 types, labelled fmm-9-0 to fmm-9-321 in file order;
source_lines.json gives the line of the file of each label.

The routes default to the symmetry-reduced ones; the full programs at level 3 are much larger.
Each worker builds the reduced program once (about 80 s and several GB), so add workers only
as far as memory allows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from inscribed.elimination import D5N9, ConvexCampaign, facet_list_line, single_threaded_blas
from inscribed.elimination.catalogue import write_json
from inscribed.enumeration.base import DATA_DIR
from inscribed.sos import ROUTES

DATA = DATA_DIR / "polytope_n9d5.txt"
REDUCED_ROUTES = ("sym", "sym-fine")


def simplicial_lines() -> tuple[list[str], list[int]]:
    """The simplicial lines of the pinned file, and their line numbers (from 1)."""
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != D5N9.data_sha256:
        raise SystemExit(f"{DATA}: SHA-256 differs from the list of Fukuda, Miyata and Moriyama")
    lines, numbers = [], []
    for number, line in enumerate(DATA.read_text().splitlines(), 1):
        facets = re.findall(r"\[([^\[\]]*)\]", line)
        if facets and all(len(f.split(",")) == D5N9.d for f in facets):
            lines.append(line)
            numbers.append(number)
    return lines, numbers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["catalogue", "audit", "run", "verify", "archive",
                                            "check", "stats"])
    parser.add_argument("paths", nargs="*", type=Path, help="folders, files or .tar for check")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--labels", nargs="*", default=[])
    parser.add_argument("--range", nargs=2, type=int, metavar=("START", "STOP"))
    parser.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--routes", nargs="+", choices=ROUTES, default=list(REDUCED_ROUTES))
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--write", type=Path, help="also save rebuilt certificates here")
    parser.add_argument("--out", type=Path,
                        help="archive folder, default ~/Desktop/inscribed-certificates-d5-n09")
    parser.add_argument("--results", type=Path, help="default results/certificates/d5-n09")
    args = parser.parse_args()
    single_threaded_blas()

    case = D5N9
    root = args.results or case.results
    campaign = ConvexCampaign.for_case(case, results=root, workers=args.workers)
    catalogue = campaign.catalogue
    if args.command == "catalogue":
        lines, numbers = simplicial_lines()
        print("catalogue sha256", catalogue.build(lines, args.workers, encode=facet_list_line))
        write_json(root / "source_lines.json",
                   {"source": DATA.name, "sha256": case.data_sha256,
                    "lines": {catalogue.label(k): v for k, v in enumerate(numbers)}})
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

    if args.command == "run":
        write_json(root / "manifest.json", campaign.manifest(case.data_sha256))
        print(campaign.run(labels or catalogue.labels(), routes=tuple(args.routes),
                           retry_failed=args.retry_failed, out=args.out or case.archive))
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
    else:
        print(json.dumps(campaign.stats(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
