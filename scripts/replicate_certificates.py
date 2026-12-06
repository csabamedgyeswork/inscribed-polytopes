"""Prove the stored certificates of a case again with the fast convexity routes, resumably.

    python scripts/replicate_certificates.py -d 4 -n 9 --workers 12
    python scripts/replicate_certificates.py -d 4 -n 7 --workers 12 --write
    python scripts/replicate_certificates.py -d 4 -n 8 --summary

Reads every results/certificates/dD-nNN/LABEL.certificate.json.gz (never writes there) and
proves its volume bound with the routes of inscribed.sos.convexity, each new certificate
checked exactly, the type against Firsching's list. Writes OUT/dD-nNN/: the exact catalogue
of the list (types/), ledger.jsonl with one line per type (route, margin, stored margin,
SHA-256, seconds), summary.json, and with --write the certificates as .cert.xz files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from inscribed.elimination import Replication, single_threaded_blas
from inscribed.elimination.catalogue import write_json
from inscribed.sos import DEFAULT_ROUTES, ROUTES
from inscribed.store import certificate_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-d", type=int, default=4)
    parser.add_argument("-n", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--routes", nargs="+", choices=ROUTES, default=list(DEFAULT_ROUTES))
    parser.add_argument("--write", action="store_true", help="also save the certificates")
    parser.add_argument("--summary", action="store_true", help="only summarise the ledger")
    parser.add_argument("--source", type=Path, help="default results/certificates/dD-nNN")
    parser.add_argument("--out", type=Path,
                        default=Path.home() / "Desktop" / "inscribed-fast-certificates")
    args = parser.parse_args()
    single_threaded_blas()

    replication = Replication(args.d, args.n, args.source or certificate_dir(args.d, args.n),
                              args.out, routes=tuple(args.routes), workers=args.workers,
                              write=args.write)
    counts = {} if args.summary else replication.run()
    summary = replication.summary()
    write_json(replication.out / "summary.json", summary)
    print(json.dumps(summary, indent=1))
    return 1 if counts.get("failed") or summary["status"].get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
