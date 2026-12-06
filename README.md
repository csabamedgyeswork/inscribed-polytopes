# inscribed-polytopes

Code and data for the maximum volume of a convex polytope with n vertices on the
unit sphere of R^4, proved for n = 7, 8, 9 and 10 by exact sum-of-squares
certificates. The project is managed with [poetry](https://python-poetry.org/).

    poetry install              # core, plus the dev tools
    poetry install -E sos       # adds scs for the certificate search
    poetry run python scripts/setup_data.py   # fetches Firsching's realisations into data/
    poetry run pytest tests

The committed certificates make a clone about 370 MB. The code and data of the
sweep paper (d = 3, and d = 4 for n <= 9 by search) were removed from `main`
after the tags below; `git log -- scripts/sweep_types.py` finds them.

## Layout

| path | contents |
| --- | --- |
| `src/inscribed/certify/` | exact polynomial arithmetic and the certificate verifiers, the part a proof relies on (no solver dependency) |
| `src/inscribed/sos/` | parity bases, symmetry reduction, the conic certificate search and exact rounding |
| `src/inscribed/elimination/` | the exact type catalogue and resumable campaigns certifying every rival type below a bound |
| `src/inscribed/search/` | ascent and multistart search for maximisers and lower bounds |
| `src/inscribed/combinatorics/`, `enumeration/` | oriented simplicial spheres; Firsching's type source |
| `src/inscribed/analysis/`, `catalog/`, `store/` | validators and symmetry detection, closed-form families, records and paths |
| `scripts/` | `eliminate_convex.py`, `replicate_certificates.py`, `optimize.py`, `setup_data.py`; each supports `--help` |
| `results/certificates/d4-n0{7,8,9}/` | committed level-2 certificates; `d4-n09/` also holds the screening cache |
| `results/certificates/d4-n10/` | the exact type catalogue, audit, manifest and ledger of the n = 10 campaign |
| `results/d4-n08.json` | the numerical maxima of the eight-vertex types cited by `papers/maxvol-d4/` |
| `papers/` | the preprints; each builds with its own `build.sh` |
| `tests/certify/`, `sos/`, `elimination/`, `search/`, `combinatorics/` | tests of the package |
| `tests/papers/` | tests that read each paper's LaTeX and check it against code and data |

Each paper links files at its own tag (`maxvol-d4-v1`, `maxvol-d4-n9-v1`,
`maxvol-d4-n10-v1`), so its links stay valid as `main` changes;
`tests/artifact_checks.py` checks them against the tagged tree.

## Certificate campaigns

`scripts/eliminate_convex.py` proves every rival type of d = 4, n = 10 below
471/500 and records one ledger line per type in `results/certificates/d4-n10/`.
It tries the routes `sym`, `sym-fine`, `bare`, `convex` in that order
(`inscribed.sos.ROUTE_REGISTRY`). The `sym` routes solve the SOS program reduced
by the 192 signed coordinate permutations of determinant 1, which fix the sphere
constraints and the determinant up to sign; averaging a feasible Gram matrix over
the group gives an invariant one, so the reduced program has the same optimum,
and its blocks are split further into joint eigenspaces of commuting involutions
(`inscribed.sos.reduction`). The solver only proposes the numbers: every
certificate is rounded to rationals and checked exactly, in int64 over a common
denominator where the numbers allow it (`inscribed.certify.integer`) and in
Fractions otherwise. A ten-vertex type takes about half a second on one core.

    poetry run python scripts/eliminate_convex.py run --workers 12
    poetry run python scripts/eliminate_convex.py verify --sample 200 --workers 12

The ledger holds the SHA-256 of each certificate, not the certificate. `archive`
rebuilds the certificates into `.cert.xz` files bundled per ledger shard, for
deposit, and `check` verifies such files in exact arithmetic without a solver:

    poetry run python scripts/eliminate_convex.py archive --workers 12 --out DIR
    poetry run python scripts/eliminate_convex.py check DIR --complete --workers 12

`scripts/replicate_certificates.py` proves the stored n = 7, 8, 9 certificates
again with the same routes, into a ledger outside `results/` (by default
`~/Desktop/inscribed-fast-certificates`); `--write` keeps the certificates:

    poetry run python scripts/replicate_certificates.py -d 4 -n 9 --workers 12 --write

## Checking the papers

The default run takes about a minute. The slow tests rebuild the exact facets of
every type and solve a sample of certificates in minutes; with
`INSCRIBED_FULL_VERIFY=1` they re-verify every stored n = 9 certificate and
rebuild every n = 10 one, which takes hours (`INSCRIBED_WORKERS` sets the pool
size, default 5):

    poetry run pytest tests
    INSCRIBED_WORKERS=12 poetry run pytest tests -m slow
    INSCRIBED_FULL_VERIFY=1 INSCRIBED_WORKERS=12 poetry run pytest tests/papers -m slow

## License

Apache 2.0; see LICENSE and NOTICE.
