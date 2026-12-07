# inscribed-polytopes

Computer-assisted proofs of the maximum volume of a convex polytope with n vertices
inscribed in the unit sphere of R^4, for n = 7, 8, 9 and 10. Every step a proof relies on is
an exact rational computation that a reviewer can repeat without trusting a numerical
solver.

## The problem and the results

Let v4(n) be the largest volume of a convex polytope with n vertices on the unit sphere
S^3 of R^4. Every combinatorial type of simplicial 4-polytope with n vertices is a
candidate; Firsching listed them all with rational coordinates (5 types for n = 7, 37 for
n = 8, 1,142 for n = 9 and 162,004 for n = 10). For each n, one type attains the maximum, the
join of two regular polygons in orthogonal planes, and every other type (a *rival*) is
proved to have volume at most a bound strictly below it:

| n | maximiser | v4(n) | rivals | bound on every rival |
| --- | --- | --- | --- | --- |
| 7 | triangle and square | √3/4 ≈ 0.43301 | 4 | 41/100 |
| 8 | two squares (the cross-polytope) | 2/3 ≈ 0.66667 | 36 | 13/20 |
| 9 | square and pentagon | 5√(10+2√5)/24 ≈ 0.79255 | 1,141 | 39/50 |
| 10 | two pentagons | 25(10+2√5)/384 ≈ 0.94220 | 162,003 | 471/500 |

The preprints are in `papers/` (`maxvol-d4` for n ≤ 8, `maxvol-d4-n9`, `maxvol-d4-n10`).

## What a certificate proves

For a type with facets F and vertices p_1, ..., p_n, D(p) = 4! · volume is a polynomial in
the coordinates, and the convexity of the type is the polynomial inequalities
A_{F,j}(p) ≥ 0 (vertex j lies on the inner side of facet F). A *convexity certificate* for
the bound γ/4! is an identity of polynomials

    γ − D(p) = Σ_b v_b(p)ᵀ Q_b v_b(p) + Σ_i h_i(p) (|p_i|² − 1) + Σ_{F,j} λ_{F,j} A_{F,j}(p)

with every Q_b positive definite and every λ_{F,j} ≥ 0 a constant. On any inscribed polytope
of that type, the second sum vanishes and the others are non-negative, so the volume is at
most γ/4!. All entries are rational; the identity, the positive definiteness and the facets
of the type are checked in exact arithmetic. Positive definiteness is shown by an exact
congruence RᵀQ_bR, with R upper triangular, that is strictly diagonally dominant with
positive diagonal, or else by positive leading principal minors computed with Bareiss's
fraction-free elimination.

**Trust model.** A reviewer has to trust only `src/inscribed/certify/` (exact polynomials and
the verifiers, no solver dependency) and the facets of each type, which are recomputed
exactly from Firsching's rational vertices. The semidefinite solver (SCS) only proposes
numbers; a certificate that fails any exact check is rejected.

**Why only one type is left.** Each case lists its *maximisers* in
`src/inscribed/elimination/cases.py`: explicit polytopes with rational vertices exactly on
the sphere. Each maximiser's exact hull fixes its combinatorial type, and its exact volume is
a lower bound on v4(n). The audit shows that the catalogue types are pairwise distinct (by
canonical forms) and that each maximiser matches exactly one of them. The campaign then
certifies every other type below a bound that is strictly smaller than a maximiser's volume.
A case can have several maximisers of any type, not only joins.

## Installing

Python 3.10 or later and [poetry](https://python-poetry.org/). About 400 MB for the clone
(mostly the committed n = 9 certificates of the preprint) and 85 MB for the data.

    git clone https://github.com/csabamedgyeswork/inscribed-polytopes && cd inscribed-polytopes
    poetry install -E sos                       # the package, scs and the dev tools
    poetry run python scripts/setup_data.py     # Firsching's lists into data/ (FTP, curl)

`setup_data.py` downloads `polytopalsimplicialspheresN_4.txt` for n = 5, ..., 10 from
`ftp://ftp.imp.fu-berlin.de/pub/moritz/inscribe` (FTP must not be blocked). The campaign
refuses a file whose SHA-256 differs from the one pinned in `cases.py`.

## Checking a proof (reviewer walkthrough)

The certificates are deposited on Zenodo,
[doi:10.5281/zenodo.24926435](https://doi.org/10.5281/zenodo.24926435), as one
`inscribed-certificates-d4-nNN.tar` per case, with `SHA256SUMS` and the log of the run. Each
unpacks to a folder of `.cert.xz` files (compact exact rationals), bundled in one `.tar` per
10,000 types, with an `index.tsv` of label, route, SHA-256 and size. To check a case, for
example n = 9, after installing:

    grep n09 SHA256SUMS | shasum -a 256 -c
    tar -xf inscribed-certificates-d4-n09.tar
    # 1. the exact facets of every type from Firsching's list, then the audit
    poetry run python scripts/eliminate_convex.py -n 9 catalogue --workers 12
    poetry run python scripts/eliminate_convex.py -n 9 audit --workers 12
    # 2. every rival has a certificate that passes every exact check (no solver)
    poetry run python scripts/eliminate_convex.py -n 9 check inscribed-certificates-d4-n09 --complete --workers 12

For n = 10 the archive is 8.8 GB and `check` takes about 3 hours on 12 workers.

`audit` exits with an error unless every type is a simplicial sphere, the types are pairwise
distinct and each maximiser matches exactly one type. `check --complete` exits with an error
unless every label other than the maximisers' has a certificate in the given folders or
`.tar` files, at the case's bound, for the catalogue's facets, passing every exact check.
The committed `results/certificates/d4-nNN/{audit,manifest}.json` record the expected hashes
of the catalogue and of the data.

## Producing the certificates

Every command takes `-n {7,8,9,10}` (default 10) and `--workers`; all are resumable.

    poetry run python scripts/eliminate_convex.py -n 9 catalogue --workers 12
    poetry run python scripts/eliminate_convex.py -n 9 audit --workers 12
    poetry run python scripts/eliminate_convex.py -n 9 run --workers 12      # the ledger
    poetry run python scripts/eliminate_convex.py -n 9 archive --workers 12  # .cert.xz files
    poetry run python scripts/eliminate_convex.py -n 9 check --complete --workers 12

`catalogue`, `audit` and `run` write to `results/certificates/d4-nNN/`: the exact type
catalogue (`types/`), `audit.json`, `manifest.json` (bound, maximisers, data and catalogue
hashes, solver routes and versions) and the ledger (`ledger/`, one JSON line per type with
its route, margin and certificate SHA-256). `archive` rebuilds the certificates deterministically
from the ledger's routes into `--out` (default `~/Desktop/inscribed-certificates-d4-nNN`), and
`check` without paths checks that folder. `verify --sample K` rebuilds K certificates and
compares their hashes with the ledger. The routes are tried in the order `sym`, `sym-fine`,
`bare`, `convex` (`inscribed.sos.ROUTE_REGISTRY`); the `sym` routes use the 192 signed
coordinate permutations of determinant 1 to block-diagonalise the semidefinite program.

For n = 10 the catalogue, audit and ledger are committed. Almost every committed entry was
proved with the unreduced `bare` route, and rebuilding all of them takes about 130 hours. A
fresh ledger outside the committed one uses the symmetry-reduced routes: `sym` proves all
but one type, and the cyclic polytope `firsching-10-157156` needs `convex`. On 12 workers this
runs at about 14 types per second:

    poetry run python scripts/eliminate_convex.py -n 10 run --workers 12 --ledger ~/n10/ledger
    poetry run python scripts/eliminate_convex.py -n 10 archive --workers 12 --ledger ~/n10/ledger

### Runtimes and sizes

Measured on a 12-core laptop with `--workers 12`; n = 10 uses a fresh ledger. `archive`
rebuilds each certificate, so it costs more than `run`.

| n | catalogue + audit | run | archive | check | archive size |
| --- | --- | --- | --- | --- | --- |
| 7 | 1 s | 1 s | 1 s | 1 s | 56 KB |
| 8 | 2 s | 2 s | 2 s | 1 s | 744 KB |
| 9 | 10 s | 40 s | 65 s | 44 s | 42 MB |
| 10 | minutes (committed) | 3 h 16 min | 4 h 52 min | 2 h 56 min | 8.8 GB |

## Tests

    poetry run pytest                                  # about a minute
    INSCRIBED_WORKERS=12 poetry run pytest -m slow     # about 10 minutes

The default run includes the whole pipeline for n = 7 in a temporary folder (catalogue,
audit, campaign, archive, solver-free check), several maximisers including a type that is not
a join, and the tests under `tests/papers/` that read each preprint's LaTeX and check its
numbers against code and data. The slow run adds the pipelines for n = 8 and 9 and recomputes
the n = 10 catalogue and a sample of its certificates; `INSCRIBED_FULL_VERIFY=1` rebuilds all
of them, which takes hours. `INSCRIBED_SAMPLE` sets the sample size (default 20).

## Layout

| path | contents |
| --- | --- |
| `src/inscribed/certify/` | exact polynomials, certificate formats and verifiers: the trusted part |
| `src/inscribed/sos/` | symmetry reduction, the semidefinite certificate search and exact rounding |
| `src/inscribed/elimination/` | the case table, maximisers, exact type catalogue, ledger and campaign |
| `src/inscribed/search/` | numerical search for maximisers (`scripts/optimize.py`) |
| `src/inscribed/combinatorics/`, `enumeration/` | oriented simplicial spheres; Firsching's lists |
| `src/inscribed/analysis/`, `catalog/`, `store/` | validators, closed-form families, paths and provenance |
| `scripts/` | `eliminate_convex.py`, `optimize.py`, `setup_data.py`; each supports `--help` |
| `results/certificates/d4-nNN/` | the campaign's catalogue, audit, manifest and ledger; for n = 7, 8, 9 also the certificates of the preprints |
| `results/d4-n08.json` | the numerical maxima of the eight-vertex types cited by `papers/maxvol-d4/` |
| `papers/` | the preprints, each linking files at its own tag (`maxvol-d4-v1`, `maxvol-d4-n9-v1`, `maxvol-d4-n10-v1`) |
| `tests/` | tests of the package, and `tests/papers/` for the preprints |

## Glossary

- **type**: a combinatorial type of simplicial 4-polytope, named `firsching-N-K` after line K
  of Firsching's list for N vertices.
- **rival**: a type other than a maximiser's.
- **maximiser**: an explicit polytope with rational vertices on the sphere; its type is not
  eliminated and its exact volume bounds v4(n) from below.
- **bound**: the volume every rival is certified below; strictly less than a maximiser's
  volume.
- **route**: one formulation of the certificate search (`sym`, `sym-fine`, `bare`, `convex`).
- **margin**: how far the solver's proposal is inside the feasible region; positive margins
  round to exact certificates.
- **ledger**: one JSON line per type with its status, route, margin and certificate SHA-256.
- **canonical form**: an invariant equal for two facet systems exactly when they are the
  same type up to relabelling.

## Citing

Please cite the software (`CITATION.cff`) and the certificate deposit on Zenodo,
[doi:10.5281/zenodo.24926435](https://doi.org/10.5281/zenodo.24926435).

## License

Apache 2.0; see LICENSE and NOTICE.
