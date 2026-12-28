# inscribed-polytopes

Computer-assisted proof of the maximum volume of a convex polytope with n vertices inscribed
in the unit sphere of R^4, for n = 7, 8, 9 and 10. Every step the proof relies on is an exact
rational computation that a reviewer can repeat without trusting a numerical solver.

The article is in `papers/maxvol-d4-combined/` (`main.tex`, built with `./build.sh`). Its
"Code and data" section cites the files below as [R1]–[R7]; this README explains how to check
them.

## The problem and the results

Let v4(n) be the largest volume of a convex polytope with n vertices on the unit sphere S^3 of
R^4. A maximiser is simplicial, so every combinatorial type of simplicial 4-polytope with n
vertices is a candidate; Firsching listed them all with rational coordinates (5 types for
n = 7, 37 for n = 8, 1,142 for n = 9 and 162,004 for n = 10). For each n, one type attains the
maximum, the convex hull of two regular polygons in orthogonal planes, and every other type (a
*rival*) is proved to have volume at most a bound strictly below it:

| n | maximiser | v4(n) | rivals | bound on every rival |
| --- | --- | --- | --- | --- |
| 7 | triangle and square | √3/4 ≈ 0.43301 | 4 | 41/100 |
| 8 | two squares (the cross-polytope) | 2/3 ≈ 0.66667 | 36 | 13/20 |
| 9 | square and pentagon | 5√(10+2√5)/24 ≈ 0.79255 | 1,141 | 39/50 |
| 10 | two pentagons | 25(10+2√5)/384 ≈ 0.94220 | 162,003 | 471/500 |

The type of the maximiser is handled by hand in the article (Sections 3–5). The computer
part is the elimination of the rivals, and the identification of the types.

## What a certificate proves

For a type with ordered facets F and vertices p_1, ..., p_n, D(p) = 4! · volume is a
polynomial in the coordinates, and A_{F,j}(p) ≥ 0 says that vertex j lies on the inner side of
facet F. A *convexity certificate* for the bound β/4! (article, Definition 6.3) is an identity
of polynomials

    β − D(p) = Σ_b v_b(p)ᵀ Q_b v_b(p) + Σ_{F,j} λ_{F,j} A_{F,j}(p) + Σ_i h_i(p) (|p_i|² − 1)

with every Q_b positive definite and every λ_{F,j} ≥ 0 a constant. On any inscribed polytope
of that type the last sum vanishes and the others are non-negative, so the volume is at most
β/4! (Proposition 6.4). All entries are rational. The checker verifies, in exact arithmetic
(Section 6.3):

1. every λ_{F,j} ≥ 0, for a stored facet F and a vertex j not in F;
2. the identity, coefficient by coefficient, with D and the A_{F,j} rebuilt from the facets;
3. every Q_b positive definite: an exact congruence RᵀQ_bR, with R upper triangular, that is
   strictly diagonally dominant with positive diagonal, or else positive leading principal
   minors computed with Bareiss's fraction-free elimination;
4. the facets are coherently oriented and are exactly the facets of the type.

**Trust model.** A reviewer has to trust only `src/inscribed/certify/` (exact polynomials and
the checks above, no solver) and the facets of each type, which are recomputed exactly from
Firsching's rational vertices. The semidefinite solver (SCS) only proposes numbers; a
certificate that fails any exact check is rejected.

## Installing

Python 3.10 or later and [poetry](https://python-poetry.org/). About 400 MB for the clone.

    git clone https://github.com/csabamedgyeswork/inscribed-polytopes && cd inscribed-polytopes
    poetry install -E sos

The `sos` extra installs SCS. The checks never call it, but the command-line script imports
the search code, so it must be installed.

## Checking the proof

The steps are independent; each says what it checks, how long it takes on a 12-core laptop
with `--workers 12`, and what a passing run prints. Use fewer workers on a smaller machine;
the time grows in proportion.

### Step 1: the article's computational claims (seconds)

    poetry run pytest tests/papers/maxvol_d4_combined -q

These tests read the article's LaTeX and check its statements against the code and the data:
the types of Lemmas 7.2, 8.2, 9.2 and 10.2 (simplicial, pairwise distinct, the printed cycles
of the maximiser's type, the cyclic types C4(7) and C4(10) by Gale's evenness condition), the
values of V* and β, Tables 1 and 2, and Remark 10.4. They also check that the catalogue,
audit and manifest hashes agree for every n, and that the stored certificate of C4(10), the
only one with facet multipliers, passes the exact checks. A passing run ends with
`37 passed, 6 deselected`. The 6 deselected tests repeat the type checks over all 162,004
types for n = 10 and rebuild a sample of 20 of its certificates (a few minutes):

    INSCRIBED_WORKERS=12 poetry run pytest tests/papers/maxvol_d4_combined -m slow

### Step 2: the certificates for n = 7, 8 and 9 (about a minute)

The certificates are deposited on Zenodo,
[doi:10.5281/zenodo.24926435](https://doi.org/10.5281/zenodo.24926435): one
`inscribed-certificates-d4-nNN.tar` per n, with `SHA256SUMS` and `campaign.log`, the log of
the run that produced and checked them. Download `SHA256SUMS` and the three tar files
(57 KB, 767 KB and 44 MB) into the repository folder, then:

    shasum -a 256 -c --ignore-missing SHA256SUMS      # on Linux: sha256sum -c --ignore-missing
    for n in 07 08 09; do tar -xf inscribed-certificates-d4-n$n.tar; done
    for n in 7 8 9; do
      poetry run python scripts/eliminate_convex.py -n $n audit --workers 12
      poetry run python scripts/eliminate_convex.py -n $n check inscribed-certificates-d4-n0$n --complete --workers 12
    done

`audit` reads the committed catalogue of exact facets (`results/certificates/d4-nNN/types/`)
and exits with an error unless every type is a simplicial sphere, the types are pairwise
distinct, and the maximiser of the article matches exactly one type. `check --complete` reads
every certificate, runs the exact checks above, and exits with an error unless every type
other than the maximiser's has a certificate that passes, at the bound of the table, for the
catalogue's facets. A passing run ends with

    passed: 4 differ: 0 failed: 0 missing: 0          # n = 7; 36 for n = 8, 1141 for n = 9

`differ` counts certificates whose SHA-256 is not the one recorded in the committed ledger;
it is reported but is not a failure, since a certificate that passes is a proof whatever its
hash.

### Step 3: the certificates for n = 10 (about 3 hours, 19 GB of disk)

The same as Step 2 with the 9.4 GB `inscribed-certificates-d4-n10.tar`; unpacking it needs
as much space again.

    tar -xf inscribed-certificates-d4-n10.tar
    poetry run python scripts/eliminate_convex.py -n 10 audit --workers 12
    poetry run python scripts/eliminate_convex.py -n 10 check inscribed-certificates-d4-n10 --complete --workers 12

A passing run ends with `passed: 162003 differ: 0 failed: 0 missing: 0`, as at the end of
`campaign.log`. One type, the cyclic polytope `firsching-10-157156`, uses the facet
polynomials (λ ≠ 0); all others have λ = 0.

### Step 4 (optional): the facets from Firsching's vertices

Steps 2 and 3 use the committed catalogue of facets. To recompute it from Firsching's
rational vertices, download his lists (85 MB, by FTP from
`ftp://ftp.imp.fu-berlin.de/pub/moritz/inscribe`; FTP must not be blocked) and rebuild:

    poetry run python scripts/setup_data.py
    for n in 7 8 9 10; do poetry run python scripts/eliminate_convex.py -n $n catalogue --workers 12; done
    git status results/

Each list is rejected unless its SHA-256 equals the one pinned in
`src/inscribed/elimination/cases.py`. Each `catalogue` run prints the hash of the facets it
computed, which must equal `catalogue_sha256` in `results/certificates/d4-nNN/manifest.json`,
and `git status` then shows no change. For n = 10 this takes a few minutes.

### Where each claim of the article is checked

| article | what is checked | how |
| --- | --- | --- |
| Lemmas 7.2, 8.2, 9.2, 10.2 | the types: exact facets, simplicial, pairwise distinct, the maximiser's type, C4(7), C4(10) | Step 1; `audit` in Steps 2–3; Step 4 |
| Theorem 7.3, Propositions 8.3, 9.3, 10.3 | a passing certificate for every rival, at the bound | `check --complete` in Steps 2–3 |
| Section 6.3 | the exact checks of a certificate | `src/inscribed/certify/` |
| Remark 10.4, Tables 1–2, values of V* and β | numbers in the text | Step 1 |

## Dimension 5 with nine vertices

The article `papers/maxvol-d5-n9/` proves v5(9) = √3/10, attained by a regular triangle and
three diameters. The other 321 types of Fukuda, Miyata and Moriyama's list are eliminated at
the bound 173/1000 by certificates deposited on Zenodo,
[doi:10.5281/zenodo.25680697](https://doi.org/10.5281/zenodo.25680697), in the same format
as above. After downloading `inscribed-certificates-d5-n09.tar` (813 MB) into the repository
folder:

    poetry run pytest tests/papers/maxvol_d5_n9 -q
    poetry run python scripts/setup_data.py
    tar -xf inscribed-certificates-d5-n09.tar
    poetry run python scripts/eliminate_d5n9.py check inscribed-certificates-d5-n09 --complete --workers 8

The check takes about 3 hours with 8 workers and needs 6 GB of memory per worker. A passing
run ends with `passed: 321 differ: 0 failed: 0 missing: 0`.

## Producing the certificates

Not needed for checking. Every command takes `-n {7,8,9,10}` (default 10) and `--workers`;
all are resumable.

    poetry run python scripts/eliminate_convex.py -n 9 catalogue --workers 12
    poetry run python scripts/eliminate_convex.py -n 9 audit --workers 12
    poetry run python scripts/eliminate_convex.py -n 9 run --workers 12      # search, ledger
    poetry run python scripts/eliminate_convex.py -n 9 archive --workers 12  # .cert.xz files
    poetry run python scripts/eliminate_convex.py -n 9 check --complete --workers 12

`run` writes the ledger (`results/certificates/d4-nNN/ledger/`, one JSON line per type with its
route, margin and certificate SHA-256) and `manifest.json` (bound, maximisers, data and
catalogue hashes, routes and solver versions). `archive` rebuilds every certificate from the
ledger's route into `--out` (default `~/Desktop/inscribed-certificates-d4-nNN`), as `.cert.xz`
files of exact rationals bundled in one `.tar` per 10,000 types with an `index.tsv` of label,
route, SHA-256 and size; `check` without paths checks that folder. `verify --sample K`
rebuilds K certificates and compares their hashes with the ledger. The routes are tried in the
order `sym`, `sym-fine`, `bare`, `convex` (article, Section 11.2); the `sym` routes use the 192
signed coordinate permutations of determinant 1 to block-diagonalise the semidefinite program.
The committed ledgers are those of the deposited certificates: `sym` proves every rival except
the cyclic polytope for n = 10, which needs `convex`.

| n | catalogue + audit | run | archive | check | archive size |
| --- | --- | --- | --- | --- | --- |
| 7 | 1 s | 1 s | 1 s | 1 s | 56 KB |
| 8 | 2 s | 2 s | 2 s | 1 s | 744 KB |
| 9 | 10 s | 40 s | 65 s | 44 s | 42 MB |
| 10 | minutes | 3 h 16 min | 4 h 52 min | 2 h 56 min | 8.8 GB |

## Tests

    poetry run pytest                                  # about a minute
    INSCRIBED_WORKERS=12 poetry run pytest -m slow     # about 10 minutes

The default run includes the whole pipeline for n = 7 in a temporary folder (catalogue,
audit, search, archive, solver-free check) and the article's tests (Step 1). The slow run adds
the pipelines for n = 8 and 9 and recomputes the n = 10 catalogue and a sample of its
certificates; `INSCRIBED_FULL_VERIFY=1` rebuilds all of them, which takes hours.
`INSCRIBED_SAMPLE` sets the sample size (default 20).

## Layout

| path | contents |
| --- | --- |
| `papers/maxvol-d4-combined/` | the article |
| `src/inscribed/certify/` | exact polynomials, certificate formats and checks: the trusted part |
| `src/inscribed/sos/` | symmetry reduction, the semidefinite certificate search and exact rounding |
| `src/inscribed/elimination/` | the case table, maximisers, exact type catalogue, ledger and campaign |
| `src/inscribed/combinatorics/`, `enumeration/` | oriented simplicial spheres; Firsching's lists |
| `scripts/` | `eliminate_convex.py`, `setup_data.py`; each supports `--help` |
| `results/certificates/d4-nNN/` | the catalogue (`types/`), `audit.json`, `manifest.json` and the ledger |
| `tests/papers/maxvol_d4_combined/` | the tests of the article |
| `tests/fixtures/` | a few certificates of an earlier search for n = 7 and 8, inputs to the verifier's tests |

## Glossary

- **type**: a combinatorial type of simplicial 4-polytope, named `firsching-N-K` after line K
  of Firsching's list for N vertices.
- **rival**: a type other than the maximiser's.
- **maximiser**: an explicit polytope with rational vertices on the sphere, listed in
  `src/inscribed/elimination/cases.py`; its type is not eliminated, and its exact volume, a
  lower bound on v4(n), exceeds the bound.
- **bound**: the volume β/4! every rival is certified below.
- **route**: one formulation of the certificate search (`sym`, `sym-fine`, `bare`, `convex`).
- **ledger**: one JSON line per type with its status, route, margin and certificate SHA-256.
- **canonical form**: an invariant equal for two facet systems exactly when they are the
  same type up to relabelling.

## Citing

Please cite the software (`CITATION.cff`) and the certificate deposits on Zenodo,
[doi:10.5281/zenodo.24926435](https://doi.org/10.5281/zenodo.24926435) for dimension 4 and
[doi:10.5281/zenodo.25680697](https://doi.org/10.5281/zenodo.25680697) for dimension 5.

## License

Apache 2.0; see LICENSE and NOTICE.
