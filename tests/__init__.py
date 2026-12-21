from pathlib import Path

# Per-type certificates of the earlier semidefinite search for n = 7 and 8, kept as inputs
# for the tests of the exact verifier; the article's certificates are the ledgers in results/.
FIXTURES = Path(__file__).resolve().parent / "fixtures"
