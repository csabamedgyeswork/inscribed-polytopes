"""Per-type elimination campaigns: certify every rival type below a volume bound.

``ConvexCampaign`` works from an exact committed ``TypeCatalogue`` and records a ``Ledger``
of convexity certificates, which are rebuilt and checked exactly on demand or archived. The
types that are not eliminated are the ``Maximiser`` types of the case; ``CASES`` gives the
data, bound and maximisers of d = 4 with n = 7, 8, 9, 10, and ``D5N9`` those of d = 5 with
n = 9. The campaign resumes where it stopped.
"""

from .cases import CASES, D5N9, Case
from .catalogue import (
    ExactHull,
    TypeCatalogue,
    canonical_form,
    facet_list_line,
    is_cycle_join,
    winners,
)
from .convex import (
    AtMost,
    ConvexCampaign,
    Ledger,
    LedgerEntry,
    Proof,
    below_two_pentagons,
    prove,
    single_threaded_blas,
)
from .maximisers import BelowMaximiser, Maximiser

__all__ = ["AtMost", "BelowMaximiser", "CASES", "D5N9", "Case", "ConvexCampaign",
           "ExactHull", "Ledger", "LedgerEntry", "Maximiser", "Proof", "TypeCatalogue",
           "below_two_pentagons", "canonical_form", "facet_list_line", "is_cycle_join",
           "prove", "single_threaded_blas", "winners"]
