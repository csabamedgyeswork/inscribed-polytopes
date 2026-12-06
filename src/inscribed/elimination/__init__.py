"""Per-type elimination campaigns: certify every rival type below a volume bound.

``ConvexCampaign`` works from an exact committed ``TypeCatalogue`` and records a ``Ledger``
of convexity certificates, which are rebuilt and checked exactly on demand or archived.
``Replication`` proves the stored level-2 certificates of results/certificates again with
the convexity routes. Both resume where they stopped.
"""

from .catalogue import ExactHull, TypeCatalogue, canonical_form, is_cycle_join
from .convex import (
    ConvexCampaign,
    Ledger,
    LedgerEntry,
    Proof,
    below_two_pentagons,
    prove,
    single_threaded_blas,
)
from .replication import AtMost, ReplicaEntry, Replication

__all__ = ["AtMost", "ConvexCampaign", "ExactHull", "Ledger", "LedgerEntry", "Proof",
           "ReplicaEntry", "Replication", "TypeCatalogue", "below_two_pentagons",
           "canonical_form", "is_cycle_join", "prove", "single_threaded_blas"]
