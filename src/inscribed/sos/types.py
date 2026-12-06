"""Resolve Firsching type labels to their facet vertex sets."""

from __future__ import annotations

from ..certify import ExactCertificate, facet_sets
from ..enumeration import FirschingSource


def enumerated_types(cert: ExactCertificate) -> set[frozenset[int]] | None:
    """The facet vertex sets of the Firsching type the certificate names, if any."""
    if cert.d != 4:
        return None
    for record in FirschingSource().types(cert.n):
        if record.label == cert.label:
            return facet_sets(record.complex.facets)
    return None
