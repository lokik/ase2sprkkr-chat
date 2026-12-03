"""Native periodic SPR-KKR potential."""

from ..sprkkr.sprkkr_atoms import SPRKKRAtoms
from .potential_base import Potential, PotentialFileChanged


class PeriodicPotential(Potential):
    """Native POTFIL, using the common Potential interface."""

    def __repr__(self):
        return "SPRKKR POTENTIAL"

    __str__ = __repr__
