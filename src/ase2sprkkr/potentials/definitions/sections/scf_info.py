"""
Scf info section contains configuration options used in computation
"""

from ...potential_definitions import PotSectionDefinition, PotValueDefinition
from ...potential_sections import PotentialSection

from ....common.grammar_types import DefKeyword, Array, line_string


class ScfInfoSection(PotentialSection):
    """Native serialization of the structure's global SCF information."""

    def _depends_on(self):
        return ["SITES"]

    def _update_atoms(self, atoms, read_io_data):
        state = atoms.sprkkr_scf
        for name in self.items():
            state.pop(name, None)
        state.update(self.as_dict(only_changed=False, copy=True))

    def _set_from_atoms(self, atoms, write_io_data):
        self.set_from_state(atoms.sprkkr_scf)

    def set_from_state(self, state, *, defaults=None):
        values = dict.fromkeys(self.items())
        if defaults:
            values.update(defaults)
        values.update({name: value for name, value in state.items()
                       if name not in ("IREL", "NSPIN")})
        self.set(values, unknown="add")


def scf_info_members(*, cluster=False):
    """Shared POTFIL/CLUPOT SCF fields, retaining native order and types."""
    V = PotValueDefinition
    fields = [
        V("INFO", line_string, "NONE"),
        (V("SCFSTATUS", DefKeyword("START", "ITERATING", "CONVERGED", trim=True)) if cluster else
         V("SCFSTATUS", DefKeyword(
             "START", "CONVERGED", "ITR-BULK", "ITR-R-BULK",
             "ITR-L-BULK", "ITR-I-ZONE", "ITR",
         ))),
        V("FULLPOT", False),
    ]
    fields.append(V("SPHERCELL", False, is_optional=True))
    if not cluster:
        fields.append(V("FINNUC", False, is_optional=True))
    fields.extend([
        V("BREITINT", False),
        V("NONMAG" if cluster else ("NONMAG", "NOMAG"), False),
        V("ORBPOL", str, "NONE"),
        V("EXTFIELD", False),
        V("BLCOUPL", False),
        V("BEXT", 0.0),
        V("SEMICORE", False),
        V("LLOYD", False),
        V("NE", Array(int),
          **({} if cluster else {"is_optional": True})),
        V("IBZINT", int, **({} if cluster else {"is_optional": True})),
        V("NKTAB", int, **({} if cluster else {"is_optional": True})),
    ])
    if not cluster:
        fields.append(V("TETDEPPOT", False, is_optional=True))
    fields.extend([
        V("XC-POT", str, **({} if cluster else {"is_optional": True})),
        V("SCF-ALG", str, **({} if cluster else {"is_optional": True})),
        V("SCF-ITER", int if cluster else 0),
        V("SCF-MIX", float if cluster else 0.2),
        V("SCF-TOL", float if cluster else 1e-5),
        V("RMSAVV", float if cluster else 999999.0),
        V("RMSAVB", float if cluster else 999999.0),
        V("EF", float if cluster else 999999.0),
        V("VMTZ", float if cluster else 0.7),
    ])
    if not cluster:
        fields.append(V("EWORK", float, is_optional=True))
    return fields


class ScfInfoSectionDefinition(PotSectionDefinition):
    def __init__(self, name="SCF-INFO", *, cluster=False, **kwargs):
        super().__init__(name, scf_info_members(cluster=cluster), has_hidden_members=True, **kwargs)

    result_class = ScfInfoSection


section = ScfInfoSectionDefinition
