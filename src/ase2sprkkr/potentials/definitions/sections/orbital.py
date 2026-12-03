"""Native orbital-polarization and Breit blocks shared by POTFIL and CLUPOT."""

import re
import numpy as np

from ...potential_definitions import PotSectionDefinition, PotValueDefinition as V
from ...potential_sections import RepeatedPotentialSection
from ....common.configuration_definitions import BaseDefinition, SeparatorDefinition
from ....common.grammar_types import NumpyArray


class OrbitalRadialArray(NumpyArray):
    """Fortran reads each radial component as a separate formatted record."""

    def _string(self, value):
        rows = np.asarray(value).reshape(-1, value.shape[-1])
        write_row = super()._string
        return "\n".join(write_row(row) for row in rows)


def read_orbital_block(name, typ, block):
    if name != "VECPOT-BREITINT":
        typ.lopt = block.LOPT()
    if name == "VECTOR-POTENTIAL":
        data = block.DATA()
        typ.vector_potential = data if data is not None and data.size else None
        if typ.lopt > 0 and typ.vector_potential is None:
            raise ValueError("Missing Brooks vector potential")
    elif name == "VECPOT-BREITINT":
        typ.breit_potential = block.DATA().reshape(3, -1, len(typ.mesh))


def write_orbital_block(name, typ, block, index):
    block.TYPE = index
    if name == "VECPOT-BREITINT":
        if typ.breit_potential is None:
            raise ValueError("Missing Breit vector potential")
        data = typ.breit_potential.raw_value
        if data.ndim != 3 or data.shape[0] != 3 or data.shape[-1] != len(typ.mesh):
            raise ValueError("Invalid Breit radial array shape")
        block.DATA = data
    else:
        block.LOPT = typ.lopt if typ.lopt is not None else 0
        if name == "VECTOR-POTENTIAL" and block.LOPT() > 0:
            radial = typ.vector_potential
            if radial is None or radial.raw_value.shape != (2, len(typ.mesh)):
                raise ValueError("Missing or invalid Brooks vector potential")
            block.DATA = radial.raw_value


def orbital_section(scf, *, cluster=False):
    mode = scf.ORBPOL() or ""
    if mode.startswith("BROOKS"):
        return "VECTOR-POTENTIAL"
    if not cluster and scf.BREITINT():
        return "VECPOT-BREITINT"
    if mode.startswith("DMFT"):
        return "SELF-ENERGY"
    return None


class OrbitalPotentialSection(RepeatedPotentialSection):
    def _depends_on(self):
        return ["TYPES", "OCCUPATION"]

    def _update_atoms(self, atoms, io_data):
        types = io_data["types"]
        for block in self.values():
            number = block.TYPE()
            if not 1 <= number <= len(types):
                raise ValueError(f"{self.name} refers to unknown TYPE {number}")
            read_orbital_block(self.name, types[number - 1], block)

    def _set_from_atoms(self, atoms, io_data):
        self.clear()
        if (self.name == orbital_section(self._container.SCF_INFO)
                and io_data.has_converged_data(self._container)):
            for typ, number in io_data.types.unique_items():
                write_orbital_block(self.name, typ, self.add(), number)


class OrbitalPotentialSectionDefinition(PotSectionDefinition):
    repeated_class = OrbitalPotentialSection

    def __init__(self, name, **kwargs):
        members = [V("TYPE", int)]
        if name != "VECPOT-BREITINT":
            members.append(V("LOPT", int))
        if name != "SELF-ENERGY":
            members.append(V("DATA", OrbitalRadialArray(
                dtype=float, trivial_parsing=True, items_per_line=5,
                shape=(2, -1) if name == "VECTOR-POTENTIAL" else None,
                ends_with=re.compile(r"\n?={79}"), item_format="%22.14E", written_delimiter="",
            ), name_in_grammar=False, is_optional=name == "VECTOR-POTENTIAL"))
        members.append(SeparatorDefinition("=", length=79))
        super().__init__(name, members, has_hidden_members=True,
                         is_repeated=BaseDefinition.Repeated.LIST_SECTION,
                         is_optional=True, mandatory=False, **kwargs)
