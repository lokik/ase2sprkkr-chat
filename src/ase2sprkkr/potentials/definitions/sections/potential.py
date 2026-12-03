"""Shared native spherical and FULLPOT radial sections."""

import re
from ...potential_definitions import PotSectionDefinition, PotValueDefinition as V
from ...potential_sections import AtomicTypePotentialSection
from ....common.configuration_definitions import SeparatorDefinition, BaseDefinition
from ....common.grammar import line_end
from ....common.grammar_types import Integer, NumpyArray


class RadialBlockDefinition(PotSectionDefinition):
    custom_class = None
    write_last_delimiter = False


def radial_array(end):
    return NumpyArray(dtype=float, trivial_parsing=True, shape=(2, -1),
                      items_per_line=5, separate_rows=True,
                      ends_with=re.compile(end), item_format="%22.14E", written_delimiter="")


class RadialSections(AtomicTypePotentialSection):
    """Native FULLPOT harmonics use shared type-level NLMFPT and active LM indices."""

    @property
    def _charge(self):
        return self.property_name == "charge"

    def read_data(self, typ, block):
        super().read_data(typ, block)
        fp = block.FULLPOT
        if fp.NFP() is None:
            return
        limit = fp.NLMFPT()
        coefficients = {row.LM(): row.DATA() for row in fp.COEFFICIENTS.values()}
        offset = 0 if self._charge else 1
        if (len(coefficients) != len(fp.COEFFICIENTS)
                or len(coefficients) + offset != fp.NFP()
                or any(not 1 + offset <= lm <= limit for lm in coefficients)
                or (self._charge and 1 not in coefficients)):
            raise ValueError("Invalid FULLPOT NFP/LM records")
        if typ.nlmfpt is not None and typ.nlmfpt != limit:
            raise ValueError("POTENTIAL and CHARGE disagree on NLMFPT")
        typ.nlmfpt = limit
        getattr(typ, self.property_name).fullpot = coefficients

    def write_data(self, typ, block, number):
        radial = getattr(typ, self.property_name)
        mesh = typ.mesh
        fullpot = self._container.SCF_INFO.FULLPOT()
        cluster = self._definition.cluster
        if fullpot and mesh.fullpot is None:
            raise ValueError("FULLPOT radial data require FULLPOT mesh information")
        top = mesh.fullpot.jrcri if fullpot else len(mesh)
        spherical = len(mesh) if cluster and self._charge else top
        if radial.raw_value.shape != (2, spherical):
            raise ValueError(f"Invalid {self.property_name} radial array shape")
        block.TYPE = number
        block.DATA = radial.raw_value
        if not fullpot:
            if radial.fullpot is not None:
                raise ValueError("FULLPOT radial data with FULLPOT disabled")
            return

        coefficients = radial.fullpot
        if coefficients is None or typ.nlmfpt is None:
            raise ValueError("Missing FULLPOT radial data")
        offset = 0 if self._charge else 1
        length = top if self._charge else top - mesh.fullpot.jrns + 1
        if (any(not 1 + offset <= lm <= typ.nlmfpt or data.shape != (2, length)
                for lm, data in coefficients.items())
                or (self._charge and 1 not in coefficients)):
            raise ValueError("Invalid FULLPOT harmonic data")
        if (typ.potential.fullpot is not None and typ.charge.fullpot is not None
                and typ.charge.fullpot.keys() != typ.potential.fullpot.keys() | {1}):
            raise ValueError("POTENTIAL and CHARGE disagree on active FULLPOT harmonics")
        fp = block.FULLPOT
        fp.NFP = len(coefficients) + offset
        fp.NLMFPT = typ.nlmfpt
        for lm, data in sorted(coefficients.items()):
            row = fp.COEFFICIENTS.add()
            row.LM = lm
            row.DATA = data


class PotentialsSection(RadialSections):
    property_name = "potential"
    property_label = "radial potential"


class PotentialSectionDefinition(RadialBlockDefinition):
    repeated_class = PotentialsSection
    write_last_delimiter = True

    def __init__(self, name="POTENTIAL", *, cluster=False, **kwargs):
        self.cluster = cluster
        charge = name == "CHARGE"
        fp = RadialBlockDefinition(
            "FULLPOT",
            [
                *([SeparatorDefinition("-", length=79)] if charge else []),
                V("NFP", Integer(min=1)),
                V("NLMFPT", Integer(min=1)),
                RadialBlockDefinition(
                    "COEFFICIENTS",
                    [V("LM", Integer(min=1)),
                     V("DATA", radial_array(r"\n?(?:LM[ \t]+|={79})"), name_in_grammar=False)],
                    name_in_grammar=False, is_optional=True,
                    is_repeated=BaseDefinition.Repeated.LIST_SECTION,
                    repeated_delimiter=line_end,
                ),
            ],
            name_in_grammar=False, is_optional=True,
        )
        super().__init__(name, [
            V("TYPE", Integer(min=1)),
            V("DATA", radial_array(r"\n?(?:={79}|-{79}|NFP[ \t]+)"), name_in_grammar=False),
            fp,
            SeparatorDefinition("=", length=79),
        ], has_hidden_members=True, is_optional=True,
            is_repeated=BaseDefinition.Repeated.LIST_SECTION, **kwargs)


section = PotentialSectionDefinition
