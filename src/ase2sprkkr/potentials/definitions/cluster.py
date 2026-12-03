"""Grammar for native SPR-KKR embedded-cluster potential files.

The format follows CLUPOTRD/CLUPOTWR in the SPR-KKR sources.  In particular,
cluster site/type numbers and host site numbers are *different* namespaces.
A cluster potential is not a periodic potential with extra atomic sites.
"""

from ...common.grammar_types import Array, Keyword, LineString, Sequence, Table, line_string
from ..potential_definitions import (
    PotSectionDefinition,
    PotValueDefinition as V,
    PotentialDefinition,
    Separator,
)
from ..cluster_potentials import EmbeddedPotential
from .sections import ChargeSectionDefinition, PotentialSectionDefinition, TypesSectionDefinition, MomentsSectionDefinition
from .sections.scf_info import ScfInfoSectionDefinition
from .sections.global_system_parameter import GlobalSystemParameterDefinition
from .sections.core_states import CoreStatesSectionDefinition
from .sections.orbital import OrbitalPotentialSectionDefinition
from .sections.mesh_information import MeshInformationSectionDefinition
from .sections.occupation import occupation_count_matches


def _has_table_rows(root, section_name):
    """Suppress absent optional native tables, including their default headers.

    The section defaults (e.g. MESH-TYPE EXPONENTIAL) alone do not
    constitute a valid native section: the parser requires at least one row.
    """
    data = getattr(root, section_name).DATA()
    return data is not None and len(data) > 0


def _occupation_count_matches(row):
    """NOQCLU must equal the number of (ITCLU, concentration) pairs."""
    return occupation_count_matches(row[1], row[2], field="NOQCLU")


class ClusterPotentialDefinition(PotentialDefinition):
    """Definition of the separate POTFIL_CLU format."""

    result_class = EmbeddedPotential
    configuration_type_name = "CLUSTER POTENTIAL FILE"

    def _generic_info(self):
        return "Definition of the SPR-KKR embedded-cluster potential format"


def _definition():
    sections = []

    def section(name, values=None, *, cls=PotSectionDefinition, **kwargs):
        result = cls(name, *([values] if values is not None else []), **kwargs)
        sections.append(result)
        return result

    # The cluster header has neither PACKAGE nor FORMAT, unlike POTFIL.
    section(
        "HEADER",
        [
            Separator(),
            V("HEADER", line_string, "SPR-KKR cluster potential"),
            Separator(),
            V("TITLE", line_string, "Embedded cluster"),
            V("SYSTEM", line_string, "Cluster in a reference host"),
        ],
        name_in_grammar=False,
    )
    section(
        "GLOBAL SYSTEM PARAMETER",
        cls=GlobalSystemParameterDefinition,
        cluster=True,
    )

    # Share the periodic SCF fields with native CLUPOT-specific overrides.
    section("SCF-INFO", cls=ScfInfoSectionDefinition, cluster=True)

    # The cluster file contains only the dimensionality/type of the
    # lattice.  All lattice vectors belong to the separate host POTFIL.
    section(
        "LATTICE",
        [
            V("SYSDIM", Keyword("3D", "2D", trim=True)),
            V("SYSTYPE", Keyword("BULK", "LIV", "LIR", "EMBEDDED-CLUSTER", trim=True)),
        ],
        has_hidden_members=True,
    )

    # N5VEC(1:5) identifies a lattice translation, IQ is the host basis
    # index, and (QX,QY,QZ) are printed for information only.  The
    # translations, IQ and optional shifts are the authoritative geometry.
    section(
        "SITES",
        [
            V("DESCRIPTION", line_string, "positions of cluster sites", name_in_grammar=False),
            V(
                "DATA",
                Table(
                    {
                        "N5VEC1": int,
                        "N5VEC2": int,
                        "N5VEC3": int,
                        "N5VEC4": int,
                        "N5VEC5": int,
                        "IQ": int,
                        "QX": float,
                        "QY": float,
                        "QZ": float,
                    },
                    numbering="IQCLU",
                    free_header=True,
                ),
                name_in_grammar=False,
            ),
        ],
        has_hidden_members=True,
    )
    section(
        "SHIFTS",
        [
            V(
                "DESCRIPTION",
                line_string,
                "shift from original lattice site positions",
                name_in_grammar=False,
            ),
            V("SHIFT", False, is_optional=True),
            V(
                "DATA",
                Table({"DQX": float, "DQY": float, "DQZ": float},
                      numbering="IQCLU", free_header=True, named_result=True),
                name_in_grammar=False,
            ),
        ],
        has_hidden_members=True,
    )
    section(
        "FORCES",
        [
            V("DESCRIPTION", line_string, "forces acting on the cluster atoms", name_in_grammar=False),
            V(
                "DATA",
                Table({"FQX": float, "FQY": float, "FQZ": float},
                      numbering="IQCLU", free_header=True, named_result=True),
                name_in_grammar=False,
                is_required=False,
            ),
        ],
        has_hidden_members=True,
        is_optional=True,
        write_condition=lambda root: _has_table_rows(root, "FORCES"),
    )
    section(
        "OCCUPATION",
        [
            V(
                "DATA",
                Table(
                    {
                        "IMQCLU": int,
                        "NOQCLU": int,
                        "ITCLU CONC": Array(Sequence(int, float), as_list=tuple),
                    },
                    numbering="IQCLU",
                    free_header=True,
                    row_condition=_occupation_count_matches,
                ),
                name_in_grammar=False,
            )
        ],
        has_hidden_members=True,
    )
    # CLUPOTWR prints GLOBAL indices (NQHOST + IQCLU), not 1..NQCLU.
    section(
        "MAGNETISATION DIRECTION",
        [
            V("DESCRIPTION",
              LineString(condition=lambda value: value.upper().split() != ["IQ", "QMTET", "QMPHI"]),
              "Initial cluster magnetisation directions",
              name_in_grammar=False, is_optional=True,
              write_condition=lambda option: option._get_root_container().SCF_INFO.SCFSTATUS() == "START"),
            V(
                "DATA",
                Table(
                    {"IQ": int, "QMTET": float, "QMPHI": float},
                ),
                name_in_grammar=False,
            ),
        ],
        has_hidden_members=True,
    )

    # Native global mesh IDs, including possible references to host meshes.
    section(
        "MESH INFORMATION",
        cls=MeshInformationSectionDefinition,
        cluster=True,
        is_optional=True,
        write_condition=lambda root: _has_table_rows(root, "MESH_INFORMATION"),
    )

    # TYPES are locally numbered ITCLU = 1..NTCLU, while TYPE entries in
    # radial sections carry the global identifier NTHOST + ITCLU.
    section("TYPES", cls=TypesSectionDefinition)
    section("POTENTIAL", cls=PotentialSectionDefinition, cluster=True)
    section("CHARGE", cls=ChargeSectionDefinition, cluster=True)
    section("MOMENTS", cls=MomentsSectionDefinition, cluster=True)

    # CLUPOTWR emits optional Brooks orbital-polarization and DMFT blocks.
    for name in ("VECTOR-POTENTIAL", "SELF-ENERGY"):
        section(name, cls=OrbitalPotentialSectionDefinition, cluster=True)
    section("CORE STATES", cls=CoreStatesSectionDefinition)

    return ClusterPotentialDefinition(sections)


cluster_definition = _definition()
"""Native CLUPOTRD/CLUPOTWR embedded-cluster potential grammar."""
