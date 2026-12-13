"""TAU section definition and scattering-path file options."""
import os

from ....common.configuration_expressions import Equal, Value
from ....common.grammar_types import Keyword, flag
from ....sprkkr.sprkkr_grammar_types import Site, AtomicType
from ...input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section
from ..shared.filenames import dataset_adsi, map_filename
from ..shared.identifiers import _FilenameString


def _bzint_default(option):
    return None if option._parent.CLUSTER() or option._parent.MOL() else "POINTS"


def TAU(directory: bool = False, *, bzint=_bzint_default, allowed_bzint=None, fixed_mol=None, nshlclu=None):
    """Create TAU with an optional directory and task-specific BZINT settings.

    A string allowed_bzint fixes BZINT; an iterable restricts its choices.
    fixed_mol fixes the molecular flag, if specified.
    """
    methods = {"POINTS": "special points method", "WEYL": "Weyl method", "CLUSTER": "Cluster method"}
    fixed_bzint = allowed_bzint if isinstance(allowed_bzint, str) else None
    if fixed_bzint is not None:
        allowed_bzint = (fixed_bzint,)
    if allowed_bzint is not None:
        methods = {name: methods[name] for name in allowed_bzint}
    members = [
        V("KKRMODE", Keyword("STANDARD", "TB", "IMPURITY", aliases={"TB-KKR": "TB"}), is_optional=True),
        V(
            "BZINT",
            Keyword(
                methods,
                description="""
The Weyl method (BZINT=WEYL) is a point sampling method using more or less ran-
dom points. The number of k-points used for the integration varies quadratically be-
tween 0.0 and ImE according to the imaginary part of the energy.

The special point method (BZINT=POINTS) uses a regular k-point grid with NKTAB
points. It is the standard method and gives a good compromise concerning accuracy
and efficiency. For BZINT=POINTS the parameter NKTAB will be adjusted to allow a
regular mesh.
""",
            ),
            is_required=allowed_bzint is not None,
            is_optional=True,
            default_value=bzint, fixed_value=fixed_bzint,
            is_always_added=True if fixed_bzint is not None else None,
            info="The mode of BZ-integration used for calculation of the scattering  path operator τ",
        ),
        V(
            "NKTAB",
            250,
            info="Number of points for the special points method",
            is_optional=True,
            description="For 2D problem, it serves only as default value for NKTABxD.",
        ),
        V(
            "NKTAB2D",
            int,
            Value("TAU.NKTAB", allow_dangerous=True),
            info="Number of points for the special points method for 2D region of 2D problem",
            is_optional=True,
            description="If it is not specified, NKTAB is used.",
        ),
        V(
            "NKTAB3D",
            int,
            Value("TAU.NKTAB", allow_dangerous=True),
            info="Number of points for the special points method for 3D region of 2D problem",
            is_optional=True,
            description="If it is not specified, NKTAB is used",
        ),
        V(
            "NKMIN",
            300,
            info="Minimal number of k-points used for Weyl integration",
            write_condition=Equal(Value("TAU.BZINT", allow_dangerous=True), "WEYL"),
        ),
        V(
            "NKMAX",
            500,
            info="Maximal number of k-points used for Weyl integration",
            write_condition=Equal(Value("TAU.BZINT", allow_dangerous=True), "WEYL"),
        ),
        V(
            "CLUSTER",
            flag,
            expert=False,
            info="""Do cluster type calculation.""",
            description="Cluster type calculation calculate τ by inverting the real space KKR matrix. "
            "Specify cluster center using IQCNTR or ITCNTR and its size using NSHLCLU or CLURAD.",
        ),
        V(
            "MOL", flag, False, fixed_value=fixed_mol,
            is_always_added=fixed_mol is True,
            expert=False,
            info="Cluster type calculation but for a molecular system. The system is specified as for CLUSTER.",
        ),
        V(
            "NSHLCLU", int, nshlclu,
            is_always_added=nshlclu is not None,
            is_expert=True,
            is_optional=True,
            info="Number of atomic shells around the central atom of a cluster",
        ),
        V("CLURAD", float, is_expert=True, is_optional=True, info="Radius of the cluster in multiples of ALAT."),
        V(
            "IQCNTR",
            Site.I,
            is_expert=True,
            is_optional=True,
            info="The center of the cluster is set at the site position with number IQCNTR of the specified basis.",
        ),
        V(
            "ITCNTR",
            AtomicType.I,
            is_expert=True,
            is_optional=True,
            info="The center of the cluster is set at one of the site positions that is occupied by the atomic type ITCNTR.",
        ),
    ]
    if directory:
        members += [
            V("TAUDIR", _FilenameString(), is_optional=True,
              value_mapping=_map_tau_filename, default_value=_tau_directory_default,
              info="Stored TAU directory; native default DATASET.tau.dir."),
            V("TAUPATH", _FilenameString(), is_optional=True,
              value_mapping=map_filename,
              info="Parent of TAUDIR; native default is current directory."),
        ]
    members.append(V("NLOUT", expert=3, info="Print the scattering-path matrix up to lmax=NLOUT."))
    return TauSection("TAU", members)


def WRTAU():
    return V("WRTAU", False, info="Write scattering-path matrices to the TAU directory.")


def RDTAU():
    return V("RDTAU", False, info="Reuse a compatible TAU directory, or calculate it if unavailable.")


def _tau_directory_default(option):
    """Make an absolute DATASET's implicit TAUDIR available for path mapping.

    Relative datasets keep SPR-KKR's ordinary omitted default. For an absolute
    prefix, writing TAUDIR explicitly prevents TAUPATH from being prepended to
    the newly relative DATASET prefix a second time.
    """
    control = option._parent._root.CONTROL
    dataset = control.DATASET()
    if not dataset or not os.path.isabs(dataset):
        return None
    return dataset_adsi(option._parent._root) + ".tau.dir"


def _map_tau_filename(option, value):
    """Render TAUDIR relative to TAUPATH, which is itself relative to cwd.

    Native SPR-KKR concatenates the two values. An absolute TAUDIR must
    therefore be made relative to its effective TAUPATH, rather than to cwd.
    """
    if not os.path.isabs(value):
        return value
    parent = option._parent.TAUPATH()
    if not parent or parent == ".":
        return map_filename(option, value)
    if not os.path.isabs(parent):
        directory = option._root.directory or os.curdir
        parent = os.path.join(directory, parent)
    return os.path.relpath(value, parent)


class TauSection(Section):
    """TAU Section of input parameters."""

    def set_from_atoms(self, section, atoms, io_data):
        """NKTAB[xD] values has to be set according to the type of the problem."""
        for i in (section.NKTAB, section.NKTAB2D, section.NKTAB3D, section.KKRMODE):
            i.clear_result()

        if atoms is not None:
            pbc = atoms.pbc.sum()
            # setting the dangerous value to the non-used options
            # prevents them to use its default values and so to be
            # writed to the output file
            if pbc == 3:
                section.NKTAB2D.result = section.NKTAB2D._create_dangerous_value(None)
                section.NKTAB3D.result = section.NKTAB3D._create_dangerous_value(None)
            else:
                section.NKTAB2D.result = section.NKTAB2D()
                section.NKTAB3D.result = section.NKTAB3D()
                section.NKTAB.result = section.NKTAB._create_dangerous_value(None)
                if not section.KKRMODE():
                    section.KKRMODE.result = "TB"
