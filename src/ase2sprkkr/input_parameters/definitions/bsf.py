"""BSF input-parameters definition."""

import numpy as np

from ...common.configuration_definitions import switch
from ...common.configuration_expressions import Value, First, Equal, Greater, If
from ...common.dangerous_values import DangerousValue
from ...common.generated_configuration_definitions import Length
from ...common.grammar_types import Keyword, SetOf, Integer
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ...sprkkr.bsf import BSFEK, BSFKK
from ..expressions import RequestedTask
from ..input_parameters import InputSection
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from .shared.bsf_kpaths import kpaths, kpaths_full, kpaths_for_atoms, kpaths_cli_help
from .sections import CONTROL, CPA, ENERGY, MODE, SITES, STRCONST, TASK, TAU


# Native BSF selects E-K mode when the energy mesh has more than one point.
ek_mode = Greater(First("ENERGY.NE", fallback=1), 1)


def _validate_bsf_mode(option, why):
    if why != "set" or not option.is_being_edited():
        return
    parameters = option._root
    requested = parameters.requested_task_name
    if requested and (current := parameters.task_name) != requested:
        return DataValidityWarning(
            f"ENERGY.NE selects {current}, although {requested} was requested"
        )


def _BSF_ENERGY():
    # NE itself selects the mode, so only its initial default depends on
    # the requested task. The other defaults follow the actual NE.
    requested_ek = RequestedTask(BSFEK)
    energy = ENERGY(
        allow_single_point=True,
        emin=If(ek_mode, -0.2, 0.7),
        emax=If(ek_mode, -1.0, Value("ENERGY.EMIN")),
        emaxev=If(ek_mode, None, Value("ENERGY.EMINEV")),
        emin_info="The energy at which the BSF mesh starts",
        emax_info="The energy at which the BSF mesh ends",
        grid=If(ek_mode, 3, 0),
        ne=If(requested_ek, 200, 1),
        ime=0.001,
    )
    energy["NE"].validators += (_validate_bsf_mode,)
    return energy


class KPathValueDefinition(V):
    choices_for_atoms = staticmethod(kpaths_for_atoms)


class BSFTaskSection(InputSection):
    def k_path_gui(self, atoms, *, parent=None):
        from ase2sprkkr.gui.k_path import k_path_gui

        if path := k_path_gui(atoms, parent=parent):
            self.set(KPATH=None, **path)

    @staticmethod
    @only_complete
    def _validate_kk_geometry(task):
        if ek_mode(task):
            return
        ka = task["KA"](unpack=False)
        k1, k2 = (task[name](allow_dangerous=False) for name in ("K1", "K2"))
        if isinstance(ka, DangerousValue) or k1 is None or k2 is None:
            return
        origin = ka if ka is not None else 0
        directions = np.asarray([k1, k2]) - origin
        if not np.all(np.isfinite(directions)) or not np.any(np.cross(*directions)):
            return DataValidityError(
                "K1 and K2 are endpoints relative to KA and must span a finite nondegenerate plane.",
                path=("TASK",),
            )


def _BSF_TASK():
    no_kpath = Equal(Value("TASK.KPATH", allow_dangerous=True), None)
    vectors_required = "Please, specify either TASK.KPATH or TASK.KA and TASK.KE"

    out = TASK(
        "BSF",
        add=list(switch(
            ek_mode,
            equivalence=[("KA_EK", "KA_KK")],
            values={
                True: [
                    V("NK", Integer(min=2), 300, info="total number of k-points"),
                    KPathValueDefinition(
                        "KPATH",
                        Keyword(kpaths),
                        info="Predefined path in k-space",
                        description=kpaths_cli_help(),
                        is_optional=True,
                    ),
                    V(
                        "NKDIR",
                        Length("KA_EK", "KE", type=Integer(min=1, max=9), resizable=True),
                        condition=no_kpath,
                        info="Number of segments in the custom k-path",
                    ),
                    V(
                        ("KA_EK", "KA"),
                        SetOf(float, length=3),
                        written_name="KA",
                        condition=no_kpath,
                        is_repeated="NUMBERED",
                        item_default=[0.0, 0.0, 0.0],
                        info="Start of each E-k path segment in Cartesian coordinates in units of 2π/a",
                        is_required=vectors_required,
                    ),
                    V(
                        "KE",
                        SetOf(float, length=3),
                        condition=no_kpath,
                        is_repeated="NUMBERED",
                        item_default=[1.0, 1.0, 1.0],
                        info=(
                            "End of each E-k path segment in Cartesian coordinates in units of 2π/a"
                        ),
                        is_required=vectors_required,
                    ),
                ],
                False: [
                    V(
                        ("KA_KK", "KA"),
                        SetOf(float, length=3),
                        written_name="KA",
                        info="Origin of the K-K plane in Cartesian coordinates in units of 2π/a",
                        is_optional=True,
                    ),
                    V("NK1", Integer(min=2), info="number of k-points along k1"),
                    V("NK2", Integer(min=2), info="number of k-points along k2"),
                    V(
                        "K1",
                        SetOf(float, length=3),
                        info="First endpoint of the K-K region; native subtracts KA, then orthogonalizes the second direction.",
                    ),
                    V(
                        "K2",
                        SetOf(float, length=3),
                        info="Second endpoint of the K-K region; native subtracts KA and orthogonalizes relative to K1-KA.",
                    ),
                ],
            },
        )),
    )
    out.result_class = BSFTaskSection
    out.validators += (BSFTaskSection._validate_kk_geometry,)
    return out


def definition():
    """Construct the schema shared by both registered BSF tasks."""
    return InputParametersDefinition(
        "bsf",
        [
            CONTROL("BLOCHSF"),
            TAU(directory=True),
            _BSF_TASK(),
            _BSF_ENERGY(),
            MODE(),
            STRCONST(),
            CPA(),
            SITES(),
        ],
        info="BSF - Bloch spectral functions in the E-K or K-K plane",
        task_name=If(ek_mode, BSFEK, BSFKK),
        assignment_priority=("ENERGY", "NE"),
    )
