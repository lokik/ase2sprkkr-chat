"""BSF input-parameters definition."""

import numpy as np

from ...common.configuration_definitions import switch
from ...common.generated_configuration_definitions import Length
from ...common.configuration_expressions import Value, First, Equal, Greater, If
from ..expressions import RequestedTask
from ...common.grammar_types import Keyword, SetOf, Integer
from ...sprkkr.bsf import BSFEK, BSFKK
from ...common.warnings import DataValidityError, DataValidityWarning
from ..input_parameters import InputSection
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ._bsf_kpaths import kpaths, kpaths_full, kpaths_for_atoms, kpaths_cli_help
from ._sections import CONTROL, CPA, ENERGY, MODE, SITES, STRCONST, TASK, TAU


ek_mode = Greater(First("ENERGY.NE", fallback=1), 1)


def _validate_bsf_mode(option, why):
    if why != "set" or not option.is_being_edited():
        return
    parameters = option._get_root_container()
    requested = parameters.requested_task_name
    current = parameters.task_name
    if requested and current != requested:
        return DataValidityWarning(
            f"ENERGY.NE selects {current}, although {requested} was requested"
        )


def _ENERGY():
    energy = ENERGY(
        emin=(If(ek_mode, -0.2, 0.7), "The energy at which the BSF mesh starts", None),
        emax=(If(ek_mode, -1.0, Value("ENERGY.EMIN")),
              "The energy at which the BSF mesh ends",
              If(ek_mode, None, Value("ENERGY.EMINEV"))),
        defaults={"GRID": If(ek_mode, (3,), (0,)),
                  "NE": If(RequestedTask(BSFEK), (200,), (1,)), "ImE": 0.001},
    )
    energy.copy_member(
        "NE", type=SetOf(Integer(min=1), min_length=1, max_length=2),
        validators=_validate_bsf_mode,
    )
    return energy


class BSFTaskSection(InputSection):
    def k_path_gui(self, atoms, *, parent=None):
        from ase2sprkkr.gui.k_path import k_path_gui

        if path := k_path_gui(atoms, parent=parent):
            self.set(KPATH=None, **path)

    @staticmethod
    def _validate_kk_geometry(task, why):
        if why == "set" or ek_mode(task):
            return
        vectors = (task["KA"], task["K1"], task["K2"])
        if any(vector.is_dangerous() for vector in vectors):
            return
        ka, k1, k2 = (vector() for vector in vectors)
        if k1 is None or k2 is None:
            return
        origin = ka if ka is not None else 0
        directions = np.asarray([k1, k2]) - origin
        if not np.all(np.isfinite(directions)) or not np.any(np.cross(*directions)):
            return DataValidityError(
                "K1 and K2 are endpoints relative to KA and must span a finite nondegenerate plane.",
                path=("TASK",),
            )


def _TASK():
    no_kpath = Equal("TASK.KPATH", None)
    vectors_required = "Please, specify either TASK.KPATH or TASK.KA and TASK.KE"

    out = TASK(
        "BSF",
        add=list(switch(
            ek_mode,
            equivalence=[("KA_EK", "KA_KK", "NKDIR")],
            values={
                True: [
                    V("NK", Integer(min=2), 300, info="total number of k-points"),
                    V(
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
    out["KPATH"].choices_for_atoms = kpaths_for_atoms
    out.result_class = BSFTaskSection
    out.validators += (BSFTaskSection._validate_kk_geometry,)
    return out


class BSFInputParametersDefinition(InputParametersDefinition):
    def task_definition_name(self, parameters):
        return BSFEK if ek_mode(parameters) else BSFKK

    @classmethod
    def create_definition(cls):
        """Construct the schema shared by both registered BSF tasks."""
        return cls(
            "bsf",
            [
                CONTROL("BLOCHSF"),
                TAU(directory=True),
                _TASK(),
                _ENERGY(),
                MODE,
                STRCONST,
                CPA,
                SITES,
            ],
            info="BSF - Bloch spectral functions in the E-K or K-K plane",
            assignment_priority=("ENERGY", "NE"),
        )


definition = BSFInputParametersDefinition
