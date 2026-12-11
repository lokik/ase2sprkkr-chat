"""Torque input-parameter definition."""

import numpy as np
from ...common.grammar_types import SetOf
from ...common.warnings import DataValidityError, only_complete
from ._sections import TASK, CONTROL, TAU, ENERGY, SITES, STRCONST, MODE
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition


def _torque_mode_warning_condition(option, why):
    return (
        "Torque task does not support SREL (scalar relativity without spin) or "
        "NREL (no relativity at all) MODE. Please change SCF.MODE, or "
        "the computation will fail."
        if option() in ("SREL", "NREL")
        else None
    )


def _torque_nonmag_warning_condition(option, why):
    return (
        "Torque task does not support non-magnetic computation. Please disable "
        "CONTROL.NONMAG, or the computation will fail."
        if option()
        else None
    )


@only_complete
def _validate_torque(parameters):
    for name in ("THETAQ", "PHIQ"):
        if not np.isfinite(parameters.TASK[name]()).all():
            return DataValidityError("TORQUE axis angles must be finite.")
    if parameters.ENERGY.SPLITSS() or len(parameters.ENERGY.GRID()) != 1 or len(parameters.ENERGY.NE()) != 1:
        return DataValidityError("TORQUE uses only the first energy path; split contours are not supported.")
    return None



task = TaskDefinition(
    "TORQUE",
    supports={"3d", "2d"},
    executable="kkrgen",
    mpi=True,
)


def definition():
    schema = InputParametersDefinition(
        task.name.lower(),
        [
            CONTROL("TORQUE"),
            TAU(),
            MODE(warning_condition=_torque_mode_warning_condition),
            STRCONST(),
            ENERGY(grid=8, ne=36),
            TASK("TORQUE", add=[
                V("THETAQ", SetOf(float, min_length=1), [90.0], info="Polar angles of the torque axis per site, in degrees."),
                V("PHIQ", SetOf(float, min_length=1), [90.0], info="Azimuthal angles of the torque axis per site, in degrees."),
            ]),
            SITES(),
        ],
        info="TORQUE",
        validators=_validate_torque,
        description="Requires a potential with rotated moments (KMROT=1 or 2), with torque axes perpendicular to them. Native repeats the final angle for remaining sites.",
    )
    schema["CONTROL"]["NONMAG"].warning_condition = _torque_nonmag_warning_condition
    return schema
