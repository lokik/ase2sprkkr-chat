"""BSF input-parameters definition."""

import numpy as np
from functools import cache
from typing import Any, List, Optional

from ..task_file import TaskFile
from ...common.generated_configuration_definitions import GeneratedValueDefinition, Length
from ...common.configuration_expressions import Value, First, Equal, Greater, If, Not, And, Or
from ..expressions import RequestedTask
from ...common.grammar_types import Keyword, SetOf, Integer
from ...common.warnings import DataValidityError, DataValidityWarning
from ..input_parameters import InputSection, InputValue
from ...physics.lattice_data import bravais_number
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ._file_manifests import tau_file
from ._sections import CONTROL, CPA, ENERGY, MODE, SITES, STRCONST, TASK, TAU


EK = "EK"
KK = "KK"

EK_TASK_ITEMS = ("NK", "KPATH", "NKDIR", "KE")
KK_TASK_ITEMS = ("NK1", "NK2", "K1", "K2")


bsf_mode = Value("ENERGY.BSF_MODE")
EK_MODE = Equal(bsf_mode, EK)
KK_MODE = Not(EK_MODE)


class _BSFEnergyPoints(InputValue):
    """Notify when a user's explicit NE change leaves the requested BSF mode."""

    _requested_mode = staticmethod(
        If(RequestedTask("BSFEK"), EK, If(RequestedTask("BSFKK"), KK, None))
    )

    def stage(self, transaction, value, **kwargs):
        parameters = self._get_root_container()
        requested = self._requested_mode(parameters) if transaction.validation.why == "set" else None
        matched = requested is not None and bsf_mode(parameters) == requested
        changed = super().stage(transaction, value, **kwargs)
        if changed and matched:
            mode = bsf_mode(parameters)
            if mode != requested:
                transaction.validation.add(DataValidityWarning(
                    f"ENERGY.NE selects BSF-{mode}, although BSF-{requested} was requested"
                ))
        return changed


def _validate_bsf(
    parameters: Any, why: str
) -> Optional[List[DataValidityError]]:
    issues = []
    # The effective mode follows NE. The option setter reports a *transition*
    # away from the requested mode; validation must not repeat that warning.
    mode = bsf_mode(parameters)

    task = parameters["TASK"]
    incompatible = KK_TASK_ITEMS if mode == EK else EK_TASK_ITEMS
    incompatible = [name for name in incompatible if task[name].is_set()]
    if incompatible:
        issues.append(
            DataValidityError(
                f"TASK.{', TASK.'.join(incompatible)} cannot be used in BSF-{mode} mode. "
                 "The mode is chosen by setting number of energies in ENERGY.NE."
            )
        )

    if (why != "set" and mode == KK and all(task[name]() is not None for name in KK_TASK_ITEMS)
            and not any(task[name].is_dangerous() for name in ("KA", "K1", "K2"))):
        origin = task["KA"]()
        origin = np.zeros(3) if origin is None else np.asarray(origin).reshape(-1, 3)[0]
        first = np.asarray(task["K1"]()) - origin
        second = np.asarray(task["K2"]()) - origin
        if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)) or np.linalg.norm(np.cross(first, second)) == 0:
            issues.append(DataValidityError("K1 and K2 are endpoints relative to KA and must span a finite nondegenerate plane.", path=("TASK", "K1")))
    return issues or None


kpaths = {
    0: "Default short path: Γ-X / Γ-H (Bravais 13, 14)",
    1: "Full standard high-symmetry path (4, 11, 12, 13, 14)",
    2: "Reduced standard high-symmetry path (4, 11, 12, 13, 14)",
    3: "Short standard high-symmetry path (4, 11, 12, 13, 14)",
    4: "Short path: Γ-Y-T-Z / Γ-M / Γ-X-M / Γ-X / Γ-H-N-Γ (4, 11, 12, 13, 14)",
    5: "Selected path: Γ-X / K-Γ / Γ-X,Y,Z / Γ-L / Γ-H (4, 11, 12, 13, 14)",
    6: "Selected directions: Γ-Y / Γ-X,Y,Z (4, 13, 14)",
    7: "Selected paths: X-Γ + Γ-Y (4)",
    10: "Alternative FCC path with L-K branch (13)",
}

kpaths_full = {
    4: {
        "name": "orthorhombic primitive",
        "paths": {
            1: ("full standard path",
                "Γ-Σ-X-G-U-A-Z-Λ-Γ-∆-Y-H-T-B-Z + X-D-S-C-Y + U-P-R-E-T + S-Q-T"),
            2: ("reduced standard path",
                "Γ-Σ-X-G-U-A-Z-Λ-Γ-∆-Y-H-T-B-Z"),
            3: ("short standard path",
                "Γ-Σ-X-G-U-A-Z-Λ-Γ"),
            4: ("secondary standard path",
                "Γ-∆-Y-H-T-B-Z"),
            5: ("Γ-X direction",
                "Γ-Σ-X"),
            6: ("Γ-Y direction",
                "Γ-∆-Y"),
            7: ("X-Γ and Γ-Y directions",
                "X-Σ-Γ + Γ-∆-Y"),
        },
    },

    11: {
        "name": "hexagonal primitive",
        "paths": {
            1: ("full standard path",
                "Γ-Σ-M-T'-K-T-Γ-∆-A-R-L-S'-H-S-A + M-U-L + K-P-H"),
            2: ("reduced standard path",
                "Γ-Σ-M-T'-K-T-Γ-∆-A-R-L-S'-H-S-A"),
            3: ("short standard path",
                "Γ-Σ-M-T'-K-T-Γ-∆-A"),
            4: ("Γ-M direction",
                "Γ-Σ-M"),
            5: ("K-Γ direction",
                "K-T-Γ"),
        },
    },

    12: {
        "name": "cubic primitive",
        "paths": {
            1: ("full standard path",
                "Γ-∆-X-Y-M-V-R-Λ-Γ-Σ-M"),
            2: ("reduced standard path",
                "Γ-∆-X-Y-M-V-R-Λ-Γ"),
            3: ("short standard path",
                "Γ-∆-X-Y-M-V-R"),
            4: ("Γ-X-M path",
                "Γ-∆-X-Y-M"),
            5: ("three principal Γ-axis directions",
                "Γ-∆-X + Γ-∆-Y + Γ-∆-Z"),
        },
    },

    13: {
        "name": "cubic face-centered",
        "paths": {
            0: ("default path",
                "Γ-∆-X"),
            1: ("full standard path",
                "X-∆-Γ-Λ-L-Q-W-N-K-Σ-Γ + L-M-U-S-X-Z-W-B-U"),
            2: ("reduced standard path",
                "X-∆-Γ-Λ-L-Q-W-N-K-Σ-Γ"),
            3: ("short standard path",
                "X-∆-Γ-Λ-L"),
            4: ("Γ-X direction",
                "Γ-∆-X"),
            5: ("Γ-L direction",
                "Γ-Λ-L"),
            6: ("three principal Γ-axis directions",
                "Γ-∆-X + Γ-∆-Y + Γ-∆-Z"),
            10: ("alternative full path with L-K branch",
                 "X-∆-Γ-Λ-L + L-?-K + W-N-K-Σ-Γ + L-M-U-S-X-Z-W-B-U"),
        },
    },

    14: {
        "name": "cubic body-centered",
        "paths": {
            0: ("default path",
                "Γ-D-H"),
            1: ("full standard path",
                "Γ-D-H-G-N-Σ-Γ-Λ-P-F-H + N-D-P"),
            2: ("reduced standard path",
                "Γ-D-H-G-N-Σ-Γ-Λ-P-F-H"),
            3: ("short standard path",
                "Γ-D-H-G-N-Σ-Γ-Λ-P"),
            4: ("Γ-H-N-Γ path",
                "Γ-D-H-G-N-Σ-Γ"),
            5: ("Γ-H direction",
                "Γ-D-H"),
            6: ("three principal Γ-axis directions",
                "Γ-∆-X + Γ-∆-Y + Γ-∆-Z"),
        },
    },
}

def kpaths_for_atoms(atoms_or_bravais):
    bravais = bravais_number(atoms_or_bravais)
    paths = kpaths_full.get(bravais, {}).get('paths', {})
    return {
        number: label for number, label in paths.items()
    }



def _task_definition():

    no_kpath = Equal("TASK.KPATH", None)
    custom_path = And(EK_MODE, no_kpath)
    vectors_required = If(
        custom_path, "Please, specify either TASK.KPATH or TASK.KA and TASK.KE", False
    )

    def kpaths_cli_help(kpaths_full=kpaths_full, width=88):
        lines = [ ' Valid values for the given Bravais lattice',
                  ' ------------------------------------------',
                  '  ']

        for bravais, data in kpaths_full.items():
            lines.append(f"{bravais:2}:  {data['name']}")

            for kpath, (description, path) in data["paths"].items():
                prefix = f"    {kpath:2}  {description}"
                path_indent = " " * 8

                if len(prefix) + 2 + len(path) <= width:
                    lines.append(f"{prefix:<40}  {path}")
                else:
                    lines.append(prefix)
                    lines.append(f"{path_indent}{path}")

            lines.append("")

        lines.append(" other Bravais lattices require manual k-path settings")
        return "\n".join(lines).rstrip()

    out = TASK(
        "BSF",
        add=[
            V("NK", Integer(min=2), 300, condition=EK_MODE, info="total number of k-points"),
            V(
                "KPATH",
                Keyword(kpaths),
                condition=EK_MODE,
                info="Predefined path in k-space",
                description=kpaths_cli_help(),
                is_optional=True,
            ),
            V(
                "NKDIR",
                Length(
                    "KA",
                    "KE",
                    type=Integer(min=0, max=9),
                    resizable=True,
                ),
                condition=custom_path,
                info="Number of directions treated in k-spaces",
                is_optional=Not(custom_path),
                is_required=False,
            ),
            V(
                "KA",
                SetOf(float, length=3),
                condition=Or(KK_MODE, no_kpath),
                is_repeated=V.Repeated.NUMBERED_IF(EK_MODE),
                item_default=[0.0, 0.0, 0.0],
                info=(
                    "First k-vector segment in k-space in multiples of 2π/a and "
                    "rectangular coordinates with * = 1, ...,NKDIR"
                ),
                is_optional=Not(custom_path),
                is_required=vectors_required,
            ),
            V(
                "KE",
                SetOf(float, length=3),
                condition=custom_path,
                is_repeated="NUMBERED",
                item_default=[1.0, 1.0, 1.0],
                info=(
                    "Last k-vector segment in k-space in multiples of 2π/a and "
                    "rectangular coordinates with * = 1, ...,NKDIR"
                ),
                is_optional=Not(custom_path),
                is_required=vectors_required,
            ),
            V(
                "NK1",
                Integer(min=2),
                condition=KK_MODE,
                info="number of k-points along k1",
                is_optional=EK_MODE,
                is_required=KK_MODE,
            ),
            V(
                "NK2",
                Integer(min=2),
                condition=KK_MODE,
                info="number of k-points along k2",
                is_optional=EK_MODE,
                is_required=KK_MODE,
            ),
            V(
                "K1",
                SetOf(float, length=3),
                condition=KK_MODE,
                is_optional=EK_MODE,
                is_required=KK_MODE,
                info="First endpoint of the K-K region; native subtracts KA, then orthogonalizes the second direction.",
            ),
            V(
                "K2",
                SetOf(float, length=3),
                condition=KK_MODE,
                is_optional=EK_MODE,
                is_required=KK_MODE,
                info="Second endpoint of the K-K region; native subtracts KA and orthogonalizes relative to K1-KA.",
            ),
        ],
    )
    out['KPATH'].choices_for_atoms = kpaths_for_atoms

    return out


def _energy_definition():
    ne_default = If(RequestedTask("BSFEK"), (200,), (1,))
    energy = ENERGY(
        emin=(If(EK_MODE, -0.2, 0.7), "The energy at which the BSF mesh starts", None),
        emax=(If(KK_MODE, Value("ENERGY.EMIN"), -1.0),
              "The energy at which the BSF mesh ends",
              If(KK_MODE, Value("ENERGY.EMINEV"), None)),
        defaults={"GRID": If(EK_MODE, (3,), (0,)), "NE": ne_default, "ImE": 0.001},
        add=[
            GeneratedValueDefinition(
                "BSF_MODE", If(Greater(First("ENERGY.NE", fallback=First(ne_default)), 1), EK, KK),
                is_hidden=True,
            ),
        ],
    )
    energy.copy_member("NE", type=SetOf(Integer(min=1), min_length=1, max_length=2),
                       result_class=_BSFEnergyPoints)
    return energy


class BSFTaskSection(InputSection):
    def k_path_gui(self, atoms, *, parent=None):
        from ase2sprkkr.gui.k_path import k_path_gui

        out = k_path_gui(atoms, parent=parent)
        if out:
            self.KPATH.clear()
            self.set(out)


class BSFInputParametersDefinition(InputParametersDefinition):
    def task_definition_name(self, parameters):
        return "BSFEK" if bsf_mode(parameters) == EK else "BSFKK"

    def cache_files(self, parameters, directory):
        return (TaskFile(tau_file(parameters, directory), kind="directory"), *super().cache_files(parameters, directory))


    @classmethod
    def create_definition(cls):
        return bsf_definition()

@cache
def bsf_definition():
    """Return the single definition shared by BSF task views."""
    out = BSFInputParametersDefinition(
        "bsf",
        [
            CONTROL("BLOCHSF"),
            TAU,
            _task_definition(),
            _energy_definition(),
            MODE,
            STRCONST,
            CPA,
            SITES,
        ],
        info="BSF - Bloch spectral functions in the E-K or K-K plane",
        validators=_validate_bsf,
    )
    out["TASK"].result_class = BSFTaskSection
    return out


definition = BSFInputParametersDefinition
