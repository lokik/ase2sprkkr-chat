"""Field-induced XAS dichroism with externally supplied susceptibilities."""
import numpy as np
from ._filenames import dataset_adsi
from ...common.grammar_types import Integer, SetOf, real
from ...common.warnings import DataValidityError, only_complete
from ._file_manifests import resolve_file, xray_shell_label
from ._sections import CONTROL, TAU, MODE, CPA, STRCONST, ENERGY, TASK, SITES
from ..input_parameters_definitions import InputParametersDefinition as InputParameters, InputValueDefinition as V, InputSectionDefinition as Section
from ..task_definition import TaskDefinition


task = TaskDefinition("CHIXAS", supports={"3d", "2d"}, experimental=True, executable="kkrchi", mpi=False)


class ChixasInputParametersDefinition(InputParameters):
    """CHIXAS definition with the source-defined XAS output families."""

    def result_files(self, parameters, directory):
        files = list(super().result_files(parameters, directory))
        dataset = dataset_adsi(parameters)
        shell = xray_shell_label(parameters.TASK.CL())
        prefix = f"{dataset}_*"
        spectrum = f"{prefix}_{shell}"

        files.append(resolve_file(directory, f"{spectrum}.rat"))
        files.extend(resolve_file(directory, f"{prefix}_{kind}.pol")
                     for kind in ("ss", "ls", "sl", "ll"))
        files.extend(resolve_file(directory, f"{spectrum}_spec_{kind}")
                     for kind in ("0", "s", "o", "sr"))
        files.extend(resolve_file(directory, f"{spectrum}_{kind}.rat")
                     for kind in ("SSZ", "SSX", "SST", "LLZ", "LLX", "LLT", "TOT"))

        return tuple(files)

    def output_files(self, parameters, directory):
        """Preserve the historical output order; mark diagnostic dumps auxiliary."""
        files = list(self.result_files(parameters, directory))
        files.extend(super().output_files(parameters, directory))
        print_level = parameters.TASK.PRINT()
        if print_level is None:
            print_level = parameters.CONTROL.PRINT()
        if print_level >= 1:
            files.append(resolve_file(directory, f"{dataset_adsi(parameters)}_*_GG.dat"))
        return tuple(files)


def definition():
    energy = ENERGY(ne_min=2, emax=4.0, emax_info="Upper spectral energy in Ry; explicit ASE choice.",
                    grid=3, ne=180, ime=0.01)
    schema = ChixasInputParametersDefinition(
        task.name.lower(),
        [CONTROL("CHIXAS"), TAU(), MODE(), CPA(), STRCONST(), energy,
            Section("SCF", [V("FULLPOT", False)], is_optional=True, is_expert=True),
            TASK("CHIXAS", add=[
                V("ITXRAY", Integer(min=1), 1, info="Absorbing atom type; native key is ITXRAY, not IT."),
                V("CL", str, "2P", info="Initial core shell."),
                V("NEF", SetOf(real, min_length=1), is_repeated="NUMBERED", is_optional=True,
                  info="NEF1, NEF2, ...: l-resolved DOS at EF for every potential type; must match native normalization."),
                V("CHISPN", SetOf(real, min_length=1), is_optional=True, info="Per-type spin susceptibility in 10^-6 cm^3/mol."),
                V("CHIVV", SetOf(real, min_length=1), is_optional=True, info="Per-type total orbital susceptibility in 10^-6 cm^3/mol; split equally between spins."),
                V("ABSUNIT", False, info="Use absolute absorption units."),
                V("PRINT", Integer(min=0), is_optional=True, info="Native CHIXAS print control."),
            ]), SITES()],
        validators=_validate_chixas,
        info="Field-induced magnetic circular dichroism in XAS",
        description="Serial periodic ASA FREL CHIXAS with supplied NEF, CHISPN and CHIVV for every potential type. "
                    "Input-only validation cannot establish agreement with the potential or DOS normalization. "
                    "Spin-resolved orbital input, restart and TAU cache workflows are outside this audit."
    )
    return schema


@only_complete
def _validate_chixas(p):
    if p.MODE.MODE() in ("NREL", "SREL", "SP-SREL"):
        yield DataValidityError("This CHIXAS definition covers FREL only.")
    if p.SCF.FULLPOT():
        yield DataValidityError("Native RSP does not support CHIXAS with FULLPOT.")
    if p.TAU.BZINT() != "POINTS":
        yield DataValidityError("This CHIXAS definition requires BZINT=POINTS.")
    if p.ENERGY.GRID().tolist() != ["3"] or len(p.ENERGY.NE()) != 1 or p.ENERGY.NE()[0] < 2 or p.ENERGY.SPLITSS():
        yield DataValidityError("Use one GRID=3 spectral mesh with NE>=2, without SPLITSS.")
    if not np.isfinite(p.ENERGY.ImE()) or p.ENERGY.ImE() <= 0:
        yield DataValidityError("ImE must be finite and positive.")
    t = p.TASK
    spin, orbital, dos = t.CHISPN(), t.CHIVV(), t.NEF(all_values=True)
    if spin is None or orbital is None or dos is None:
        yield DataValidityError("CHISPN, CHIVV and numbered NEF arrays are required; supply physical data for every type.")
    else:
        count = len(spin)
        if len(orbital) != count or len(dos) != count:
            yield DataValidityError("CHISPN, CHIVV and NEF1..NEFn must cover the same contiguous type count.")
        if t.ITXRAY() > count:
            yield DataValidityError("ITXRAY exceeds the supplied type count.")
        if not np.all(np.isfinite(spin)) or not np.all(np.isfinite(orbital)) or not all(np.all(np.isfinite(row)) for row in dos):
            yield DataValidityError("Susceptibilities and NEF must be finite")
        if any(np.any(row < 0) for row in dos):
            yield DataValidityError("NEF must be nonnegative.")

