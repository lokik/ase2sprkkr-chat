"""Shared declarative native KKRSPEC file specifications.

Each callback returns a filename or None when the file is not used.
"""


from pathlib import Path

from ..task_file import TaskFile


def input_inp(parameters):
    return "input.inp" if parameters.TASK.INPVER() == 0 else None


def struc_inp(parameters):
    return "struc.inp" if parameters.TASK.STRVER() == 0 else None


def _single_polarization(parameters):
    # BAND/SPLEED never enter the photon-polarization output branch.
    if parameters.TASK.TASK() in ("BAND", "SPLEED"):
        return True

    # NPOL selects the actual number of native outputs; POL_P specifies
    # the polarization orientation, not the number of calculated channels.
    # NPOL=0 (unpolarized/dichroism) and NPOL=3 (dichroism) use two.
    return str(parameters.SPEC_PH.NPOL()) not in ("0", "3")


_SPECTRUM_SUFFIXES = ("_data.spc", "_data_pol1.spc", "_data_pol2.spc")


def data_spc(parameters):
    return "{DATASET_ADSI}" + _SPECTRUM_SUFFIXES[0] if _single_polarization(parameters) else None


def data_pol1_spc(parameters):
    return None if _single_polarization(parameters) else "{DATASET_ADSI}" + _SPECTRUM_SUFFIXES[1]


def data_pol2_spc(parameters):
    return None if _single_polarization(parameters) else "{DATASET_ADSI}" + _SPECTRUM_SUFFIXES[2]


def infer_spec_outputs(result):
    """Infer exact optional native spectrum names when the input is absent."""
    if result.output_file is not None:
        output = Path(result.output_file).name
        if output.endswith("_SPEC.out"):
            dataset = output[:-len("_SPEC.out")]
            return tuple(dataset + suffix for suffix in _SPECTRUM_SUFFIXES)
    return ()


def annotate_spec_outputs(result, paths, declarations):
    """Describe selected spectra, not merely files having an SPC header."""
    spectra = sorted({path for path in paths if path.suffix.lower() == ".spc"})
    file_type = {"band": "band_spc", "spleed": "spleed_spc"}.get(result.task_name, "spc")
    if spectra and result.task_name == "spleed":
        parameters = result.input_parameters
        if ((parameters is not None and str(parameters.SPEC_EL.TYP()) == "0")
                or getattr(result, "spleed_intensity", None) is not None):
            file_type = None
    if file_type is not None:
        for index, path in enumerate(spectra, 1):
            yield path, TaskFile(path, type=file_type, scientific=True,
                                 result_name="SPC" if index == 1 else f"SPC_{index}")
    from ...outputs.file_provenance import match_result_declarations

    yield from match_result_declarations(
        Path(result.directory), declarations, tuple(path for path in paths if path.suffix.lower() != ".spc"),
    )


# One declaration shared by the KKRSPEC task family, not a second file plan.
SPEC_FILES = dict(
    input_files=(input_inp, struc_inp),
    output_files=("{DATASET_ADSI}_SPEC.out",
                  TaskFile("{DATASET_ADSI}.dos", collect=False,
                           info="Auxiliary DOS header written by KKRSPEC before SPECMAIN")),
    result_files=(data_spc, data_pol1_spc, data_pol2_spc),
    infer_output_files=infer_spec_outputs,
    annotate_result_files=annotate_spec_outputs,
)
