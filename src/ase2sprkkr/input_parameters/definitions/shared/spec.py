"""Common native KKRSPEC SPEC_INPUT sections and runtime behavior."""

from ....common.configuration_expressions import Equal
from ....common.grammar_types import Integer, SetOf, DefKeyword, Keyword, Range, flag
from ....sprkkr.sprkkr_grammar_types import Site
from ...input_parameters_definitions import (
    InputValueDefinition as V,
    InputSectionDefinition as Section,
)
from ...task_definition import TaskDefinition
from ...task_file import TaskFile
from ...tasks.shared.spec_files import spec_result_files, infer_spec_outputs, annotate_spec_outputs
from ..sections import CONTROL, TAU, ENERGY, SITES


def spec_task(name, *, experimental=True, output_reader="SPEC", extra_output_files=()):
    """Declare one native KKRSPEC task without constructing its IPD."""
    return TaskDefinition(
        name, supports={"3d", "2d"}, experimental=experimental,
        executable="kkrspec", mpi=False, output_reader=output_reader,
        input_files=(TaskFile("input.inp", condition=Equal("TASK.INPVER", 0)),
                     TaskFile("struc.inp", condition=Equal("TASK.STRVER", 0))),
        result_files=(TaskFile(spec_result_files),),
        output_files=("{DATASET_ADSI}_SPEC.out",
                      TaskFile("{DATASET_ADSI}.dos", collect=False,
                               info="Auxiliary DOS header written by KKRSPEC before SPECMAIN"),
                      *extra_output_files),
        infer_output_files=infer_spec_outputs,
        annotate_result_files=annotate_spec_outputs,
    )


def SPEC_ENERGY(*, eminev=-8.0, emaxev=5.0, ne=300,
                imv_ini_ev=0.05, imv_fin_ev=2.0,
                emin_info="Minimum of the energy window in Ry (absolute energy)",
                emax_info="Maximum of the energy window in Ry (absolute energy)", **kwargs):
    """The energy mesh and optical potentials shared by SPEC_INPUT."""
    energy = ENERGY(
        contour_initialization="optional",
        eminev=eminev, emaxev=emaxev, grid=1, ne=ne,
        emin_info=emin_info, emax_info=emax_info,
        add=[
            V("EWORK_EV", 4.2, info="Work function in eV."),
            V("IMV_INI_EV", imv_ini_ev, info="Imaginary part of the potential in eV (initial state)"),
            V("IMV_FIN_EV", imv_fin_ev, info="Imaginary part of the potential in eV (final state)"),
        ],
        **kwargs,
    )
    # SPEC_INPUT reconstructs the equidistant energies from NE and the bounds.
    energy.copy_member("GRID", fixed_value=["1"])
    return energy


def spec_sections(task, *, energy=None, photon=True, theta=0., phi=0., spol=2):
    """Build fresh shared sections before constructing the task-specific IPD."""
    return {section.name: section for section in _spec_sections(task, energy, photon, theta, phi, spol)}


def _spec_sections(task, energy, photon, theta, phi, spol):
    yield CONTROL(task)
    yield TAU()
    yield SPEC_ENERGY() if energy is None else energy
    yield SITES(nl=4)
    yield Section(
        "TASK",
        [
            V(
                "TASK",
                DefKeyword(task),
                is_required=True,
                is_optional=False,
                name_in_grammar=False,
                info="Type of the calculation",
            ),
            V("IQ_AT_SURF", Site.I, 1),
            V("MILLER_HKL", SetOf(int, length=3), [0, 0, 1]),
            V("CRYS_VECS", False, info="Presence disables primitive crystal vectors for Miller indices in the 3D surface construction."),
            V(
                "STRVER",
                Integer(min=0, max=1),
                1,
                is_expert=True,
                is_always_added=True,
                info="Set to 0 to supply the ARPES input file 'struc.inp' manually (and do not generate it).",
            ),
            V(
                "INPVER",
                Integer(min=0, max=1),
                1,
                is_expert=True,
                is_always_added=True,
                info="Set to 0 to use an old input.inp from old rslab",
            ),
        ],
        is_optional=False,
    )
    if photon:
        yield Section(
            "SPEC_PH",
            [
                V("THETA", 45.0, info="Direction of the photon (the polar coordinate)"),
                V("PHI", 0.0, info="Direction of the photon (the azimuth coordinate)"),
                V("POL_P", DefKeyword("P", "S", "C+", "C-"), info="Polarization of the light"),
                V("EPHOT", 25.0, info="Photon energy in eV"),
                V("ALQ", expert=45.0, info="Alignment of polarization vector or pol.ellipsis"),
                V(
                    "DELQ",
                    expert=0.0,
                    info="Phase shift between real and imaginary part of e-vector, delq=90 for circular polarized light",
                ),
                V(
                    "NPOL",
                    Keyword(
                        {
                            0: "unpolarized and p-s dichroism for the calculation",
                            1: "p-pol or rcp or elliptical (depends on icirc, etc.)",
                            2: "s-pol or lcp or elliptical (depends on icirc, etc.)",
                            3: "dichroism (ddad, ldad)",
                        }
                    ),
                    expert=1,
                    info="Controls the polarization and dichroism",
                ),
                V(
                    "ICIRC",
                    Keyword(
                        {
                            0: "elliptically pol. light: alq, delq arbitrary",
                            1: "linear pol. light: alq arbitrary, delq=0",
                            2: "circular pol. light: alq=45, delq = 90",
                        }
                    ),
                    expert=1,
                    info="controls the polarization and dichroism",
                ),
                V(
                    "IDREH",
                    Keyword(
                        {
                            0: "linearly polarized (equals icirc=1)",
                            1: "right circular polarization",
                            -1: "left circular polarization",
                        }
                    ),
                    expert=0,
                    info="Helicity of the photons",
                ),
                V(
                    "IFSP",
                    Keyword({0: "fixed", 1: "variable"}),
                    is_expert=True,
                    is_required=False,
                    info="Photon azimuth angle type",
                ),
                V("THETA_FIX", float, is_expert=True, info="Light and electrons are at fixed polarization angle"),
            ],
            info="",
        )
    yield Section(
        "SPEC_EL",
        [
            V("THETA", Range(float), [theta, theta], info="Scattering angle", is_required=False),
            V("PHI", Range(float), [phi, phi], info="Scattering angle", is_required=False),
            V(
                "NT",
                Integer(min=1),
                1,
                info="Number of angular values for a rotation in polar coordinate.",
                is_required=False,
            ),
            V(
                "NP",
                Integer(min=1),
                1,
                info="Number of angular values for a rotation in azimuth coordinate.",
                is_required=False,
            ),
            V("KA", Range(float), info="Scatering in momentum space ", is_required=False),
            V(
                "K1",
                Range(float),
                info="Translating vector of the scatering in momentum space ",
                is_required=False,
            ),
            V("NK1", Integer(min=1), info="Number of momentum steps for the integration", is_required=False),
            V(
                "K2",
                Range(float),
                info="Translating vector 2 of the scatering in momentum space ",
                is_required=False,
            ),
            V("NK2", Integer(min=1), info="Number of momentum steps 2 for the integration", is_required=False),
            V(
                "K3",
                Range(float),
                info="Translating vector 3 of the scatering in momentum space ",
                is_required=False,
            ),
            V("NK3", Integer(min=1), info="Number of momentum steps 3 for the integration", is_required=False),
            V(
                "K4",
                Range(float),
                info="Translating vector 4 of the scatering in momentum space ",
                is_required=False,
            ),
            V("NK4", Integer(min=1), info="Number of momentum steps 4 for the integration", is_required=False),
            V("POL_E", DefKeyword("PZ")),
            V("SPOL", int, spol, is_required=False),
            V("PSPIN", SetOf(float, length=3), is_required=False),
            V("BETA1", float, is_required=False, info="Begin of the rotation"),
            V("BETA2", float, is_required=False, info="End of the rotation"),
            V("ROTAXIS", SetOf(int, length=3), is_required=False, info="Axis of the rotation"),
            V(
                "TYP",
                Keyword(
                    {
                        0: "i(e) diagram",
                        1: "rotation diagram -> phi scan",
                        2: "scattering-angle diagram -> theta scan",
                        3: "orthonormal projection",
                        4: "stereographic projection",
                    },
                    description="3,4 only for angular resolved\npe (ups, xps) note: nt=np-> nx,ny",
                ),
                expert=1,
                info="Crystal coordinats in splout, xpsrun, or upsrun",
            ),
            V("ISTR", SetOf(int, length=2), expert=[0, 0], info="beam number (h,k)"),
            V("POL0", SetOf(int, length=3), expert=[0, 0, 0], info="initial pol."),
            V("POL0L", SetOf(int, length=3), expert=[0, 0, 0], info="initial pol. in the laboratory system"),
            V(
                "Q1",
                complex,
                expert=1.0 + 0.0j,
                info="Amplitude 1 of the photoelectron used in spin polarized calculations",
            ),
            V(
                "Q2",
                complex,
                expert=0.0 + 0.0j,
                info="Amplitude 2 of the photoelectron used in spin polarized calculations",
            ),
            V(
                "Q3",
                complex,
                expert=0.0 + 0.0j,
                info="Amplitude 3 of the photoelectron used in spin polarized calculations",
            ),
            V(
                "Q4",
                complex,
                expert=1.0 + 0.0j,
                info="Amplitude 4 of the photoelectron used in spin polarized calculations",
            ),
        ],
    )
    yield Section(
        "SPEC_STR",
        [
            V("N_LAYDBL", SetOf(Integer(min=0), length=2), [10, 10]),
            V("NLAT_G_VEC", Integer(min=1), 57),
            V("N_LAYER", Integer(min=1), 50),
            V("SURF_BAR", SetOf(float), [0.25, 0.25]),
            V("TRANSP_BAR", flag, False),
        ],
    )
