"""Common native KKRSPEC SPEC_INPUT sections and runtime behavior."""

from functools import partial

from ....common.configuration_expressions import Equal, Not
from ....common.warnings import DataValidityError, only_complete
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


def spec_task_definition(name, *, experimental=True, output_reader="SPEC", extra_output_files=()):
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


@only_complete
def _validate_spec_energies(energy):
    """Validate modern SPEC_INPUT energies; old input.inp supplies its own values."""
    if energy._root.TASK.INPVER() == 0:
        return
    for name in ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV"):
        if energy[name]() < 0:
            yield DataValidityError(f"ENERGY.{name} must be nonnegative.")


@only_complete
def _validate_spec_photon_energy(photon):
    task = photon._root.TASK
    if task.INPVER() != 0 and photon.EPHOT() <= 0:
        yield DataValidityError("SPEC_PH.EPHOT must be positive in eV.")


def _validate_spec_momentum_options(electron, why, *, momentum):
    """The old input.inp route does not use modern SPEC_INPUT momentum fields."""
    if why == "set" or electron._root.TASK.INPVER() == 0:
        return
    if any(electron[name]() is not None for name in ("K3", "K4", "NK3", "NK4")):
        yield DataValidityError("SPR-KKR 9.7 SPEC_INPUT does not read K3/K4/NK3/NK4; use K1/K2.")
    if not momentum and any(electron[name]() is not None for name in ("KA", "K1", "K2", "NK1", "NK2")):
        yield DataValidityError("Momentum scans are outside this task definition.")


def validate_spec_momentum_mesh(electron):
    """Require a count for each specified momentum vector."""
    for vector, count in (("K1", "NK1"), ("K2", "NK2")):
        if electron[vector]() is not None and electron[count]() is None:
            yield DataValidityError(f"SPEC_EL.{vector} requires {count}.")


def SPEC_ENERGY(*, eminev=-8.0, emaxev=5.0, ne=300,
                imv_ini_ev=0.05, imv_fin_ev=2.0,
                emin_info="Minimum of the energy window in Ry (absolute energy)",
                emax_info="Maximum of the energy window in Ry (absolute energy)", **kwargs):
    """The energy mesh and optical potentials shared by SPEC_INPUT."""
    energy = ENERGY(
        single_contour=True,
        eminev=eminev, emaxev=emaxev, allowed_grids=1, ne=ne,
        emin_info=emin_info, emax_info=emax_info,
        add=[
            V("EWORK_EV", 4.2, info="Work function in eV."),
            V("IMV_INI_EV", imv_ini_ev, info="Imaginary part of the potential in eV (initial state)"),
            V("IMV_FIN_EV", imv_fin_ev, info="Imaginary part of the potential in eV (final state)"),
        ],
        **kwargs,
    )
    # SPEC_INPUT reconstructs the equidistant energies from NE and the bounds.
    energy.validators += (_validate_spec_energies,)
    return energy


def SPEC_TASK(task):
    return Section(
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


def SPEC_PH(*, ephot=25.0, validate_energy=True):
    return Section(
        "SPEC_PH",
        [
            V("EPHOT", ephot, info="Photon energy in eV"),
            V("THETA", 45.0, info="Direction of the photon (polar angle)"),
            V("PHI", 0.0, info="Direction of the photon (azimuthal angle)"),
            V("POL_P", DefKeyword("P", "S", "C+", "C-"), info="Polarization of the light"),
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
            V("ALQ", expert=45.0, info="Alignment of polarization vector or pol.ellipsis"),
            V(
                "DELQ",
                expert=0.0,
                info="Phase shift between real and imaginary part of e-vector, delq=90 for circular polarized light",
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
        validators=_validate_spec_photon_energy if validate_energy else (),
        info="",
    )


def SPEC_EL(*, theta=0., phi=0., spol=2, momentum=True, k1=None, nk1=None, k1_required=False):
    return Section(
        "SPEC_EL",
        [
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
                info="Crystal coordinates in splout, xpsrun, or upsrun",
            ),
            V("THETA", Range(float), [theta, theta], info="Electron polar-angle range", is_required=False),
            V(
                "NT",
                Integer(min=1),
                1,
                info="Number of angular values for a rotation in polar coordinate.",
                is_required=False,
            ),
            V("PHI", Range(float), [phi, phi], info="Electron azimuthal-angle range", is_required=False),
            V(
                "NP",
                Integer(min=1),
                1,
                info="Number of angular values for a rotation in azimuth coordinate.",
                is_required=False,
            ),
            V("KA", Range(float), info="Origin of the momentum-space scan.", is_required=False),
            V(
                "K1",
                Range(float), k1,
                info="First momentum-space scan vector.",
                is_required=Not(Equal("TASK.INPVER", 0)) if k1_required else False,
            ),
            V("NK1", Integer(min=1), nk1, info="Number of momentum steps for the integration", is_required=False),
            V(
                "K2",
                Range(float),
                info="Second momentum-space scan vector.",
                is_required=False,
            ),
            V("NK2", Integer(min=1), info="Number of momentum steps 2 for the integration", is_required=False),
            V(
                "K3",
                Range(float),
                is_expert=True,
                info="Not read by modern SPEC_INPUT; retained for legacy configurations.",
                is_required=False,
            ),
            V("NK3", Integer(min=1), is_expert=True, info="Not read by modern SPEC_INPUT; retained for legacy configurations.", is_required=False),
            V(
                "K4",
                Range(float),
                is_expert=True,
                info="Not read by modern SPEC_INPUT; retained for legacy configurations.",
                is_required=False,
            ),
            V("NK4", Integer(min=1), is_expert=True, info="Not read by modern SPEC_INPUT; retained for legacy configurations.", is_required=False),
            V("POL_E", DefKeyword("PZ")),
            V("SPOL", int, spol, is_required=False, info="Spin-polarization mode of the electron calculation."),
            V("PSPIN", SetOf(float, length=3), is_required=False, info="Electron spin-polarization vector."),
            V("BETA1", float, is_required=False, info="Begin of the rotation"),
            V("BETA2", float, is_required=False, info="End of the rotation"),
            V("ROTAXIS", SetOf(int, length=3), is_required=False, info="Axis of the rotation"),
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
        validators=partial(_validate_spec_momentum_options, momentum=momentum),
    )


def SPEC_STR(*, n_layer=50, nlat_g_vec=57):
    return Section(
        "SPEC_STR",
        [
            V("N_LAYDBL", SetOf(Integer(min=0), length=2), [10, 10]),
            V("NLAT_G_VEC", Integer(min=1), nlat_g_vec, info="Number of surface reciprocal-lattice vectors."),
            V("N_LAYER", Integer(min=1), n_layer, info="Number of layers."),
            V("SURF_BAR", SetOf(float), [0.25, 0.25]),
            V("TRANSP_BAR", flag, False),
        ],
    )


def spec_sections(task, *, energy=None, photon=None, electron=None, structure=None):
    """Assemble fresh SPEC sections; supply replacements, or omit photon with False."""
    sections = [
        CONTROL(task),
        TAU(),
        SPEC_ENERGY() if energy is None else energy,
        SITES(nl=4),
        SPEC_TASK(task),
    ]
    if photon is not False:
        sections.append(SPEC_PH() if photon is None else photon)
    sections.extend([
        SPEC_EL() if electron is None else electron,
        SPEC_STR() if structure is None else structure,
    ])
    return {section.name: section for section in sections}
