"""CONTROL section definition."""
from ....common.grammar_types import Integer
from ...input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section
from ..shared.filenames import map_filename
from ..shared.identifiers import _DatasetString, _AdsiString, _FilenameString


def _sfnfil_default(option):
    return option._parent.DATASET() + ".sfn"


def _adsi_write_condition(option):
    return bool(option())


def CONTROL(ADSI, add=()):
    """Create the definition of the CONTROL section of the task input file.

    Parameters
    ----------
    ADSI: string
      the default value for the ADSI parameter of the resulting section
    add: iterable
      additional CONTROL options

    Return
    ------
    CONTROL: InputSectionDefinition
    """

    return Section(
        "CONTROL",
        [
            V(
                "DATASET",
                _DatasetString(),
                "case",
                is_required=True,
                result_is_visible=True,
                value_mapping=map_filename,
                info="Native filename prefix, optionally including directories. Input delimiters, whitespace and shell "
                     "expansions are forbidden; the path cannot start with - or ~. "
                     "Nonempty ADSI is appended with an underscore for native DATSET outputs.",
            ),
            V(
                "SFNFIL",
                _FilenameString(),
                default_value=_sfnfil_default,
                is_always_added=False,
                value_mapping = map_filename,
                info="Shape-function file used for full-potential calculations.",
            ),
            V("ADSI", _AdsiString(), ADSI, is_required=False,
              write_condition=_adsi_write_condition,
              info="Native filename suffix, appended to DATASET with an underscore; empty means no suffix. "
                   "Directories and literal punctuation are allowed; input delimiters, whitespace and shell "
                   "expansions are forbidden."),
            V(
                "POTFIL",
                _FilenameString(),
                is_required="save",
                value_mapping = map_filename,
                info="The potential file (see SPRKKR documentation for its format). It isn't necessary to set it, it will be set by the calculator.",
            ),
            V(
                "POTFIL_CLU",
                _FilenameString(),
                is_required=False,
                is_optional=True,
                value_mapping=map_filename,
                info="Embedded cluster potential file, used together with the host POTFIL.",
            ),
            V(
                "CLUTYPE",
                str,
                is_required=False,
                is_optional=True,
                info="Native cluster mode; 'embedded' selects the embedded-cluster calculation.",
            ),
            V(
                "KRWS",
                Integer(min=0, max=1),
                1,
                info="If it is 0, RWS is taken from the potential file and scaled. If 1, RWS is calculated by scaling the muffin-tin radii by a common scaling factor. (This setting is forced in the case of FULLPOT.)",
            ),
            V(
                "KRMT",
                {
                    "0": "RMT is taken from the potential file",
                    "1": "RMT = min( x*RWS )",
                    "2": "RMT = min( d_ij / 2 )",
                    "3": "RMT from atomic charge density (=> KRWS=1)",
                    "4": "RMT from atomic Hartree potential (=> KRWS=1)",
                    "5": "RMT from total atomic potential (=> KRWS=1)",
                    "6": "take average of 3 and 4 (=> KRWS=1)",
                },
                default_value=None,
                info="It controls how the muffin-tin radii are calculated.",
                is_required=False,
            ),
            V(
                "PRINT",
                Integer(min=0, max=5),
                default_value=0,
                info="Verbosity of the output (0-5). Do not affect the results in any way, just the amount of the printed output.",
            ),
            V(
                "NONMAG",
                False,
                info="The system considered is non-magnetic. This leads to a higher symmetry and a faster calculation. ",
            ),
            V(
                "NOSYM",
                False,
                info="Set this flag, if you want to supress all symetry consideration. This leads to a slower calculation. ",
            ),
            V(
                "NOHFF",
                False,
                info="Disable hyper-fine-field calculation. It's disabled by default for SCF task. TASK.HFF takes precedence.",
            ),
            V(
                "FSOHFF",
                False,
                info="Calculate the relativistic decomposition of the hyperfine field into Fermi-contact, spin-dipolar, and orbital contributions. Sets SPLITSS automatically."
            ),
            V(
                "SPLITSS",
                False,
                info="Evaluate single-site contributions on a separate energy contour. GRID and NE must each contain two values.", description="Forced to true, if TASK=COMPTON or FSOHFF"
            ),
            *add,
        ],
    )
