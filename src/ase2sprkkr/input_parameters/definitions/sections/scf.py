"""SCF section and exchange-correlation metadata."""
from functools import partial

from ....common.grammar_types import DefKeyword, Integer, Keyword, SetOf
from ...input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section


_XC_INFO = {
    "VWN": ("LDA", "LDA_C_VWN"),
    "MJW": ("LDA", "-"),
    "VBH": ("LDA", "LDA_C_VBH"),
    "PBE": ("GGA", "GGA_X_PBE"),
    "PW92": ("GGA", "GGA_X_PW91"),
    "EV-GGA": ("GGA", "GGA_X_EV93"),
    "BJ": ("metaGGA", "MGGA_X_BJ06"),
    "MBJ": ("metaGGA", "MGGA_X_BJ06"),
}


def _xc_libxc_name(option):
    """Return libxc name of the potential."""
    return _XC_INFO.get(option(), (None, None))[1]


def _xc_jacobs_ladder(option):
    """Return NOMAD xc classification."""
    return _XC_INFO.get(option(), (None, None))[0]


class XCValueDefinition(V):
    def enrich(self, option):
        super().enrich(option)
        option.libxc_name = partial(_xc_libxc_name, option)
        option.jacobs_ladder = partial(_xc_jacobs_ladder, option)
        option.xc_info = _XC_INFO


def xc(*args, **kwargs):
    xc = XCValueDefinition(*args, **kwargs)
    for k, v in xc.type.choices.items():
        info = _XC_INFO[k]
        xc.type.choices[k] = v + f" (type: {info[0]}, libxc equivalent: {info[1] or '-'})"
    return xc


def SCF(*, phagen=False):
    """Create SCF options; PHAGEN retains its less restricted input schema."""
    algorithms = {
        "BROYDEN2": "Broyden's second method",
        "TCHEBY": "Tchebychev mixing",
        "ANDERSON": "Anderson mixing",
    }
    if phagen:
        algorithms["PULAY"] = "Anderson-Pulay mixing"
    return Section(
        "SCF",
        [
            V("NITER", int if phagen else Integer(min=1), 200, info="Maximal number of iterations of the SCF cycle"),
            V("MIX", 0.2, info="Mixing parameter"),
            V("MIXOP", float, is_required=False,
              info="Orbital-polarization mixing; omitted native value is initialized before reading MIX and is not necessarily the user-supplied MIX."),
            xc(
                "VXC",
                DefKeyword(
                    {
                        "VWN": "Vosko, Wilk, Nusair",
                        "MJW": "Janak, Williams, Moruzzigit g",
                        "VBH": "von Barth, Hedin",
                        "PBE": "Perdew, Burke, Ernzendorfer GGA",
                        "PW92": "Perdew Wang",
                        "EV-GGA": "Engel and Vosko GGA",
                        "BJ": "Becke-Johnson",
                        "MBJ": "modified Becke-Johnson",
                    }
                ),
                info="parametrisation of the exchange-correlation potential",
            ),
            V("ALG", DefKeyword(algorithms) if phagen else Keyword(algorithms), "BROYDEN2",
              info="Mixing algorithm"),
            V("EFGUESS", float, is_required=False,
              info="Initial Fermi-energy guess in Ry; skips the initial search when building a starting potential, not all later EF updates."),
            V("TOL", 0.00001, info="Tolerance threshold for the mixing algorithm"),
            V("ISTBRY", int if phagen else Integer(min=1), 1, info="Start Broyden after ISTBRY iterations"),
            V("FULLPOT", False, info="Non-spherical callculation (full-potential) instead of ASA"),
            V("ITDEPT", int if phagen else Integer(min=3, max=40), 40,
              info="Broyden/Anderson history depth; native resets values below 3 to 40 and caps values above 40."),
            V("QION", SetOf(float), is_required=False, info="Guess for the ionic charges Qt for atomic types"),
            V("QIONSCL", float, is_required=False, info="Guess for the ionic charges Qt for atomic types"),
            V("MSPIN", SetOf(float), is_required=False, info="Guess for the magnetic moment μ_{spin,t} for atomic types"),
            V(
                "USEVMATT",
                False,
                info="Set up the starting potential using the original Mattheiss"
                "construction for the potential V instead of the charge density",
            ),
        ],
    )
