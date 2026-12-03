"""Native CORE STATES blocks in POTFIL and CLUPOT."""

import pyparsing as pp

from ...potential_definitions import PotSectionDefinition, PotValueDefinition as V
from ...potential_sections import PotentialSection
from ....common.grammar import line_end
from ....common.grammar_types import GrammarType, Integer
from ....sprkkr.atomic_types import normalize_core_states


class CoreStatesData(GrammarType):
    """Variable-length TYPE/NCORE blocks, including the empty CLUPOT section."""

    def _grammar(self, param_name=False):
        integer = Integer.I.grammar()
        energy = pp.Regex(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?")
        energy.set_parse_action(lambda t: float(t[0].upper().replace("D", "E")))
        blank = pp.Optional(pp.Regex(r"(?:[ \t\r]*\n)+").suppress())
        eol = line_end + blank
        row = pp.Group(integer + energy) + eol
        heading = pp.Suppress(pp.CaselessKeyword("L") + pp.CaselessKeyword("ECORE")) + eol

        def field(name):
            return pp.CaselessKeyword(name).suppress() + integer + eol

        def parse_block(s, loc, tokens):
            number, count, *rows = tokens
            if count < 0 or len(rows) not in (count, 2 * count):
                raise pp.ParseException(s, loc, "NCORE does not match the number of core states")
            # Native order is spin-major; transpose to (L, spin energies).
            channels = (rows[:count], rows[count:]) if len(rows) > count else (rows,)
            states = []
            for level in zip(*channels):
                l = level[0][0]
                if any(other_l != l for other_l, _ in level):
                    raise pp.ParseException(s, loc, "Inconsistent L across spin channels")
                states.append((l, tuple(energy for _, energy in level)))
            return [(number, tuple(states))]

        block = (field("TYPE") + field("NCORE") + pp.Optional(heading + pp.ZeroOrMore(row))
                 + pp.Suppress("=" * 79)).set_parse_action(parse_block)
        return (blank + pp.ZeroOrMore(block + pp.Optional(eol))).set_parse_action(lambda t: [tuple(t)])

    def convert(self, value):
        return tuple((number, normalize_core_states(states)) for number, states in value)

    def _validate(self, value, why="set"):
        numbers = set()
        spin_counts = set()
        for number, states in value:
            if int(number) != number or number < 1 or number in numbers:
                return "Invalid or duplicate CORE STATES TYPE"
            numbers.add(number)
            states = normalize_core_states(states)
            if states:
                spin_counts.add(len(states[0][1]))
        return len(spin_counts) <= 1 or "Inconsistent CORE STATES spin channel count"

    def _string(self, value):
        lines = []
        for number, states in value:
            lines.extend((f"TYPE        {int(number):>8d}", f"NCORE       {len(states):>8d}"))
            if states:
                lines.append("    L     ECORE")
                for spin in range(len(states[0][1])):
                    lines.extend(f"{int(l):5d} {energies[spin]:22.14E}" for l, energies in states)
            lines.append("=" * 79)
        return "\n".join(lines)


class CoreStatesSection(PotentialSection):
    def _depends_on(self):
        return ["TYPES"]

    def read_types(self, types, offset=0):
        for number, states in self.DATA() or ():
            index = number - offset
            if not 1 <= index <= len(types):
                raise ValueError(f"CORE STATES TYPE {number} does not refer to an atomic type")
            types[index - 1].core_states = states

    def write_types(self, types, offset=0):
        self.DATA = tuple((offset + number, typ.core_states)
                          for typ, number in types.unique_items()
                          if typ.core_states is not None) or None

    def _update_atoms(self, atoms, io_data):
        self.read_types(io_data["types"])

    def _set_from_atoms(self, atoms, io_data):
        self.write_types(io_data.types)


class CoreStatesSectionDefinition(PotSectionDefinition):
    result_class = CoreStatesSection

    def __init__(self, name="CORE STATES", **kwargs):
        super().__init__(name, [V("DATA", CoreStatesData(), name_in_grammar=False,
                                is_required=False)], is_optional=True,
                         mandatory=False, **kwargs)


section = CoreStatesSectionDefinition
