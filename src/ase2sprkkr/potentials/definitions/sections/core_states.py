"""Native CORE STATES blocks in POTFIL and CLUPOT."""

import math
import pyparsing as pp

from ...custom_potential_section import SectionString
from ...potential_definitions import PotSectionDefinition, PotValueDefinition as V
from ...potential_sections import PotentialSection
from ....common.grammar_types import GrammarType


class CoreStatesData(GrammarType):
    """Variable-length TYPE/NCORE blocks, including the empty CLUPOT section."""

    def _grammar(self, param_name=False):
        def parse(s, loc, tokens):
            try:
                lines = iter(line.split() for line in tokens[0].splitlines() if line.strip())
                blocks = []
                for header in lines:
                    key, number = header
                    if key.upper() != "TYPE":
                        raise ValueError("Expected TYPE")
                    key, count = next(lines)
                    if key.upper() != "NCORE" or int(count) < 0:
                        raise ValueError("Expected nonnegative NCORE")
                    count = int(count)
                    header = next(lines)
                    if [word.upper() for word in header] != ["L", "ECORE"]:
                        # A zero-level block can omit the column heading.
                        if count or header != ["=" * 79]:
                            raise ValueError("Expected L ECORE heading")
                        blocks.append((int(number), ()))
                        continue
                    states = []
                    for _ in range(count):
                        l, energy = next(lines)
                        states.append((int(l), float(energy.upper().replace("D", "E"))))
                    if next(lines) != ["=" * 79]:
                        raise ValueError("NCORE does not match the number of core states")
                    blocks.append((int(number), tuple(states)))
                return [tuple(blocks)]
            except (ValueError, StopIteration) as exc:
                raise pp.ParseException(s, loc, f"Invalid CORE STATES: {exc}") from exc

        return SectionString._grammar.copy().add_parse_action(parse)

    def convert(self, value):
        return tuple((number, tuple(tuple(state) for state in states))
                     for number, states in value)

    def _validate(self, value, why="set"):
        numbers = set()
        for number, states in value:
            if int(number) != number or number < 1 or number in numbers:
                return "Invalid or duplicate CORE STATES TYPE"
            numbers.add(number)
            for l, energy in states:
                if int(l) != l or l < 0 or not math.isfinite(energy):
                    return "Invalid core state (L, ECORE)"
        return True

    def _string(self, value):
        lines = []
        for number, states in value:
            lines.extend((f"TYPE        {number:>8d}", f"NCORE       {len(states):>8d}", "    L     ECORE"))
            lines.extend(f"{l:5d} {energy:22.14E}" for l, energy in states)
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
