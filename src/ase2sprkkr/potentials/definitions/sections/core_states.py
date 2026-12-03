"""Native CORE STATES blocks in POTFIL and CLUPOT."""

import pyparsing as pp

from ...custom_potential_section import SectionString
from ...potential_definitions import PotSectionDefinition, PotValueDefinition as V
from ...potential_sections import PotentialSection
from ....common.grammar_types import GrammarType
from ....sprkkr.atomic_types import normalize_core_states


class CoreStatesData(GrammarType):
    """Variable-length TYPE/NCORE blocks, including the empty CLUPOT section."""

    def _grammar(self, param_name=False):
        def parse(s, loc, tokens):
            try:
                blocks = tokens[0].split("=" * 79)
                if blocks.pop().strip():
                    raise ValueError("Missing CORE STATES block separator")
                return [tuple(self._parse_block(block) for block in blocks)]
            except ValueError as exc:
                raise pp.ParseException(s, loc, f"Invalid CORE STATES: {exc}") from exc

        return SectionString._grammar.copy().add_parse_action(parse)

    @staticmethod
    def _parse_block(block):
        (type_key, number), (count_key, count), *rows = [
            line.split() for line in block.splitlines() if line.strip()
        ]
        count = int(count)
        if type_key.upper() != "TYPE" or count_key.upper() != "NCORE" or count < 0:
            raise ValueError("Expected TYPE and nonnegative NCORE")
        if rows and [word.upper() for word in rows.pop(0)] != ["L", "ECORE"]:
            raise ValueError("Expected L ECORE heading")
        if len(rows) not in (count, 2 * count):
            raise ValueError("NCORE does not match the number of core states")
        # Native order is spin-major; transpose to (L, spin energies).
        levels = [(int(l), float(energy.upper().replace("D", "E"))) for l, energy in rows]
        channels = (levels[:count], levels[count:]) if len(rows) > count else (levels,)
        states = []
        for level in zip(*channels):
            l = level[0][0]
            if any(other_l != l for other_l, _ in level):
                raise ValueError("Inconsistent L across spin channels")
            states.append((l, tuple(energy for _, energy in level)))
        return int(number), tuple(states)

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
