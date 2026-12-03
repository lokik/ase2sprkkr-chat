from ...potential_definitions import PotSectionDefinition, PotValueDefinition
from ...potential_sections import PotentialSection


class GlobalSystemParameter(PotentialSection):
    def _depends_on(self):
        return ["SITES"]

    def _update_atoms(self, atoms, read_io_data):
        for name in ("IREL", "NSPIN"):
            value = self[name]()
            if value is None:
                atoms.sprkkr_scf.pop(name, None)
            else:
                atoms.sprkkr_scf[name] = value

    def _set_from_atoms(self, atoms, write_io_data):
        for name in ("IREL", "NSPIN"):
            self[name].set(atoms.sprkkr_scf.get(name, self[name].default_value))
        self["NQ"].set(len(atoms.sites))
        self["NT"].set(write_io_data.types.len_of_unique())
        self["NM"].set(write_io_data.meshes.len_of_unique())


class GlobalSystemParameterDefinition(PotSectionDefinition):
    def __init__(self, name="GLOBAL SYSTEM PARAMETER", **kwargs):
        V = PotValueDefinition
        members = [
            V("NQ", int),
            V("NT", int),
            V("NM", int),
            V("IREL", 3),
            V("NSPIN", int, is_required=False, is_optional=True),
        ]
        super().__init__(name, members, has_hidden_members=True)

    result_class = GlobalSystemParameter


section = GlobalSystemParameterDefinition
