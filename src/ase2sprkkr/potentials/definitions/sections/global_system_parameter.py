from ...potential_definitions import PotSectionDefinition, PotValueDefinition
from ...potential_sections import PotentialSection


class GlobalSystemParameter(PotentialSection):
    def _depends_on(self):
        return ["SITES"]

    def _update_atoms(self, atoms, read_io_data):
        if self._definition.cluster:
            return
        for name in ("IREL", "NSPIN"):
            value = self[name]()
            if value is None:
                atoms.sprkkr_scf.pop(name, None)
            else:
                atoms.sprkkr_scf[name] = value

    def _set_from_atoms(self, atoms, write_io_data):
        cluster = self._definition.cluster
        suffix = "CLU" if cluster else ""
        if not cluster:
            for name in ("IREL", "NSPIN"):
                self[name].set(atoms.sprkkr_scf.get(name, self[name].default_value))
        self["NQ" + suffix].set(len(atoms.sites))
        self["NT" + suffix].set(write_io_data.types.len_of_unique())
        self["NM" + suffix].set(write_io_data["potential.cluster_mesh_count"] if cluster
                                else write_io_data.meshes.len_of_unique())


class GlobalSystemParameterDefinition(PotSectionDefinition):
    def __init__(self, name="GLOBAL SYSTEM PARAMETER", *, cluster=False, **kwargs):
        self.cluster = cluster
        V = PotValueDefinition
        suffix = "CLU" if cluster else ""
        members = [V(key + suffix, int) for key in ("NQ", "NT", "NM")]
        if not cluster:
            members.extend([V("IREL", 3), V("NSPIN", int, is_required=False, is_optional=True)])
        super().__init__(name, members, has_hidden_members=True, **kwargs)

    result_class = GlobalSystemParameter


section = GlobalSystemParameterDefinition
