"""Native SPR-KKR embedded-cluster potential and conversion to SPRKKRAtoms.

The host remains a separate POTFIL. START files contain the embedding, atomic
occupations, and initial moment directions, but not converged radial data.
"""

import numpy as np
from ase.units import Bohr

from .potential_base import Potential
from .potentials import PeriodicPotential
from ..sprkkr.embedding import EMBEDDING_HOST, embedding_data, host_atoms, translation_basis
from ..sprkkr.io_data import ReadIoData, WriteIoData


def _host_potential(atoms):
    host = atoms.info.get(EMBEDDING_HOST)
    if not isinstance(host, PeriodicPotential):
        raise ValueError("Creating a CLUPOT requires sprkkr_embedding_host to be a host Potential")
    return host


class EmbeddedPotential(Potential):
    """A native POTFIL_CLU and its mapping to an external host potential."""

    def __init__(self, definition=None):
        if definition is None:
            from .definitions.cluster import cluster_definition
            definition = cluster_definition
        super().__init__(definition)
        self._host = None
        self._atoms = None

    @property
    def host(self):
        """The host Potential, retained by reference (not copied)."""
        return self._host

    @host.setter
    def host(self, value):
        if value is not None and not isinstance(value, PeriodicPotential):
            raise TypeError("An embedded potential requires a periodic host Potential")
        if value is not self._host:
            self._atoms = None
        self._host = value

    @property
    def atoms(self):
        """Embedded atoms associated with this cluster, if a host is known."""
        if self._atoms is None and self.host is not None:
            self._atoms = self.to_atoms()
        return self._atoms

    @atoms.setter
    def atoms(self, atoms):
        """Keep the cluster's attached atoms compatible with its host."""
        if atoms is not None:
            host = atoms.info.get(EMBEDDING_HOST)
            if host is None:
                raise ValueError("ClusterPotential atoms require an embedding host")
            if self.host is not None and self.host is not host:
                raise ValueError("ClusterPotential atoms belong to another host")
            self.host = host
        self._atoms = atoms

    def host_geometry_warning(self, tolerance=1e-3):
        """Warn about an incompatible host using native informational Q coordinates.

        CLUPOT does not contain the host cell, so this is a heuristic, never
        an authoritative identity check. Coordinates are in units of host ALAT.
        """
        if self.host is None:
            return None
        from ..sprkkr.embedding_geometry import HostSite

        expected_dimension = str(self.LATTICE.SYSDIM())
        actual_dimension = str(self.host.LATTICE.SYSDIM())
        if expected_dimension != actual_dimension:
            return (
                f"CLUPOT expects a {expected_dimension} host, but the selected "
                f"potential is {actual_dimension}."
            )
        alat = float(self.host.LATTICE.ALAT()) * Bohr
        errors = []
        host_io = WriteIoData(self.host.atoms)
        try:
            rows = self.SITES.DATA()
            shifts = self.SHIFTS.DATA()
            for row, shift in zip(rows, shifts):
                point = HostSite(
                    host_io.site_number_to_index(int(row["IQ"])),
                    tuple(int(row[f"N5VEC{i}"]) for i in range(1, 6)),
                ).position(self.host)
                point += np.array([shift["DQX"], shift["DQY"], shift["DQZ"]]) * alat
                recorded = np.array([row["QX"], row["QY"], row["QZ"]]) * alat
                errors.append(float(np.linalg.norm(point - recorded)))
        except (ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
            return f"Unable to verify the host geometry: {exc}"
        if errors and max(errors) > tolerance:
            return (
                "The host geometry may not match this CLUPOT "
                f"(maximum site-position deviation {max(errors):.4g} Å)."
            )
        return None

    def save_to_file(self, file, atoms=None, *, validate="save", restart_scf=False):
        """Write CLUPOT from atoms, or its native sections with atoms=False."""
        if restart_scf:
            source = self.atoms if atoms is None else atoms
            return type(self).from_atoms(source, scf_status="START").save_to_file(
                file, False, validate=validate
            )
        return super().save_to_file(file, atoms, validate=validate)

    @classmethod
    def from_atoms(cls, atoms, *, title="Embedded cluster", scf_status=None):
        """Create START or iterating CLUPOT, including spherical radial data.

        In the absence of radial data the result is START. Complete radial
        data produce ITERATING, unless scf_status is explicitly specified.
        """
        cluster = cls()
        cluster.HEADER.HEADER = "SPR-KKR cluster dataset created by ASE2SPRKKR"
        cluster.HEADER.TITLE = title
        cluster.HEADER.SYSTEM = "Embedded cluster in a host potential"
        cluster.set_from_atoms(atoms, scf_status=scf_status)
        return cluster

    def set_from_atoms(self, atoms=None, io_data=None, *, scf_status=None):
        """Regenerate the native serialization state from the authoritative atoms."""
        from ..sprkkr.sprkkr_atoms import SPRKKRAtoms
        atoms = SPRKKRAtoms.promote_ase_atoms(self.atoms if atoms is None else atoms)
        host = _host_potential(atoms)
        reference = host_atoms(host)
        rows = embedding_data(atoms)
        identities = [tuple(int(v) for v in row) for row in rows]
        if len(set(identities)) != len(identities):
            raise ValueError("A host site and cell translation may only occur once in a cluster")
        n = len(atoms)
        if n == 0:
            raise ValueError("An embedded cluster must contain at least one site")
        alat = float(host.LATTICE.ALAT()) * Bohr
        if alat <= 0:
            raise ValueError("Invalid host ALAT")

        # A native ITCLU identifies an AtomicType, independently of SiteType.
        write_io_data = io_data if io_data is not None else WriteIoData(atoms)
        types = write_io_data.types.value_to_class_id
        if any(not len(site.occupation) for site in atoms.sites):
            raise ValueError("Each embedded site needs at least one atomic type")

        explicit_start = scf_status == "START"
        if scf_status is None:
            scf_status = atoms.sprkkr_scf.get("SCFSTATUS")
        if scf_status is not None:
            scf_status = str(scf_status).upper()
            if scf_status not in ("START", "ITERATING", "CONVERGED"):
                raise ValueError(f"Unsupported cluster SCFSTATUS {scf_status!r}")
        def has_electronic_data():
            return any(t.potential is not None or t.charge is not None
                       or t.moments is not None or t.core_states is not None for t in types)

        if scf_status == "START" and not explicit_start and has_electronic_data():
            raise ValueError("START CLUPOT cannot implicitly discard radial data; request restart_scf")
        if scf_status != "START":
            complete = all(t.has_converged_data() for t in types)
            if scf_status is None:
                if not complete and has_electronic_data():
                    raise ValueError(
                        "Partial radial data cannot be serialized implicitly; "
                        "use scf_status='START' to intentionally discard them"
                    )
                scf_status = "ITERATING" if complete else "START"
            elif not complete:
                raise ValueError("Writing an iterating/converged CLUPOT requires complete radial data")
        with_radial = scf_status != "START"

        host_io = WriteIoData(reference)
        originals = rows[:, 0]
        if np.any((originals < 0) | (originals >= len(reference))):
            raise ValueError("Invalid host-site index")
        native_indices = host_io.site_numbers[originals] - 1
        if host.LATTICE.SYSDIM() == "2D":
            if np.any((native_indices < host.LATTICE.NQ_L()) |
                      (native_indices >= len(reference) - host.LATTICE.NQ_R())):
                raise ValueError("CLUPOT cannot embed a site in the semi-infinite bulk")
        host_mesh_ids = host.OCCUPATION.DATA()["IMQ"][native_indices]
        shifts = atoms.positions - reference.positions[originals] - rows[:, 1:] @ translation_basis(host)
        shifted = np.any(np.linalg.norm(shifts, axis=1) > 1e-10)

        mesh_ids = {}
        cluster_meshes = []
        host_type_count = 0
        if with_radial:
            host_types = host.TYPES.DATA()
            host_mesh_data = host.MESH_INFORMATION.DATA()
            if host_types is None or host_mesh_data is None:
                raise ValueError("Writing radial cluster data requires host TYPES and MESH INFORMATION")
            host_type_count = len(host_types)
            host_meshes = host.MESH_INFORMATION.read_meshes()
            site_mesh_ids = {}
            for site, number in zip(atoms.sites, host_mesh_ids):
                site_mesh_ids.setdefault(site.mesh, set()).add(int(number))
            mesh_lookup = {}
            for mesh, candidates in site_mesh_ids.items():
                signature = mesh.signature
                # With NMCLU=0 CLUPOTRD uses the mesh of each original host
                # site, irrespective of the explicit IMQCLU column.
                if all(host_meshes[number].signature == signature for number in candidates):
                    number = min(candidates)
                else:
                    number = mesh_lookup.get(signature)
                    if number is None:
                        number = len(host_mesh_data) + len(cluster_meshes) + 1
                        cluster_meshes.append((number, mesh))
                        mesh_lookup[signature] = number
                mesh_ids[mesh] = number
        # CLUSYMMETRY assigns displaced meshes when reading START.
        nm = len(cluster_meshes) if with_radial else (n if shifted else 0)
        has_fullpot = with_radial and (
            atoms.sprkkr_scf.get("FULLPOT", False)
            or any(t.potential.fullpot is not None or t.charge.fullpot is not None for t in types)
        )
        if has_fullpot:
            if not all(t.has_converged_data(fullpot=True) for t in types):
                raise ValueError("Every cluster type needs FULLPOT radial data and mesh information")
        # Fill the same section definitions used by the CLUPOT parser.
        # Do not render native text and parse it back into a second object:
        # that would duplicate the grammar and hide formatting differences.
        self.host = host
        write_io_data.update({
            "potential.type_offset": host_type_count,
            "potential.write_radial": with_radial,
            "potential.cluster_mesh_count": nm,
            "potential.cluster_meshes": cluster_meshes,
            "potential.scf_state": {**atoms.sprkkr_scf, "SCFSTATUS": scf_status,
                                    "FULLPOT": has_fullpot or atoms.sprkkr_scf.get("FULLPOT", False)},
        })
        self.LATTICE.SYSDIM = host.LATTICE.SYSDIM()
        if self.LATTICE.SYSTYPE() is None:
            self.LATTICE.SYSTYPE = host.LATTICE.SYSTYPE()

        self.SITES.DATA = [(*map(int, row[1:]), int(number) + 1, *position)
                           for row, number, position in zip(rows, native_indices, atoms.positions / alat)]
        forces = atoms.arrays.get("sprkkr_forces")
        self.FORCES.DATA = None if forces is None else list(map(tuple, forces))
        self.SHIFTS.SHIFT = bool(shifted)
        self.SHIFTS.DATA = list(map(tuple, shifts / alat))
        self.MAGNETISATION_DIRECTION.DATA = [(len(reference) + i, *site.magnetisation)
                                             for i, site in enumerate(atoms.sites, 1)]
        occ_rows = []
        for site, host_mesh in zip(atoms.sites, host_mesh_ids):
            components = tuple((types[t], float(fraction)) for t, fraction in site.occupation.items())
            occ_rows.append((mesh_ids[site.mesh] if with_radial else int(host_mesh),
                             len(components), components))
        self.OCCUPATION.DATA = occ_rows
        self._atoms = atoms
        return super().set_from_atoms(atoms, write_io_data)

    def to_atoms(self, host=None):
        """Convert cluster geometry, occupations and available radial data to atoms.

        Host and cluster TYPE/mesh numbers are independent. Cluster radial TYPE
        records use the native global host-plus-cluster numbering; occupation
        TYPE references are local ITCLU values.
        """
        from ..sprkkr.radial_meshes import Mesh
        from ..sprkkr.sprkkr_atoms import SPRKKRAtoms

        if host is None:
            host = self.host
        reference = host_atoms(host)
        self.host = host
        if len(reference) == 0:
            raise ValueError("Host has no sites")
        alat = float(host.LATTICE.ALAT()) * Bohr
        if alat <= 0:
            raise ValueError("Invalid host ALAT")

        read_io_data = ReadIoData()
        self.TYPES._update_atoms(None, read_io_data)
        types = read_io_data["types"]
        site_rows = self.SITES.DATA()
        occ_rows = self.OCCUPATION.DATA()
        shift_rows = self.SHIFTS.DATA()
        if not (len(site_rows) == len(occ_rows) == len(shift_rows)):
            raise ValueError("Inconsistent cluster site/occupation/shift counts")
        if len(site_rows) != int(self.GLOBAL_SYSTEM_PARAMETER.NQCLU()):
            raise ValueError("NQCLU does not match the number of cluster sites")
        if len(types) != int(self.GLOBAL_SYSTEM_PARAMETER.NTCLU()):
            raise ValueError("NTCLU does not match the number of cluster types")

        # Collect all meshes by their *native global* identifiers. A cluster
        # can reuse a host mesh, or define a new one in MESH INFORMATION.
        meshes = host.MESH_INFORMATION.read_meshes()
        cluster_meshes = self.MESH_INFORMATION.read_meshes(cluster=True)
        if meshes.keys() & cluster_meshes.keys():
            raise ValueError("Cluster mesh conflicts with a host mesh")
        meshes.update(cluster_meshes)

        # These sections use global TYPE = NTHOST + ITCLU, unlike the local
        # ITCLU indices used by the OCCUPATION table.
        radial_sections = [self[name] for name in (
            "POTENTIAL", "CHARGE", "MOMENTS", "VECTOR-POTENTIAL", "SELF-ENERGY", "CORE STATES"
        ) if len(self[name])]
        if radial_sections:
            host_types = host.TYPES.DATA()
            if host_types is None:
                raise ValueError("Reading radial cluster data requires host TYPES")
            read_io_data["potential.type_offset"] = len(host_types)

        # Build geometry without handing the canonical types to from_embedding:
        # that constructor initially allocates default meshes, and would
        # remesh (copy/interpolate) the radial data before we assign the
        # correct cluster mesh.
        entries = []
        host_io = WriteIoData(reference)
        for row, occ in zip(site_rows, occ_rows):
            number = int(row["IQ"])
            if not 1 <= number <= len(reference):
                raise ValueError(f"Invalid host-site index {number}")
            original = host_io.site_number_to_index(number)
            indices = tuple(int(row[f"N5VEC{i}"]) for i in range(1, 6))
            components = occ["ITCLU CONC"]
            if not components:
                raise ValueError("Cluster sites need at least one atomic type")
            first_type = int(components[0][0])
            if not 1 <= first_type <= len(types):
                raise ValueError(f"Unknown cluster type {first_type}")
            symbol = types[first_type - 1].symbol
            entries.append((original, indices, "X" if symbol == "Vc" else symbol))

        atoms = SPRKKRAtoms.from_embedding(host, entries)

        # Reuse meshes and AtomicTypes according to native identities.
        # Sharing ITCLU does *not* imply that the sites are symmetry equivalent,
        # so keep individual SiteType instances.
        typed_for_mesh = {}
        radial_type_mesh = {}
        for index, (site, occ) in enumerate(zip(atoms.sites, occ_rows)):
            mesh_id = int(occ["IMQCLU"])
            mesh = meshes.get(mesh_id)
            if mesh is None:
                if radial_sections:
                    raise ValueError(f"Unknown radial mesh IMQCLU={mesh_id}")
                mesh = meshes.setdefault(mesh_id, Mesh.default())
            site.site_type.mesh = mesh
            occupation = {}
            for type_index, concentration in occ["ITCLU CONC"]:
                type_index = int(type_index)
                if not 1 <= type_index <= len(types):
                    raise ValueError(f"Unknown cluster type {type_index}")
                key = (type_index, mesh_id)
                if radial_sections:
                    existing_mesh = radial_type_mesh.setdefault(type_index, mesh_id)
                    if existing_mesh != mesh_id:
                        raise ValueError(
                            f"Cluster type {type_index} is used with several radial meshes"
                        )
                if key not in typed_for_mesh:
                    typed_for_mesh[key] = types[type_index - 1].for_mesh(mesh)
                atomic_type = typed_for_mesh[key]
                fraction = float(concentration)
                occupation[atomic_type] = fraction
            site.occupation = occupation

            shift = shift_rows[index]
            site.embedding.displacement = (
                np.asarray([shift["DQX"], shift["DQY"], shift["DQZ"]]) * alat
            )

        # Native indices for these rows are NQHOST + IQCLU (1-based).
        directions = {}
        for row in self.MAGNETISATION_DIRECTION.DATA():
            number = int(row["IQ"])
            if number in directions:
                raise ValueError(f"Duplicate magnetisation direction for site {number}")
            directions[number] = row
        for i, site in enumerate(atoms.sites, 1):
            number = len(reference) + i
            if number not in directions:
                raise ValueError(f"Missing magnetisation direction for site {number}")
            row = directions[number]
            site.magnetisation = np.array((row["QMTET"], row["QMPHI"]))

        forces = self.FORCES.DATA()
        if forces is not None:
            if len(forces) != len(atoms):
                raise ValueError("FORCES must contain one row per cluster site")
            atoms.set_array("sprkkr_forces", np.column_stack([forces[name] for name in ("FQX", "FQY", "FQZ")]))

        for section in radial_sections:
            section._update_atoms(atoms, read_io_data)
        self.SCF_INFO._update_atoms(atoms, read_io_data)
        atoms._potential = self
        self._atoms = atoms
        return atoms


# Compatibility alias for the pre-refactoring embedded potential API.
ClusterPotential = EmbeddedPotential
