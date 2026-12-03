"""SCF convergence state shared by ordinary and embedded potentials."""


class PotentialScfState:
    def is_scf_converged(self, atoms=None):
        """Use physical state when materialized, native status for a raw file."""
        if atoms is None:
            atoms = self._atoms
        if atoms is not None:
            return atoms.sprkkr_is_scf_converged()
        return self.SCF_INFO.SCFSTATUS() == "CONVERGED"
