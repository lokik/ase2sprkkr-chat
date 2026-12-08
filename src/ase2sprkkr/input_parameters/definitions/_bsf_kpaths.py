"""Native BSF k-path choices and their lattice-specific descriptions."""

from ...physics.lattice_data import bravais_number


kpaths_full = {
    4: {
        "name": "orthorhombic primitive",
        "paths": {
            1: ("full standard path",
                "Γ-Σ-X-G-U-A-Z-Λ-Γ-∆-Y-H-T-B-Z + X-D-S-C-Y + U-P-R-E-T + S-Q-T"),
            2: ("reduced standard path",
                "Γ-Σ-X-G-U-A-Z-Λ-Γ-∆-Y-H-T-B-Z"),
            3: ("short standard path",
                "Γ-Σ-X-G-U-A-Z-Λ-Γ"),
            4: ("secondary standard path",
                "Γ-∆-Y-H-T-B-Z"),
            5: ("Γ-X direction",
                "Γ-Σ-X"),
            6: ("Γ-Y direction",
                "Γ-∆-Y"),
            7: ("X-Γ and Γ-Y directions",
                "X-Σ-Γ + Γ-∆-Y"),
        },
    },

    11: {
        "name": "hexagonal primitive",
        "paths": {
            1: ("full standard path",
                "Γ-Σ-M-T'-K-T-Γ-∆-A-R-L-S'-H-S-A + M-U-L + K-P-H"),
            2: ("reduced standard path",
                "Γ-Σ-M-T'-K-T-Γ-∆-A-R-L-S'-H-S-A"),
            3: ("short standard path",
                "Γ-Σ-M-T'-K-T-Γ-∆-A"),
            4: ("Γ-M direction",
                "Γ-Σ-M"),
            5: ("K-Γ direction",
                "K-T-Γ"),
        },
    },

    12: {
        "name": "cubic primitive",
        "paths": {
            1: ("full standard path",
                "Γ-∆-X-Y-M-V-R-Λ-Γ-Σ-M"),
            2: ("reduced standard path",
                "Γ-∆-X-Y-M-V-R-Λ-Γ"),
            3: ("short standard path",
                "Γ-∆-X-Y-M-V-R"),
            4: ("Γ-X-M path",
                "Γ-∆-X-Y-M"),
            5: ("three principal Γ-axis directions",
                "Γ-∆-X + Γ-∆-Y + Γ-∆-Z"),
        },
    },

    13: {
        "name": "cubic face-centered",
        "paths": {
            0: ("default path",
                "Γ-∆-X"),
            1: ("full standard path",
                "X-∆-Γ-Λ-L-Q-W-N-K-Σ-Γ + L-M-U-S-X-Z-W-B-U"),
            2: ("reduced standard path",
                "X-∆-Γ-Λ-L-Q-W-N-K-Σ-Γ"),
            3: ("short standard path",
                "X-∆-Γ-Λ-L"),
            4: ("Γ-X direction",
                "Γ-∆-X"),
            5: ("Γ-L direction",
                "Γ-Λ-L"),
            6: ("three principal Γ-axis directions",
                "Γ-∆-X + Γ-∆-Y + Γ-∆-Z"),
            10: ("alternative full path with L-K branch",
                 "X-∆-Γ-Λ-L + L-?-K + W-N-K-Σ-Γ + L-M-U-S-X-Z-W-B-U"),
        },
    },

    14: {
        "name": "cubic body-centered",
        "paths": {
            0: ("default path",
                "Γ-D-H"),
            1: ("full standard path",
                "Γ-D-H-G-N-Σ-Γ-Λ-P-F-H + N-D-P"),
            2: ("reduced standard path",
                "Γ-D-H-G-N-Σ-Γ-Λ-P-F-H"),
            3: ("short standard path",
                "Γ-D-H-G-N-Σ-Γ-Λ-P"),
            4: ("Γ-H-N-Γ path",
                "Γ-D-H-G-N-Σ-Γ"),
            5: ("Γ-H direction",
                "Γ-D-H"),
            6: ("three principal Γ-axis directions",
                "Γ-∆-X + Γ-∆-Y + Γ-∆-Z"),
        },
    },
}


def _summarize_kpaths():
    choices = {}
    for bravais, data in kpaths_full.items():
        for number, (description, _) in data["paths"].items():
            choices.setdefault(number, {}).setdefault(description, []).append(bravais)
    return {
        number: "; ".join(f"{description} ({', '.join(map(str, lattices))})"
                          for description, lattices in choices[number].items())
        for number in sorted(choices)
    }


kpaths = _summarize_kpaths()


def kpaths_for_atoms(atoms_or_bravais):
    bravais = bravais_number(atoms_or_bravais)
    return dict(kpaths_full.get(bravais, {}).get("paths", {}))


def kpaths_cli_help(width=88):
    lines = [
        " Valid values for the given Bravais lattice",
        " ------------------------------------------",
        "  ",
    ]

    for bravais, data in kpaths_full.items():
        lines.append(f"{bravais:2}:  {data['name']}")

        for kpath, (description, path) in data["paths"].items():
            prefix = f"    {kpath:2}  {description}"
            path_indent = " " * 8

            if len(prefix) + 2 + len(path) <= width:
                lines.append(f"{prefix:<40}  {path}")
            else:
                lines.append(prefix)
                lines.append(f"{path_indent}{path}")

        lines.append("")

    lines.append(" other Bravais lattices require manual k-path settings")
    return "\n".join(lines).rstrip()
