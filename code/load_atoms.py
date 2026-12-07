#!/usr/bin/env python3
"""
Reads the atoms of a cleaned PDB file and gives each atom a size (radius).

load_atoms() gives back three things:
    coords : (N, 3) array with the x, y, z of every atom in Angstroms
    radii  : (N,) array with the van der Waals radius of every atom in Angstroms
    info   : list of N tuples (atom_name, residue_name, chain, residue_number, element)
             atom i is described by coords[i], radii[i] and info[i]

Usage (quick check):  python3 load_atoms.py pdb_files_clean/1M33.pdb
"""

import sys
import numpy as np

# Size of each atom type (van der Waals radius, Angstroms). Protein atoms are
# almost entirely C, N, O, S (P and SE only matter for DNA or selenium files).
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}
DEFAULT_RADIUS = 1.80   # used (with a warning) for any other element

# Radius of the "probe" = a water molecule rolling over the protein surface.
# Used in later steps (finding empty space); kept here so it lives in one place.
PROBE_RADIUS = 1.4


def get_element(line):
    """Element of an ATOM line, e.g. 'C', 'N', 'O', 'S'."""
    # PDB columns 77-78 hold the element symbol (Python index 76:78).
    # If that column is empty, guess from the atom name (columns 13-16): 'CA' -> 'C'.
    return line[76:78].strip().upper() or line[12:16].strip().upper()[:1]


def load_atoms(pdb_path):
    """Read a cleaned PDB file and return (coords, radii, info)."""
    coords, radii, info = [], [], []
    unknown = set()   # elements that have no radius in VDW_RADII

    with open(pdb_path) as f:
        for line in f:
            # ATOM lines are atoms. The cleaned file also keeps the HETATM lines of
            # selenomethionine (MSE), which is part of the chain (see clean_pdb.py).
            if not line.startswith(("ATOM", "HETATM")):
                continue

            element = get_element(line)
            if element in ("H", "D"):             # skip hydrogens, so every file is treated alike
                continue

            # BLOCK 1: read the fixed-width columns
            atom_name = line[12:16].strip()
            res_name = line[17:20].strip()
            chain = line[21]
            res_num = int(line[22:26])
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))

            # BLOCK 2: look up the atom's size by element
            if element in VDW_RADII:
                radius = VDW_RADII[element]
            else:
                radius = DEFAULT_RADIUS
                unknown.add(element)

            coords.append(xyz)
            radii.append(radius)
            info.append((atom_name, res_name, chain, res_num, element))

    if unknown:
        print(f"WARNING: no radius for element(s) {sorted(unknown)}; used {DEFAULT_RADIUS} A")

    return np.array(coords, dtype=float), np.array(radii, dtype=float), info


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 load_atoms.py <cleaned.pdb>")

    coords, radii, info = load_atoms(sys.argv[1])

    elements = {}
    for atom in info:
        elements[atom[4]] = elements.get(atom[4], 0) + 1

    print(f"Atoms loaded:  {len(info)}")
    print(f"Chain(s):      {sorted({a[2] for a in info})}")
    print(f"Residues:      {len({(a[2], a[3]) for a in info})}")
    print(f"Per element:   {elements}")
    print(f"x range:       {coords[:, 0].min():.1f} to {coords[:, 0].max():.1f}")
    print(f"Radius range:  {radii.min()} to {radii.max()}")


if __name__ == "__main__":
    main()