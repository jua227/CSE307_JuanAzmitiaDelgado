#!/usr/bin/env python3
"""
Finds which pocket is the ligand binding site, so that we can check if it is the largest one. This is the experiment from Table 1 of Liang, Edelsbrunner & Woodward (1998).

How it works:
  BLOCK 1  read_het_molecules  Reads every non-protein molecule from the RAW pdb file (the cleaned file does not have them). Water and modified amino acids are skipped. One molecule is one (name, chain, number) group of HETATM lines.
  BLOCK 2  contact_atoms       The protein atoms that are within CONTACT_DISTANCE of any atom of a molecule.
  BLOCK 3  choose_ligand       Decides which molecule is "the ligand". It is the name that was given, or if none was given, the biggest molecule that touches the protein (if tied, the one that touches more protein atoms). Real ligands are preferred over additives (crystallization ions, solvents, sugars on the surface, and single-atom ions). An additive is only picked when nothing else is bound, and it gets labeled as one. All the molecules with the chosen name count together as the ligand.
  BLOCK 4  binding_pockets     A pocket or void is (part of) the binding site if at least one of its lining atoms is a contact atom, which is the rule in the paper. The main binding pocket is the one with the most contact atoms.

Usage:  python3 binding_site.py pdb_files/1A8S.pdb pdb_files_clean/1A8S.pdb [LIGAND_NAME]
"""

import sys
import numpy as np

from clean_pdb import read_modified_residues, residue_id, ALTLOC_INDEX
from load_atoms import load_atoms, get_element, PROBE_RADIUS
from pockets import find_pockets

CONTACT_DISTANCE = 4.0      # Angstroms, center to center
WATER = ("HOH", "DOD", "WAT")

# Molecules that are in the crystal but are not a substrate, cofactor or inhibitor.
# A single-atom molecule (metal or halide ion) also counts as an additive.
ADDITIVES = ("SO4", "PO4", "ACT", "ACY", "GOL", "EDO", "DMS",      # ions and solvents from crystallization
             "NAG", "NDG", "MAN", "BMA", "FUC", "XYS")             # sugars attached to the protein surface


# ---------------------------------------------------------------- BLOCK 1
def read_het_molecules(raw_path):
    """Return {(name, chain, number): (k, 3) array of atom positions} for every HET molecule."""
    modified = read_modified_residues(raw_path)
    molecules = {}
    with open(raw_path) as f:
        for line in f:
            if line.startswith("ENDMDL"):             # files with several models: use the first
                break
            if not line.startswith("HETATM") or line[17:20] in WATER:
                continue
            if residue_id(line) in modified or line[ALTLOC_INDEX] not in (" ", "A"):
                continue
            if get_element(line) in ("H", "D"):
                continue
            key = (line[17:20].strip(), line[21], line[22:27].strip())
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            molecules.setdefault(key, []).append(xyz)
    return {key: np.array(xyz) for key, xyz in molecules.items()}


# ---------------------------------------------------------------- BLOCK 2
def contact_atoms(coords, molecule_xyz, distance=CONTACT_DISTANCE):
    """Numbers of the protein atoms within `distance` of any atom of the molecule."""
    d2 = ((coords[:, None, :] - molecule_xyz[None, :, :]) ** 2).sum(axis=2)
    return set(np.flatnonzero((d2 <= distance ** 2).any(axis=1)).tolist())


# ---------------------------------------------------------------- BLOCK 3
def is_additive(name, n_atoms_per_molecule):
    """True if a molecule is an additive rather than a real ligand (see ADDITIVES)."""
    return name in ADDITIVES or n_atoms_per_molecule == 1


def choose_ligand(coords, molecules, wanted="", distance=CONTACT_DISTANCE):
    """Pick the ligand. Returns (name, kind, number of ligand atoms, set of protein contact atoms).

    kind is "ligand" (a real ligand) or "additive" (only additives are bound).
    Molecules that touch no atom of the cleaned chain are ignored (they belong
    to another copy of the protein in the crystal). Returns ("", "", 0, set())
    if nothing is left.
    """
    touching = {}                                     # key -> contact atoms
    for key, xyz in molecules.items():
        contacts = contact_atoms(coords, xyz, distance)
        if contacts:
            touching[key] = contacts
    if not touching and not wanted:
        return "", "", 0, set()

    if wanted:
        name = wanted
    else:
        real = [k for k in touching if not is_additive(k[0], len(molecules[k]))]
        pool = real or list(touching)                 # additives only if nothing else is bound
        name = max(pool, key=lambda k: (len(molecules[k]), len(touching[k])))[0]

    keys = [k for k in touching if k[0] == name]
    n_atoms = sum(len(molecules[k]) for k in keys)
    contacts = set().union(*(touching[k] for k in keys)) if keys else set()
    additive = bool(keys) and is_additive(name, len(molecules[keys[0]]))
    return name, "additive" if additive else "ligand", n_atoms, contacts


# ---------------------------------------------------------------- BLOCK 4
def binding_pockets(pockets, contacts):
    """The pockets with at least one lining atom in contact with the ligand.

    Returns a list of (pocket, number of contact atoms lining it), most contact
    atoms first. The first entry is the main binding pocket.
    """
    hits = []
    for p in pockets:
        shared = len(contacts & set(p["atoms"]))
        if shared:
            hits.append((p, shared))
    hits.sort(key=lambda h: (-h[1], h[0]["rank"]))
    return hits


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit("Usage: python3 binding_site.py <raw.pdb> <cleaned.pdb> [LIGAND_NAME]")
    coords, radii, info = load_atoms(sys.argv[2])
    pockets = find_pockets(coords, radii, info, PROBE_RADIUS)
    molecules = read_het_molecules(sys.argv[1])
    name, kind, n_atoms, contacts = choose_ligand(coords, molecules,
                                                  sys.argv[3] if len(sys.argv) == 4 else "")

    print(f"{len(pockets)} pockets + voids, {len(molecules)} HET molecule(s): "
          + " ".join(f"{k[0]}:{k[1]}{k[2]}" for k in molecules))
    if not contacts:
        sys.exit(f"No ligand '{name}' in contact with the protein.")
    print(f"Ligand: {name}  ({kind}, {n_atoms} atoms, {len(contacts)} protein atoms in contact)")
    print("binding pockets, main one first:  rank  kind  mouths  volume(A^3)  contact atoms")
    for p, shared in binding_pockets(pockets, contacts):
        print(f"{p['rank']:>38}  {p['kind']:<6}{p['mouths']:>4}  {p['volume']:>11.1f}  {shared:>13}")


if __name__ == "__main__":
    main()
