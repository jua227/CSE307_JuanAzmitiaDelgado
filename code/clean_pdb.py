#!/usr/bin/env python3
"""
Cleans a raw PDB file so that only the protein atoms of the first chain are left.

I go through the file line by line and either keep or drop each line:
  1. Info lines (HEADER, TITLE, COMPND, SOURCE, END): keep
  2. ATOM lines: keep only if they are in the first chain and are not a second "alternate location" copy of an atom
  3. The first TER line (the end of the first chain): keep
  4. HETATM lines of modified amino acids: keep, using the same test as for ATOM lines
  5. Everything else (ligands, water, ions, REMARK, SEQRES, other TER lines): drop

Rule 4 is there because some amino acids in the chain are modified, for example selenomethionine (MSE) instead of methionine. The PDB file lists them as HETATM even though they are part of the protein. If I dropped them there would be a fake hole in the protein and the pocket finder would report it as a pocket. The file says which residues these are with MODRES lines.

The "first chain" is the chain of the first ATOM line in the file.

Usage:  python3 clean_pdb.py pdb_files/1M33.pdb pdb_files_clean/1M33.pdb
(download_pdbs.py also imports clean_pdb_file from here.)
"""

import sys
from pathlib import Path

INFO_PREFIXES = ("HEADER", "TITLE", "COMPND", "SOURCE", "END")

# PDB lines are fixed-width columns. Python counts from 0, so PDB column 17 is
# index 16 and PDB column 22 is index 21.
ALTLOC_INDEX = 16   # alternate-location letter (blank if the atom has one position)
CHAIN_INDEX = 21    # chain ID letter (A, B, C, ...)



def residue_id(line):
    """(residue name, chain, residue number + insertion code) of an ATOM/HETATM line."""
    return (line[17:20], line[21], line[22:27])


def read_modified_residues(input_path):
    """Return the set of residue ids that the file's MODRES lines declare as modified amino acids.

    MODRES line layout: residue name in columns 13-15, chain in column 17,
    residue number + insertion code in columns 19-23.
    """
    modified = set()
    with open(input_path) as infile:
        for line in infile:
            if line.startswith("MODRES"):
                modified.add((line[12:15], line[16], line[18:23]))
    return modified


def find_first_chain(input_path):
    """Return the chain ID of the first ATOM line in the file."""
    with open(input_path) as infile:
        for line in infile:
            if line.startswith("ATOM"):
                return line[CHAIN_INDEX]
    sys.exit(f"Error: no ATOM lines found in {input_path}")


def clean_pdb_file(input_path, output_path):
    """Write the cleaned copy of one PDB file. Returns (lines_kept, lines_total)."""
    first_chain = find_first_chain(input_path)
    modified = read_modified_residues(input_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    kept = total = 0
    first_ter_seen = False

    with open(input_path) as infile, open(output_path, "w") as outfile:
        for line in infile:
            total += 1

            if line.startswith(INFO_PREFIXES):                    # rule 1
                keep = True
            elif line.startswith("ATOM"):                         # rule 2
                # Some atoms are listed in two alternate positions (A and B).
                # Keeping both would put two atoms almost on top of each other
                # and break the geometry, so keep only blank or "A".
                keep = (line[CHAIN_INDEX] == first_chain
                        and line[ALTLOC_INDEX] in (" ", "A"))
            elif line.startswith("TER"):                          # rule 3
                keep = not first_ter_seen
                first_ter_seen = True
            elif line.startswith("HETATM") and residue_id(line) in modified:   # rule 4
                keep = (line[CHAIN_INDEX] == first_chain
                        and line[ALTLOC_INDEX] in (" ", "A")
                        and not first_ter_seen)
            else:                                                 # rule 5
                keep = False

            if keep:
                outfile.write(line)
                kept += 1

    return kept, total


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 clean_pdb.py <input.pdb> <output.pdb>")

    kept, total = clean_pdb_file(sys.argv[1], sys.argv[2])
    print(f"Cleaned {sys.argv[1]} -> {sys.argv[2]}  "
          f"(chain {find_first_chain(sys.argv[1])} only, {kept}/{total} lines kept)")


if __name__ == "__main__":
    main()