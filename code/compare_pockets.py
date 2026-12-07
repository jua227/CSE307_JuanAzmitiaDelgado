#!/usr/bin/env python3
"""
Compares two pockets, one from each of two proteins. The method is the pocket comparison from pvSOAR (Binkowski, Freeman & Liang, 2004).

The idea: two enzymes can do the same chemistry even if their overall sequences are different, as long as the residues that line the active site pocket are similar and are in a similar 3D arrangement. So I only compare the pockets, in two ways:
  sequence  Are the lining residues similar amino acids, in the same order?
  shape     Once they are matched, are the residues in the same places in space?

How it works:
  BLOCK 1  pocket_pattern   The "surface pattern" of a pocket: its lining residues in chain order as one-letter codes (for example GWLSTHF), plus the position of each residue, which is its 4 backbone atoms N, CA, C and O (set by ATOMS below, and every amino acid has all four).
  BLOCK 2  local_alignment  Smith-Waterman alignment of the two patterns. Each matched pair is scored with the BLOSUM62 table (similar amino acids score high), GAP is subtracted for every skipped residue, and the best scoring stretch is kept. The result is a score and a list of matched residue pairs.
  BLOCK 3  superimpose      Moves one set of matched points onto the other with the best rotation (Kabsch method) and measures how far apart each point still is. RMSD is the typical distance that is left over. All the atoms of all the matched residues are fitted together.
  BLOCK 4  clean_up         The alignment only reads letters in order, so some of its pairs are residues that are in different places in space. This removes them. It fits, gives each residue pair one distance (the RMS of its 4 atom distances), and if the worst pair is more than MAX_PAIR_DISTANCE apart it drops that whole residue pair and fits again. It stops when every pair that is left fits (or when only 3 are left).
  BLOCK 5  compare          cRMSD is the RMSD of all the atoms of the kept residues (in Angstroms). oRMSD is the same after projecting every atom onto a sphere of radius 1 around the center of the kept atoms. That keeps only the directions, so it ignores the size of the pocket (and it has no unit). It is counted per atom, so each residue counts 4 times.

Reading the numbers: similar pockets have a high score, many kept pairs, and a low cRMSD and oRMSD. Always read the RMSD together with the number of kept pairs (residue pairs, not atoms). 3 or 4 pairs can fit well just by chance, but 5 or more that fit well is a strong hit.

Usage:
  python3 compare_pockets.py A.pdb B.pdb              largest pocket of A vs largest pocket of B
  python3 compare_pockets.py A.pdb B.pdb 1 3          pocket rank 1 of A vs pocket rank 3 of B
  python3 compare_pockets.py A.pdb B.pdb 1 all        pocket rank 1 of A vs EVERY pocket of B (10 best shown)
(A.pdb and B.pdb are cleaned files, for example pdb_files_clean/1M33.pdb)
"""

import sys
import numpy as np

from load_atoms import load_atoms, PROBE_RADIUS
from pockets import find_pockets

GAP = 4          # points subtracted for each residue skipped in the alignment
MIN_MATCHED = 3  # a rotation needs at least 3 matched residues
MAX_PAIR_DISTANCE = 3.0   # Angstroms. After fitting, a residue pair farther apart than this is dropped.
ATOMS = ("N", "CA", "C", "O")   # atoms that represent each residue in the shape step.
                                # ("CA",) gives the earlier CA-only version of the comparison.

THREE_TO_ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
                "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
                "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
                "MSE": "M"}     # selenomethionine counts as methionine

# BLOSUM62: score for matching two amino acids. Rows and columns in this order:
AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
BLOSUM62 = np.array([int(x) for x in """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
""".split()]).reshape(20, 20)


# ---------------------------------------------------------------- BLOCK 1
def pocket_pattern(pocket, coords, info, atoms=ATOMS):
    """The surface pattern of one pocket.

    Returns (letters, labels, xyz):
        letters  string of one-letter codes, one per lining residue, in chain order
        labels   the same residues as text, e.g. "SER94"
        xyz      (k, len(atoms), 3) positions of the chosen atoms of each residue
    Residues with an unknown name or missing any of the chosen atoms are left out.
    """
    atom = {(a[0], a[2], a[3]): i for i, a in enumerate(info)}           # (atom name, chain, number) -> atom number
    letters, labels, xyz = "", [], []
    for chain, number, name in pocket["residues"]:                       # already sorted by chain, number
        if name in THREE_TO_ONE and all((n, chain, number) in atom for n in atoms):
            letters += THREE_TO_ONE[name]
            labels.append(f"{name}{number}")
            xyz.append([coords[atom[(n, chain, number)]] for n in atoms])
    return letters, labels, np.array(xyz).reshape(-1, len(atoms), 3)


# ---------------------------------------------------------------- BLOCK 2
def local_alignment(seq_a, seq_b):
    """Smith-Waterman local alignment. Returns (score, pairs).

    pairs is a list of (i, j): residue i of seq_a is matched with residue j of seq_b.

    H[i][j] = best score of an alignment that ENDS at residue i of A and j of B.
    It is the best of four choices:
        0                                   start fresh here
        H[i-1][j-1] + BLOSUM62(a_i, b_j)    match the two residues
        H[i-1][j]   - GAP                   skip a residue of A
        H[i][j-1]   - GAP                   skip a residue of B
    The highest H anywhere is the score. Walking back from that cell, by the
    choice that produced each number, recovers the matched pairs.
    """
    n, m = len(seq_a), len(seq_b)
    H = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match = BLOSUM62[AMINO_ACIDS.index(seq_a[i - 1]), AMINO_ACIDS.index(seq_b[j - 1])]
            H[i, j] = max(0, H[i - 1, j - 1] + match, H[i - 1, j] - GAP, H[i, j - 1] - GAP)

    i, j = np.unravel_index(np.argmax(H), H.shape)                       # best cell: walk back from here
    score, pairs = H[i, j], []
    while i > 0 and j > 0 and H[i, j] > 0:
        match = BLOSUM62[AMINO_ACIDS.index(seq_a[i - 1]), AMINO_ACIDS.index(seq_b[j - 1])]
        if H[i, j] == H[i - 1, j - 1] + match:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif H[i, j] == H[i - 1, j] - GAP:
            i -= 1
        else:
            j -= 1
    return int(score), pairs[::-1]


# ---------------------------------------------------------------- BLOCK 3
def superimpose(P, Q, move_centers=True):
    """Distance between each pair of points of P and Q (k, 3) after the best rotation of P onto Q.

    Kabsch method:
    1. Shift both sets so their centers sit at the origin (skipped for oRMSD,
       where the points are already directions from a common center).
    2. Build the 3x3 matrix P^T Q and split it with SVD; the rotation that
       brings P closest to Q is R = V D U^T. D only flips one axis when needed,
       so the result is a pure rotation and never a mirror image.
    3. Return the leftover distance of every pair, shape (k,).
    """
    if move_centers:
        P, Q = P - P.mean(axis=0), Q - Q.mean(axis=0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return np.sqrt((((R @ P.T).T - Q) ** 2).sum(axis=1))


def rmsd(distances):
    """Root mean square of the pair distances."""
    return float(np.sqrt((distances ** 2).mean()))


# ---------------------------------------------------------------- BLOCK 4
def residue_distances(P, Q):
    """P, Q: (k, m, 3), m atoms for each of k residues. Fit all k*m points together and
    return one distance per residue: the RMS of its m atom distances, shape (k,)."""
    k, m, _ = P.shape
    d = superimpose(P.reshape(-1, 3), Q.reshape(-1, 3))
    return np.sqrt((d.reshape(k, m) ** 2).mean(axis=1))


def clean_up(pairs, xyz_a, xyz_b):
    """Drop matched residue pairs that do not fit in space. Returns the pairs that are kept.

    Repeat: fit all atoms of the current pairs; if the worst residue pair is more than
    MAX_PAIR_DISTANCE apart, remove that whole pair. Stop when the worst pair fits, or
    when only MIN_MATCHED pairs are left.
    """
    kept = list(pairs)
    while len(kept) > MIN_MATCHED:
        d = residue_distances(xyz_a[[i for i, _ in kept]], xyz_b[[j for _, j in kept]])
        worst = int(np.argmax(d))
        if d[worst] <= MAX_PAIR_DISTANCE:
            break
        del kept[worst]
    return kept


# ---------------------------------------------------------------- BLOCK 5
def compare(pattern_a, pattern_b):
    """Compare two surface patterns. Returns a dict:

        score      Smith-Waterman score of the two letter strings
        matched    number of residue pairs matched by the alignment
        kept       number of residue pairs left after clean_up
        pairs      every matched pair as (label in A, label in B, kept True/False)
        raw_crmsd  RMSD of ALL matched atoms, before clean_up (Angstroms)
        crmsd      RMSD of the atoms of the kept residues (Angstroms)
        ormsd      RMSD of the kept atoms' directions on a unit sphere
    The three RMSD values are None if the alignment matched fewer than MIN_MATCHED pairs.
    """
    (seq_a, lab_a, xyz_a), (seq_b, lab_b, xyz_b) = pattern_a, pattern_b
    score, pairs = local_alignment(seq_a, seq_b)
    result = {"score": score, "matched": len(pairs), "kept": 0,
              "raw_crmsd": None, "crmsd": None, "ormsd": None,
              "pairs": [(lab_a[i], lab_b[j], False) for i, j in pairs]}
    if len(pairs) < MIN_MATCHED:
        return result

    flat = lambda xyz, idx: xyz[idx].reshape(-1, 3)                      # all atoms of the chosen residues
    result["raw_crmsd"] = rmsd(superimpose(flat(xyz_a, [i for i, _ in pairs]), flat(xyz_b, [j for _, j in pairs])))
    kept = clean_up(pairs, xyz_a, xyz_b)
    P = flat(xyz_a, [i for i, _ in kept])
    Q = flat(xyz_b, [j for _, j in kept])
    result["kept"] = len(kept)
    result["pairs"] = [(lab_a[i], lab_b[j], (i, j) in kept) for i, j in pairs]
    result["crmsd"] = rmsd(superimpose(P, Q))
    # oRMSD: turn each atom into a direction (length 1) from the center of the kept atoms
    P, Q = P - P.mean(axis=0), Q - Q.mean(axis=0)
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    result["ormsd"] = rmsd(superimpose(P, Q, move_centers=False))
    return result


def load_pockets(clean_path):
    """Atoms and ranked pockets of one cleaned PDB file."""
    coords, radii, info = load_atoms(clean_path)
    return coords, info, find_pockets(coords, radii, info, PROBE_RADIUS)


def show(value):
    return "   -" if value is None else f"{value:.2f}"


def main():
    if len(sys.argv) not in (3, 5):
        sys.exit("Usage: python3 compare_pockets.py <A.pdb> <B.pdb> [rank_in_A rank_in_B | rank_in_A all]")
    rank_a = int(sys.argv[3]) if len(sys.argv) == 5 else 1
    rank_b = sys.argv[4] if len(sys.argv) == 5 else "1"

    coords_a, info_a, pockets_a = load_pockets(sys.argv[1])
    coords_b, info_b, pockets_b = load_pockets(sys.argv[2])
    pattern_a = pocket_pattern(pockets_a[rank_a - 1], coords_a, info_a)

    line = "-" * 78
    print("POCKET COMPARISON")
    print(line)
    print(f"  A: {sys.argv[1]}   pocket rank {rank_a} of {len(pockets_a)}   "
          f"({len(pattern_a[0])} lining residues)")
    print(f"     pattern: {pattern_a[0]}")

    if rank_b == "all":                                   # one pocket of A against every pocket of B
        print(f"  B: {sys.argv[2]}   every pocket ({len(pockets_b)})")
        print(line)
        print("  rank in B   residues   score   matched   kept   cRMSD (A)   oRMSD")
        rows = []
        for p in pockets_b:
            pattern_b = pocket_pattern(p, coords_b, info_b)
            rows.append((p["rank"], len(pattern_b[0]), compare(pattern_a, pattern_b)))
        for rank, size, r in sorted(rows, key=lambda x: (-x[2]["kept"], -x[2]["score"]))[:10]:
            print(f"  {rank:>9}   {size:>8}   {r['score']:>5}   {r['matched']:>7}   {r['kept']:>4}   "
                  f"{show(r['crmsd']):>9}   {show(r['ormsd']):>5}")
        print(line)
        print("  The 10 best, sorted by kept pairs, then score.")
        print("  The top line is the pocket of B most similar to the pocket of A.")
        return

    pattern_b = pocket_pattern(pockets_b[int(rank_b) - 1], coords_b, info_b)
    r = compare(pattern_a, pattern_b)
    print(f"  B: {sys.argv[2]}   pocket rank {rank_b} of {len(pockets_b)}   "
          f"({len(pattern_b[0])} lining residues)")
    print(f"     pattern: {pattern_b[0]}")
    print(line)
    print(f"  Sequence score (Smith-Waterman, BLOSUM62, gap {GAP}):      {r['score']}")
    print(f"  Residue pairs matched by the alignment:                {r['matched']}")
    print(f"  Residue pairs kept after clean-up (within {MAX_PAIR_DISTANCE} A):     {r['kept']}")
    print(f"  cRMSD of kept pairs ({'+'.join(ATOMS)} positions, Angstroms): {show(r['crmsd'])}"
          f"      (all matched pairs, before clean-up: {show(r['raw_crmsd']).strip()})")
    print(f"  oRMSD of kept pairs (directions on a unit sphere):     {show(r['ormsd'])}")
    print(line)
    print("  Matched pairs (A - B):")
    for a, b, kept in r["pairs"]:
        same = "same amino acid" if a[:3] == b[:3] else ""
        print(f"    {a:<8} - {b:<8} {'kept   ' if kept else 'dropped'}  {same}")


if __name__ == "__main__":
    main()
