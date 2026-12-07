"""
How rare is a good pocket match? (I use this in place of the P-values in the paper)

Compares every pocket of protein A with every pocket of protein B (by default 1M33 vs 1A8S: 60 x 38 = 2,280 pairs) using compare() from compare_pockets.py, and counts how many pairs reach each number of kept residue pairs. If only the pair that has the known shared active site reaches a high count, then a match like that is rare and does not just come from chance.

This is a count over one protein pair, it is not a statistical P-value.

Usage:  python3 run_background.py [clean_folder] [protein_A] [protein_B] [all_pairs.csv]
        (defaults: pdb_files_clean 1M33 1A8S, no csv). The optional csv lists every pocket pair.
"""

import csv
import sys
from collections import Counter
from compare_pockets import load_pockets, pocket_pattern, compare, ATOMS

STRONG_KEPT = 5      # same "strong hit" threshold as run_pairs.py


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "pdb_files_clean"
    id_a = sys.argv[2] if len(sys.argv) > 2 else "1M33"
    id_b = sys.argv[3] if len(sys.argv) > 3 else "1A8S"
    out_csv = sys.argv[4] if len(sys.argv) > 4 else None
    coords_a, info_a, pockets_a = load_pockets(f"{folder}/{id_a}.pdb")
    coords_b, info_b, pockets_b = load_pockets(f"{folder}/{id_b}.pdb")
    patterns_a = [pocket_pattern(p, coords_a, info_a) for p in pockets_a]
    patterns_b = [pocket_pattern(p, coords_b, info_b) for p in pockets_b]

    rows = []                                        # (rank in A, rank in B, kept, score, cRMSD, oRMSD)
    for pa, pat_a in zip(pockets_a, patterns_a):
        for pb, pat_b in zip(pockets_b, patterns_b):
            r = compare(pat_a, pat_b)
            rows.append((pa["rank"], pb["rank"], r["kept"], r["score"], r["crmsd"], r["ormsd"]))

    line = "-" * 70
    print(f"BACKGROUND: every pocket of {id_a} ({len(pockets_a)}) vs every pocket of {id_b} ({len(pockets_b)})"
          f" = {len(rows)} pairs   [atoms: {','.join(ATOMS)}]")
    print(line)
    print("  kept residue pairs   number of pocket pairs")
    for kept, count in sorted(Counter(r[2] for r in rows).items()):
        print(f"  {kept:>18}   {count:>6}")
    print(line)
    for threshold in (STRONG_KEPT, 6, 8):
        print(f"  pairs with {threshold} or more kept: {sum(r[2] >= threshold for r in rows)}")
    print(line)
    print(f"  Pairs with {STRONG_KEPT} or more kept (rank in {id_a}, rank in {id_b}, kept, score, cRMSD, oRMSD):")
    for a, b, kept, score, c, o in sorted((r for r in rows if r[2] >= STRONG_KEPT), key=lambda r: (-r[2], -r[3])):
        print(f"    {a:>4} {b:>4}  {kept:>3}  {score:>4}  {c:>5.2f}  {o:>5.2f}")
    print("  (a count over this one protein pair, not a statistical P-value)")
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank_in_A", "rank_in_B", "kept", "score", "cRMSD", "oRMSD"])
            w.writerows([a, b, k, s, "" if c is None else round(c, 4), "" if o is None else round(o, 4)]
                        for a, b, k, s, c, o in rows)
        print(f"  All {len(rows)} pairs saved to {out_csv}")


if __name__ == "__main__":
    main()
