"""
Experiment 2: the comparison of four protein pairs (one positive, one intermediate, two negative).

For each pair, the largest pocket of protein A (rank 1) is compared with every pocket of protein B using compare() from compare_pockets.py. The "best" pocket of B is the one with the most kept pairs (ties go to the higher score).

Usage:  python3 run_pairs.py [clean_folder] [results.csv]   (defaults: pdb_files_clean  results_pairs.csv)
Change PAIRS below to use other pairs.
"""

import csv
import sys
from compare_pockets import load_pockets, pocket_pattern, compare, show, ATOMS

# (label, protein A, protein B)
PAIRS = [
    ("positive",     "1M33", "1A8S"),
    ("intermediate", "1M33", "2DHC"),
    ("negative",     "1M33", "1CIL"),
    ("negative",     "1M33", "1SNC"),
]
RANK_A = 1
BACKGROUND_KEPT = 5   # "kept" at or above this is counted as a strong hit (see NOTES)


def run_pair(folder, id_a, id_b):
    coords_a, info_a, pockets_a = load_pockets(f"{folder}/{id_a}.pdb")
    coords_b, info_b, pockets_b = load_pockets(f"{folder}/{id_b}.pdb")
    pattern_a = pocket_pattern(pockets_a[RANK_A - 1], coords_a, info_a)
    rows = []
    for p in pockets_b:
        pattern_b = pocket_pattern(p, coords_b, info_b)
        rows.append((p["rank"], len(pattern_b[0]), compare(pattern_a, pattern_b)))
    best = max(rows, key=lambda x: (x[2]["kept"], x[2]["score"]))
    top_score = max((r for r in rows if r[2]["kept"] >= 3), key=lambda x: x[2]["score"], default=None)
    n_strong = sum(1 for r in rows if r[2]["kept"] >= BACKGROUND_KEPT)
    return len(pockets_b), best, top_score, n_strong


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "pdb_files_clean"
    out_csv = sys.argv[2] if len(sys.argv) > 2 else "results_pairs.csv"
    line = "-" * 103
    print("THREE-PAIR VALIDATION")
    print(f"  Pocket rank {RANK_A} of protein A against every pocket of protein B")
    print(line)
    print(f"  {'pair':<19}{'type':<13}{'pockets':>7}  | {'best pocket (most kept pairs)':<46}| "
          f"{'highest score*':<16}| strong")
    print(f"  {'':<19}{'':<13}{'in B':>7}  | {'rank  res  score  matched  kept  cRMSD  oRMSD':<46}| "
          f"{'rank  score':<16}| hits**")
    print(line)
    csv_rows = []
    for label, a, b in PAIRS:
        n, best, top, strong = run_pair(folder, a, b)
        rank, size, r = best
        best_txt = f"{rank:>4}  {size:>3}  {r['score']:>5}  {r['matched']:>7}  {r['kept']:>4}  {show(r['crmsd']):>5}  {show(r['ormsd']):>5}"
        top_txt = f"{top[0]:>4}  {top[2]['score']:>5}" if top else "   -      -"
        print(f"  {a + ' vs ' + b:<19}{label:<13}{n:>7}  | {best_txt:<46}| {top_txt:<16}| {strong:>3}")
        csv_rows.append([f"{a} vs {b}", label, n, rank, size, r["score"], r["matched"], r["kept"],
                         "" if r["crmsd"] is None else round(r["crmsd"], 3),
                         "" if r["ormsd"] is None else round(r["ormsd"], 3),
                         top[0] if top else "", top[2]["score"] if top else "", strong])
    print(line)
    print("  res   = lining residues of that pocket of B")
    print("  kept  = residue pairs still superimposable (all atoms) within 3.0 A after clean-up")
    print(f"  cRMSD = {','.join(ATOMS)} positions in Angstroms; oRMSD = directions from the center, no unit")
    print(f"  *  highest Smith-Waterman score among pockets of B with at least 3 kept pairs")
    print(f"  ** number of pockets of B with at least {BACKGROUND_KEPT} kept pairs")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "type", "pockets_in_B", "best_rank_in_B", "best_residues", "score", "matched",
                    "kept", "cRMSD", "oRMSD", "highest_score_rank", "highest_score", f"pockets_with_{BACKGROUND_KEPT}_or_more_kept"])
        w.writerows(csv_rows)
    print(f"\n  Saved to {out_csv}")


if __name__ == "__main__":
    main()
