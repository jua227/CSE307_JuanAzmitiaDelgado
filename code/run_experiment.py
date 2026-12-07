#!/usr/bin/env python3
"""
Runs the binding-site experiment on a whole dataset (one row per protein).

The question (Liang, Edelsbrunner & Woodward 1998): is the ligand binding site the largest pocket or void of the protein?

For every protein in the dataset csv it does this:
  1. Downloads the raw PDB file (skipped if it is already there) and cleans it   (download_pdbs.py, clean_pdb.py)
  2. Loads the atoms                                                             (load_atoms.py)
  3. Finds and ranks all the pockets and voids                                   (pockets.py)
  4. Picks the ligand and finds the main binding pocket and its rank             (binding_site.py)

The main result only uses proteins that have a real ligand (a substrate, cofactor or inhibitor). Proteins where the only bound molecule is an additive (a crystallization ion or solvent, or a sugar on the surface, the list is ADDITIVES in binding_site.py) are still measured and shown, and they are marked "additive". The summary also gives the numbers with them included.

Then it writes one line per protein to the results csv and prints a report with a progress list, a results table, a summary and notes.

Dataset csv columns:
    pdb_id   required
    ligand   optional. The HET name of the ligand (for example FAD). If it is blank the ligand is chosen automatically.
    protein  optional. A name, only used to make the report easier to read.
    (any other columns are ignored, so the file can also have notes)

Usage:  python3 run_experiment.py dataset.csv results.csv [contact_distance]
        contact_distance is optional (default 4.0 Angstroms).
"""

import contextlib
import csv
import io
import sys
import numpy as np

from download_pdbs import download_pdb, RAW_DIR, CLEAN_DIR
from clean_pdb import clean_pdb_file
from load_atoms import load_atoms, PROBE_RADIUS
from pockets import find_pockets
from binding_site import read_het_molecules, choose_ligand, binding_pockets, CONTACT_DISTANCE

COLUMNS = ["pdb_id", "status", "atoms", "residues", "pockets", "voids", "ligand", "ligand_type", "ligand_atoms",
           "contact_atoms", "main_rank", "main_kind", "main_mouths", "main_volume",
           "largest_volume", "all_binding_ranks", "het_molecules"]
LINE = "-" * 118


def run_one(pdb_id, wanted_ligand, distance):
    """All the measurements for one protein, as a dict (keys = COLUMNS)."""
    row = {"pdb_id": pdb_id, "status": "ok"}
    raw_path = download_pdb(pdb_id)
    if raw_path is None:
        row["status"] = "download failed"
        return row
    clean_path = CLEAN_DIR / f"{pdb_id}.pdb"
    if not clean_path.exists():            # stage 0 of runProject.py already cleaned every file
        clean_pdb_file(raw_path, clean_path)

    coords, radii, info = load_atoms(clean_path)
    pockets = find_pockets(coords, radii, info, PROBE_RADIUS)
    n_void = sum(p["kind"] == "void" for p in pockets)
    row.update(atoms=len(coords), residues=len({(a[2], a[3]) for a in info}),
               pockets=len(pockets) - n_void, voids=n_void,
               largest_volume=round(pockets[0]["volume"], 1) if pockets else "")

    molecules = read_het_molecules(raw_path)
    names = sorted({k[0] for k in molecules})
    row["het_molecules"] = " ".join(f"{nm}x{sum(k[0] == nm for k in molecules)}" for nm in names)
    name, kind, n_atoms, contacts = choose_ligand(coords, molecules, wanted_ligand, distance)
    row.update(ligand=name, ligand_type=kind, ligand_atoms=n_atoms, contact_atoms=len(contacts))
    if not contacts:
        row["status"] = "no ligand in contact"
        return row
    hits = binding_pockets(pockets, contacts)
    if not hits:
        row["status"] = "ligand not in any pocket"
        return row
    main = hits[0][0]
    row.update(main_rank=main["rank"], main_kind=main["kind"], main_mouths=main["mouths"],
               main_volume=round(main["volume"], 1),
               all_binding_ranks=" ".join(str(r) for r in sorted(p["rank"] for p, _ in hits)))
    return row


def verdict(rank):
    """Short answer to the experiment's question for one protein."""
    return {1: "YES, largest", 2: "no, 2nd largest"}.get(rank, f"no, rank {rank}")


def print_table(rows, names):
    """The results table: one protein per line, in three groups."""
    head = (f"{'PDB':<5} {'protein':<30} {'atoms':>5} {'pockets':>8} {'voids':>6}   {'ligand':<7}"
            f"{'site is largest?':<17} {'type':<7}{'mouths':>6} {'volume':>8}   other ranks touched")
    groups = [("REAL LIGAND (main result)", lambda r: r["status"] == "ok" and r["ligand_type"] == "ligand"),
              ("ADDITIVE ONLY (crystallization ion/solvent or surface sugar; not in the main result)",
               lambda r: r["status"] == "ok" and r["ligand_type"] == "additive"),
              ("NOT MEASURED", lambda r: r["status"] != "ok")]
    print("\nRESULTS   (rank 1 = largest pocket/void of that protein; volume in cubic Angstroms)")
    for title, test in groups:
        members = [r for r in rows if test(r)]
        if not members:
            continue
        print(LINE)
        print(f"{title}: {len(members)} protein(s)")
        print(head if title != "NOT MEASURED" else f"{'PDB':<5} {'protein':<30} {'ligand':<7}reason")
        print(LINE)
        for r in members:
            name = names.get(r["pdb_id"], "")[:30]
            if r["status"] != "ok":
                print(f"{r['pdb_id']:<5} {name:<30} {r.get('ligand', ''):<7}{r['status']}")
                continue
            others = [x for x in r["all_binding_ranks"].split() if x != str(r["main_rank"])]
            print(f"{r['pdb_id']:<5} {name:<30} {r['atoms']:>5} {r['pockets']:>8} {r['voids']:>6}   "
                  f"{r['ligand']:<7}{verdict(r['main_rank']):<17} {r['main_kind']:<7}"
                  f"{r['main_mouths']:>6} {r['main_volume']:>8.0f}   {' '.join(others) or '-'}")
    print(LINE)


def print_summary(rows):
    """The numbers that answer the experiment's question, for the main set and for all measured."""
    done = [r for r in rows if r["status"] == "ok"]
    real = [r for r in done if r["ligand_type"] == "ligand"]
    print(f"\nSUMMARY   ({len(rows)} proteins in dataset: {len(real)} with a real ligand, "
          f"{len(done) - len(real)} with an additive only, {len(rows) - len(done)} not measured)")
    print(LINE)
    if not done:
        return

    def share(group, test):
        k = sum(test(r) for r in group)
        return f"{k:>2} of {len(group):<2} = {100 * k / len(group):>3.0f}%" if group else "       -       "

    def line(text, test, paper):
        print(f"  {text:<46} {share(real, test)}     {share(done, test)}     {paper}")

    best = lambda r: min(int(x) for x in r["all_binding_ranks"].split())
    print(f"  {'':<46} {'REAL LIGANDS':<15}     {'ALL MEASURED':<15}     PAPER")
    print(f"  {'':<46} {'(main result)':<15}")
    print("  Is the binding site the largest pocket/void?")
    line("main binding pocket is the largest", lambda r: r["main_rank"] == 1, "74% (29 of 39 single-pocket sites)")
    line("main binding pocket is one of the 2 largest", lambda r: r["main_rank"] <= 2, "-")
    line("binding site touches the largest", lambda r: best(r) == 1, "-")
    line("binding site touches one of the 2 largest", lambda r: best(r) <= 2, "85% (multi-pocket sites)")
    print("\n  What kind of binding site is it?")
    line("a void (sealed, no mouth)", lambda r: r["main_kind"] == "void", "5 of 46")
    line("a pocket with 1 or 2 mouths", lambda r: r["main_mouths"] in (1, 2), "the majority")

    counts = np.array([r["pockets"] + r["voids"] for r in done])
    atoms = np.array([r["atoms"] for r in done])
    print("\n  How many pockets + voids does a protein have? (all measured)")
    print(f"  {'fewest / average / most':<46} {counts.min()} / {counts.mean():.0f} / {counts.max()}"
          f"          paper: 10-20 for a medium protein")
    if len(done) > 2:
        print(f"  {'correlation with number of atoms':<46} r = "
              f"{np.corrcoef(atoms, counts)[0, 1]:.2f}            paper: linear")
    print(LINE)


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit("Usage: python3 run_experiment.py <dataset.csv> <results.csv> [contact_distance]")
    distance = float(sys.argv[3]) if len(sys.argv) == 4 else CONTACT_DISTANCE
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    with open(sys.argv[1], newline="") as f:
        dataset = [r for r in csv.DictReader(f) if (r.get("pdb_id") or "").strip()]
    names = {r["pdb_id"].strip().upper(): (r.get("protein") or "").strip() for r in dataset}

    print("BINDING-SITE EXPERIMENT")
    print(LINE)
    print("  Question:          is the ligand binding site the largest pocket/void of the protein?")
    print(f"  Dataset:           {sys.argv[1]}  ({len(dataset)} proteins)")
    print(f"  Probe radius:      {PROBE_RADIUS} A (a water molecule)")
    print(f"  Contact distance:  {distance} A (protein atom to ligand atom)")
    print(LINE)

    # ---- run every protein. Messages printed by the other files are collected as notes.
    print("\nRUNNING")
    rows, notes = [], []
    for i, r in enumerate(dataset, start=1):
        pdb_id = r["pdb_id"].strip().upper()
        print(f"  [{i:>2}/{len(dataset)}] {pdb_id} ...", end=" ", flush=True)
        captured = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured):
                row = run_one(pdb_id, (r.get("ligand") or "").strip().upper(), distance)
        except Exception as e:                        # one bad file must not stop the whole run
            row = {"pdb_id": pdb_id, "status": f"ERROR {type(e).__name__}: {e}"}
        rows.append(row)
        print("done" if row["status"] == "ok" else row["status"])
        notes += [f"{pdb_id}: {t.strip()}" for t in captured.getvalue().splitlines() if "WARNING" in t]

    with open(sys.argv[2], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)

    print_table(rows, names)
    print_summary(rows)
    if notes:
        print("\nNOTES")
        for note in notes:
            print(f"  {note}")
    print(f"\nFull results (more columns) saved to {sys.argv[2]}")


if __name__ == "__main__":
    main()
