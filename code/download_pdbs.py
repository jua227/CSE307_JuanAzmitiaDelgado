#!/usr/bin/env python3
"""
Downloads the PDB files listed in a csv from RCSB.org and saves a cleaned copy of each one next to it (first chain only, see clean_pdb.py).

Usage:  python3 download_pdbs.py pdb_codes.csv
Output: pdb_files/<ID>.pdb (raw) and pdb_files_clean/<ID>.pdb (cleaned)
"""

import csv
import os
import sys
import urllib.request
import urllib.error
from pathlib import Path

from clean_pdb import clean_pdb_file

RCSB_URL = "https://files.rcsb.org/download/{}.pdb"
# Folders can be overridden with environment variables (runProject.py uses this); the defaults are unchanged.
RAW_DIR = Path(os.environ.get("CSE307_RAW_DIR", "pdb_files"))
CLEAN_DIR = Path(os.environ.get("CSE307_CLEAN_DIR", "pdb_files_clean"))


def read_pdb_ids(csv_path):
    """Return the PDB IDs from the 'pdb_id' column of the CSV (upper-case)."""
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        if "pdb_id" not in (reader.fieldnames or []):
            sys.exit(f"Error: '{csv_path}' must have a 'pdb_id' column header.")
        return [row["pdb_id"].strip().upper() for row in reader if row["pdb_id"].strip()]


def download_pdb(pdb_id):
    """Download one raw PDB file. Returns its path, or None if the download failed."""
    dest = RAW_DIR / f"{pdb_id}.pdb"
    if dest.exists():
        print(f"  {pdb_id}: already downloaded, skipping download.")
        return dest
    try:
        urllib.request.urlretrieve(RCSB_URL.format(pdb_id), dest)
    except urllib.error.URLError as e:       # also covers HTTP errors such as 404
        print(f"  {pdb_id}: FAILED ({e.reason})")
        return None
    print(f"  {pdb_id}: saved raw file to {dest}")
    return dest


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 download_pdbs.py <pdb_codes.csv>")
    if not Path(sys.argv[1]).exists():
        sys.exit(f"Error: file '{sys.argv[1]}' not found.")

    pdb_ids = read_pdb_ids(sys.argv[1])
    if not pdb_ids:
        sys.exit("Error: no PDB IDs found in CSV.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {len(pdb_ids)} structure(s) to '{RAW_DIR}', cleaning into '{CLEAN_DIR}':")
    for pdb_id in pdb_ids:
        raw_path = download_pdb(pdb_id)
        if raw_path is None:
            continue
        clean_path = CLEAN_DIR / f"{pdb_id}.pdb"
        kept, total = clean_pdb_file(raw_path, clean_path)
        print(f"  {pdb_id}: cleaned to {clean_path}  ({kept}/{total} lines kept)")


if __name__ == "__main__":
    main()