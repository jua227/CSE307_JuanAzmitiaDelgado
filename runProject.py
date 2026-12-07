#!/usr/bin/env python3
"""
runProject.py runs the whole project, and it does not need any inputs.

    cd <the folder that has code/ and data/ in it>
    python3 runProject.py

Project: Alpha shapes for comparing ligand binding cavities (CSE 307). It reproduces two papers:
  * CAST (Liang, Edelsbrunner & Woodward, 1998): is the ligand site the largest pocket? (Experiment 1)
  * pvSOAR (Binkowski, Freeman & Liang, 2004): do two pockets that share an active site match? (Experiment 2)

The steps, in order (everything it writes goes to outputs/ and nothing else is touched):
  Step 0  clean_pdb.py  cleans every raw file in data/pdb_files into outputs/pdb_files_clean (first chain, protein atoms only, the raw files are never changed)
  Steps 1 to 6 do not depend on each other, so they run at the same time:
  Step 1  run_experiment.py  Experiment 1 on the 67 enzymes (data/dataset_laskowski67.csv)
                             -> outputs/results_67.csv and outputs/exp1_67_report.txt
  Step 2  run_experiment.py  Experiment 1 on the 20 enzymes named in the CAST paper (data/dataset_paper.csv), 4 A contact rule
                             -> outputs/results_paper.csv and outputs/exp1_paper_report.txt
  Step 3  run_experiment.py  the same 20 enzymes with a 6 A contact rule (a sensitivity check)
                             -> outputs/results_paper_6A.csv and outputs/exp1_paper_6A_report.txt
  Step 4  run_pairs.py       Experiment 2: pocket 1 of 1M33 against every pocket of 1A8S (positive), 2DHC (intermediate), 1CIL and 1SNC (negatives)
                             -> outputs/results_pairs.csv and outputs/exp2_pairs_report.txt
  Step 5  run_background.py  Experiment 2 background: all 2,280 pocket pairs of 1M33 and 1A8S
                             -> outputs/background_pairs.csv and outputs/exp2_background_report.txt
  Step 6  test_triangulation.py and test_pockets.py  checks of the alpha shape code
                             -> outputs/test_triangulation_report.txt and outputs/test_pockets_report.txt
  Step 7  analyze_and_plot.py  reads those files, does the statistics, and draws the figure that I compare with the papers
                             -> outputs/reproduction_summary.png, outputs/summary.txt, outputs/summary_stats.csv
  Step 8  this file          prints a PASS/FAIL checklist of the reproduction (my own criteria, they are in readme.txt) and saves it in outputs/checklist.txt

It takes about 4 minutes on 2 CPU cores (the 67-enzyme step is the slowest). It only needs internet if a PDB file is missing from data/pdb_files, and none are, so it normally runs without it. To run it again, delete what is in outputs/ (keep outputs/.gitkeep) and run it again.
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent           # works from any working directory
CODE, DATA, OUT = ROOT / "code", ROOT / "data", ROOT / "outputs"
RAW, CLEAN = DATA / "pdb_files", OUT / "pdb_files_clean"

# The scripts in code/ read these two folders from environment variables (their defaults are unchanged).
ENV = dict(os.environ, CSE307_RAW_DIR=str(RAW), CSE307_CLEAN_DIR=str(CLEAN), PYTHONDONTWRITEBYTECODE="1",
           MPLBACKEND="Agg")
sys.dont_write_bytecode = True                  # no __pycache__ folders


def run(name, script, args, report):
    """Run one script of code/ in its own process; its printed output is saved to outputs/<report>."""
    t0 = time.time()
    p = subprocess.run([sys.executable, "-B", str(CODE / script), *map(str, args)], cwd=str(CODE), env=ENV,
                       capture_output=True, text=True)
    (OUT / report).write_text(p.stdout + (("\n--- stderr ---\n" + p.stderr) if p.stderr.strip() else ""))
    status = "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode}) - see outputs/{report}"
    print(f"  [{time.time() - t0:5.0f} s] {name}: {status}", flush=True)
    return p.returncode == 0


def main():
    t_start = time.time()
    OUT.mkdir(exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)
    print("CSE 307 project: alpha shapes for comparing ligand binding cavities\n")

    # ---- Step 0: clean every raw PDB file once (first chain, protein atoms only)
    sys.path.insert(0, str(CODE))
    from clean_pdb import clean_pdb_file
    raw_files = sorted(RAW.glob("*.pdb"))
    for f in raw_files:
        clean_pdb_file(f, CLEAN / f.name)
    print(f"Step 0: cleaned {len(raw_files)} PDB files -> outputs/pdb_files_clean/")

    # ---- Steps 1-6: independent, so run side by side
    print("Steps 1-6 (run in parallel):", flush=True)
    jobs = [
        ("1  Exp 1, 67 enzymes", "run_experiment.py", [DATA / "dataset_laskowski67.csv", OUT / "results_67.csv"], "exp1_67_report.txt"),
        ("2  Exp 1, 20 paper enzymes (4 A)", "run_experiment.py", [DATA / "dataset_paper.csv", OUT / "results_paper.csv", 4.0], "exp1_paper_report.txt"),
        ("3  Exp 1, 20 paper enzymes (6 A)", "run_experiment.py", [DATA / "dataset_paper.csv", OUT / "results_paper_6A.csv", 6.0], "exp1_paper_6A_report.txt"),
        ("4  Exp 2, four protein pairs", "run_pairs.py", [CLEAN, OUT / "results_pairs.csv"], "exp2_pairs_report.txt"),
        ("5  Exp 2, background 1M33 vs 1A8S", "run_background.py", [CLEAN, "1M33", "1A8S", OUT / "background_pairs.csv"], "exp2_background_report.txt"),
        ("6a test_triangulation.py", "test_triangulation.py", [CLEAN / "1A8S.pdb"], "test_triangulation_report.txt"),
        ("6b test_pockets.py", "test_pockets.py", [CLEAN / "1A8S.pdb"], "test_pockets_report.txt"),
    ]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(lambda j: run(*j), jobs))
    if not all(results):
        sys.exit("A step failed; see the report files in outputs/.")

    # ---- Step 7: statistics and figure
    print("Step 7:", flush=True)
    if not run("7  analyze_and_plot.py", "analyze_and_plot.py", [OUT], "analyze_report.txt"):
        sys.exit("analyze_and_plot.py failed; see outputs/analyze_report.txt")

    # ---- Step 8: checklist
    import pandas as pd
    from scipy import stats
    r67 = pd.read_csv(OUT / "results_67.csv")
    real = r67[(r67.status == "ok") & (r67.ligand_type == "ligand")]
    hits, n = int((real.main_rank == 1).sum()), len(real)
    fisher_p = stats.fisher_exact([[hits, n - hits], [29, 10]])[1]
    pairs = pd.read_csv(OUT / "results_pairs.csv")
    bg = pd.read_csv(OUT / "background_pairs.csv")
    pos = pairs.iloc[0]
    strong = bg[bg.kept >= 5]
    tests_ok = all("ALL TESTS PASSED" in (OUT / f).read_text() for f in
                   ("test_triangulation_report.txt", "test_pockets_report.txt"))
    checks = [
        (f"Exp 1: ligand site is the largest pocket in {hits}/{n} = {100 * hits / n:.0f}% (paper 74%): within 10 points",
         abs(100 * hits / n - 74) <= 10),
        (f"Exp 1: not different from the paper's 29/39 (Fisher P = {fisher_p:.2f} > 0.05)", fisher_p > 0.05),
        (f"Exp 2: 1M33 vs 1A8S cRMSD {pos.cRMSD:.2f} A, oRMSD {pos.oRMSD:.2f} (paper 1.973 A, 0.264): not worse than the paper",
         pos.cRMSD <= 1.973 and pos.oRMSD <= 0.264),
        ("Exp 2: only the positive pair is a strong hit (>= 5 kept) among the four pairs",
         int(pairs.iloc[:, -1].iloc[0]) >= 1 and int(pairs.iloc[1:, -1].sum()) == 0),
        (f"Exp 2: {len(strong)} of {len(bg)} pocket pairs of 1M33 vs 1A8S are strong hits (true match = ranks 1 x 1)",
         len(strong) <= 5 and bool(((strong.rank_in_A == 1) & (strong.rank_in_B == 1)).any())),
        ("Code tests (test_triangulation.py, test_pockets.py) pass", tests_ok),
    ]
    text = "REPRODUCTION CHECKLIST\n" + "\n".join(f"  [{'PASS' if ok else 'FAIL'}] {msg}" for msg, ok in checks)
    text += f"\n\nFigure: outputs/reproduction_summary.png   Numbers: outputs/summary.txt\nTotal time {time.time() - t_start:.0f} s\n"
    (OUT / "checklist.txt").write_text(text)
    print("\nStep 8:\n" + text)


if __name__ == "__main__":
    main()
