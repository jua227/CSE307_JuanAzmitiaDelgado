CSE 307 Final Project: Alpha Shapes for Comparing Ligand Binding Cavities
Juan Pablo Azmitia Delgado (Lehigh University, Dr. Brian Chen, Fall 2026)


1. WHAT THIS PROJECT IS

I built my own pocket finder and pocket comparer, and then used them to reproduce results from two papers.

Paper 1 (OriginalPaper.pdf): Liang, J., Edelsbrunner, H., & Woodward, C. (1998). Anatomy of protein pockets and cavities: Measurement of binding site geometry and implications for ligand design. Protein Science, 7(9), 1884-1897. This is the CAST method, which finds pockets with alpha shapes. The result I reproduce (Experiment 1) is that the ligand binding site is the largest pocket of the protein in 74% of single-pocket sites (29 of 39).

Paper 2 (OriginalPaper_pvSOAR.pdf): Binkowski, T. A., Freeman, P., & Liang, J. (2004). pvSOAR: Detecting similar surface patterns of pocket and void surfaces of amino acid residues on proteins. Nucleic Acids Research, 32(Web Server issue), W555-W558. https://doi.org/10.1093/nar/gkh390. The result I reproduce (Experiment 2) is their Figure 1, where a pocket of 1M33 (BioH from E. coli) matches a pocket of 1A8S (a haloperoxidase) with a cRMSD of 1.973 A and an oRMSD of 0.264, even though the two proteins are not related overall.

How the method works, in short:
  1. Every atom is treated as a ball. The radius is the van der Waals radius plus 1.4 A for a water molecule.
  2. A weighted Delaunay triangulation of the atoms (triangulation.py) fills the space between the atoms with tetrahedra.
  3. The tetrahedra that have room for a water molecule are grouped into pockets (open to the outside) and voids (closed off cavities) (pockets.py). Each one gets a volume and a list of the atoms and residues that line it, and they are ranked by volume.
  4. The binding site is the pocket that has an atom within 4.0 A of the ligand (binding_site.py). Experiment 1 asks how often that pocket is the largest one.
  5. Experiment 2 takes each pocket as its lining residues in chain order, aligns two pockets with Smith-Waterman (BLOSUM62), superimposes the matched residues (Kabsch), throws out pairs that are more than 3.0 A apart, and reports how many pairs are kept, the cRMSD (difference in position, in A) and the oRMSD (difference in direction, no unit) (compare_pockets.py).


2. HOW TO RUN IT

You need Python 3.9 or newer and the packages in requirements.txt (numpy, scipy, matplotlib, pandas):

    pip install -r requirements.txt

Then, from the main folder (the one that has code and data in it), type:

    python3 runProject.py

It does not need any inputs. It only uses the files in data (all 72 PDB files are already there, so it works without internet) and it only writes to outputs. It takes about 4 minutes on a 2-core computer, and the 67-enzyme step is the slow one. To run it again from scratch, delete everything in outputs (keep outputs/.gitkeep) and run the same command.

At the end of the run it should print something like this (the times will be different):

    Step 0: cleaned 72 PDB files -> outputs/pdb_files_clean/
    Steps 1-6 (run in parallel):
      [   11 s] 6a test_triangulation.py: ok
      ...
      [  209 s] 1  Exp 1, 67 enzymes: ok
    Step 7:
      ...
    REPRODUCTION CHECKLIST
      [PASS] Exp 1: ligand site is the largest pocket in 35/48 = 73% (paper 74%): within 10 points
      [PASS] Exp 1: not different from the paper's 29/39 (Fisher P = 1.00 > 0.05)
      [PASS] Exp 2: 1M33 vs 1A8S cRMSD 1.38 A, oRMSD 0.11 (paper 1.973 A, 0.264): not worse than the paper
      [PASS] Exp 2: only the positive pair is a strong hit (>= 5 kept) among the four pairs
      [PASS] Exp 2: 2 of 2280 pocket pairs of 1M33 vs 1A8S are strong hits (true match = ranks 1 x 1)
      [PASS] Code tests (test_triangulation.py, test_pockets.py) pass

These six checks are ones I made up myself (they are written in runProject.py), they are not criteria from the papers. If one says FAIL, the reproduction does not hold anymore. If a step crashes, the run stops and says which step and which report file in outputs to look at.


3. WHAT IS IN THE REPO

  runProject.py             runs everything (see section 2 and the comments inside the file)
  readme.txt                this file
  requirements.txt          the Python packages
  OriginalPaper.pdf         Liang, Edelsbrunner & Woodward (1998), CAST
  OriginalPaper_pvSOAR.pdf  Binkowski, Freeman & Liang (2004), pvSOAR
  [CSE307]-AzmitiaDelgado-finalPresentation.pdf   my final presentation slides
  code/                     all of the scripts (section 4)
  data/                     all of the input data (section 5)
  outputs/                  empty at the start, runProject.py fills it (section 6)


4. THE SCRIPTS IN code

runProject.py runs all of these. You can also run each one yourself from inside the code folder. The example commands below use the cleaned proteins that runProject.py makes in ../outputs/pdb_files_clean, so run runProject.py once first.

Modules the other scripts import:

  clean_pdb.py     Takes a raw PDB file and keeps only the protein atoms of the first chain. Water, ligands, other chains and duplicate alternate locations are dropped. Modified amino acids like selenomethionine are kept.
                     python3 clean_pdb.py ../data/pdb_files/1M33.pdb /tmp/1M33_clean.pdb
  load_atoms.py    Reads a cleaned PDB file and gives every atom its van der Waals radius plus the 1.4 A probe radius.
                     python3 load_atoms.py ../outputs/pdb_files_clean/1M33.pdb
  triangulation.py My own weighted Delaunay triangulation (Bowyer-Watson algorithm). test_triangulation.py checks it against scipy.
  pockets.py       Finds the empty tetrahedra, groups them into pockets and voids, measures the volumes, lists the lining atoms and residues, and ranks them by volume. This is the alpha shape / CAST part.
  binding_site.py  Reads the ligand (HETATM) molecules from the raw file, picks which one is "the ligand", finds the pocket with an atom within 4.0 A of it, and gives that pocket's rank.
                     python3 binding_site.py ../data/pdb_files/1A8S.pdb ../outputs/pdb_files_clean/1A8S.pdb
  compare_pockets.py  The pocket comparison for Experiment 2: pocket pattern, Smith-Waterman alignment, Kabsch superposition, clean-up, then cRMSD and oRMSD.
  download_pdbs.py Downloads PDB files from RCSB if one is missing from data/pdb_files, and cleans them.
                     python3 download_pdbs.py ../data/pdb_codes.csv

Scripts that make the results:

  run_experiment.py   Experiment 1 on a dataset csv. For every protein it finds and ranks the pockets and voids, finds the binding pocket and gives its rank. It writes one row per protein and prints a report. The arguments are the dataset, the results csv, and optionally the contact distance in A (4.0 if you leave it out).
                        python3 run_experiment.py ../data/dataset_paper.csv /tmp/results_paper.csv 4.0
  run_pairs.py        Experiment 2 on four protein pairs. Pocket 1 of 1M33 is compared with every pocket of 1A8S (positive), 2DHC (intermediate), and 1CIL and 1SNC (negatives).
                        python3 run_pairs.py ../outputs/pdb_files_clean /tmp/results_pairs.csv
  run_background.py   Experiment 2 background. It compares all 60 x 38 = 2,280 pocket pairs of 1M33 and 1A8S and counts how many residue pairs each one keeps. This is what I use instead of the paper's P-values, which I did not compute.
                        python3 run_background.py ../outputs/pdb_files_clean 1M33 1A8S /tmp/background_pairs.csv
  analyze_and_plot.py Reads the result files, does the statistics and draws the figure.
                        python3 analyze_and_plot.py ../outputs

Tests:

  test_triangulation.py  Checks triangulation.py against scipy's Delaunay (equal sizes) and a lifted convex hull (real sizes). It prints PASS or FAIL for each test and "ALL TESTS PASSED" at the end.
                           python3 test_triangulation.py ../outputs/pdb_files_clean/1A8S.pdb
  test_pockets.py        Checks pockets.py a different way, with a fine 3D grid and a flood fill. It first tests three made-up shapes with known answers (a hollow ball, a ball with a hole, and a bowl) and then the protein.
                           python3 test_pockets.py ../outputs/pdb_files_clean/1A8S.pdb


5. THE DATA IN data

  data/pdb_files/               The 72 raw PDB files from RCSB (https://www.rcsb.org). I never edit these.
  data/dataset_laskowski67.csv  The 67 enzymes with a bound ligand that I use for Experiment 1. The enzyme set comes from Laskowski et al. (1996). Columns: pdb_id, ligand, protein, enzyme_class.
  data/dataset_paper.csv        The 20 proteins I could find named in Liang et al. (1998). It is a smaller check of Experiment 1. Columns: pdb_id, ligand, protein, source.
  data/pdb_codes.csv            1M33 and 1A8S, the two proteins of Experiment 2. The other pair partners (2DHC, 1CIL, 1SNC) are in data/pdb_files.


6. THE OUTPUTS IN outputs

All of these are written by runProject.py.

The main figure and summary:

  reproduction_summary.png  This is the figure that shows the reproduction. It has four panels:
    A  Experiment 1. Bars for a random pocket (4%), the CAST paper (74%, 29 of 39) and my project (73%, 35 of 48), with 95% Wilson confidence intervals. The "***" means far above random (binomial test). The "n.s." between the paper and mine means they are not different (Fisher exact test, P = 1.00). The two bars are almost the same height and their intervals overlap, so my pocket finder gives the same answer as the paper's.
    B  Experiment 2. The number of residue pairs kept for the four protein pairs, with the cRMSD and oRMSD above each bar. Only the positive pair (1M33 vs 1A8S) goes over the "strong hit" line of 5. The intermediate pair and the two negative pairs stay under it.
    C  Experiment 2 background. All 2,280 pocket pairs of 1M33 and 1A8S, grouped by how many residue pairs they keep (log scale). Almost all of them keep 0 to 4. Only 2 reach 5 or more, and the true match (pocket 1 and pocket 1, the shared active site) is the only one that keeps 8.
    D  Experiment 2. The alignment score of 1M33 pocket 1 against every pocket of the four partner proteins (182 points). The true match has the highest score by far (34), and the middle score of the others is 7 or 8.
  summary.txt               All of the numbers behind the figure in words, with the paper's number next to mine.
  summary_stats.csv         The same numbers as a table (quantity, original paper, this project).
  checklist.txt             The PASS/FAIL list that is printed at the end of runProject.py.

Experiment 1 results (one row per protein):

  results_67.csv        The 67 enzymes. The main columns are status (ok, ligand not in any pocket, or no ligand in contact), pockets, voids, ligand, ligand_type (ligand or additive), main_rank (the rank by volume of the pocket that holds the ligand, 1 = largest), main_volume and largest_volume.
  results_paper.csv     The 20 enzymes from the paper, with a 4.0 A contact rule.
  results_paper_6A.csv  The same 20 enzymes with a 6.0 A contact rule (a sensitivity check).
  exp1_67_report.txt, exp1_paper_report.txt, exp1_paper_6A_report.txt   The printed reports with the tables and summaries.

Experiment 2 results:

  results_pairs.csv     One row per protein pair: the best pocket of the partner, score, matched, kept, cRMSD and oRMSD.
  background_pairs.csv  All 2,280 pocket pairs: rank_in_A, rank_in_B, kept, score, cRMSD and oRMSD.
  exp2_pairs_report.txt, exp2_background_report.txt   The printed reports.

Checks and in-between files:

  test_triangulation_report.txt, test_pockets_report.txt   The output of the two test scripts (both end with "ALL TESTS PASSED").
  analyze_report.txt    What analyze_and_plot.py printed.
  pdb_files_clean/      The 72 cleaned proteins that every step uses.


7. WHY THESE OUTPUTS REPRODUCE THE PAPERS

Experiment 1 (CAST, Liang et al., 1998)

The paper found that the ligand site is the largest pocket in 74% of single-pocket sites (29 of 39). I get 35 of 48 enzymes, which is 73% (95% confidence interval 59-83%, and the paper's interval is 59-85%, see panel A of the figure and summary.txt).
  - The two rates are one percentage point apart and the confidence intervals nearly match. A Fisher exact test of my counts against the paper's gives P = 1.00, so I cannot detect any difference.
  - Both are far above chance. If one pocket was picked at random for each enzyme, the ligand would be found about 4% of the time (the average of 1 divided by the number of pockets is 4.4%). The binomial test against that gives P = 2.6e-37 for mine and 1.4e-31 for the paper's counts.
  - The code is my own implementation. The triangulation, the pocket finding, the volumes and the ranking were all written from scratch, and test_triangulation.py and test_pockets.py check them against scipy's Delaunay and a separate grid method (all tests pass). Getting the paper's rate out of this code means my alpha shape pocket finder behaves like theirs.

Experiment 2 (pvSOAR, Binkowski et al., 2004)

In their Figure 1, 1M33 pocket 35 against 1A8S pocket 33 has a cRMSD of 1.973 A (P = 1.073e-3) and an oRMSD of 0.264 (P = 3.84e-6). For me (results_pairs.csv and panel B), the largest pocket of 1M33 against pocket 1 of 1A8S keeps 8 residue pairs, with a cRMSD of 1.384 A and an oRMSD of 0.113.
  - My comparison finds the same two proteins as the best match, with distances that are as small as the paper's or smaller.
  - It also tells matches from non-matches. Of the four pairs only the positive one is a strong hit (5 or more kept pairs). The intermediate pair (1M33 vs 2DHC) and the two negatives (1CIL and 1SNC) are not.
  - For the background (panels C and D), I compared all 2,280 pocket pairs of 1M33 and 1A8S. Only one of them keeps 8 residue pairs (the true match), so the chance that a random pocket pair is that good is 1/2280 = 4.4e-4. For the best of the 38 pockets of 1A8S it is 1 - (1 - 1/2280)^38 = 0.017. The true match has a Smith-Waterman score of 34, and the average over all pairs is 5.6. This is what I use in place of the paper's P-values.

What is not the same as the papers

  - Experiment 1 denominator: the paper uses 39 single-pocket sites from its own table. I use 48 enzymes that have a real ligand, out of my 67. Of those 67, 58 could be measured. 10 of the 58 only had an additive like sulfate, so I left them out. Of the rest, 7 had a ligand that does not touch any pocket and 2 had no ligand in contact. The datasets overlap but they are not the same, and the contact rule is my own (an atom within 4.0 A of the ligand). With a 6.0 A rule the 20 enzymes from the paper give 13 of 20 instead of 12 of 20 (results_paper_6A.csv vs results_paper.csv).
  - Number of pockets: the paper says a medium sized protein has about 10 to 20 pockets. Mine find 23 to 75 per protein because I keep every small pocket and void. If I only count pockets bigger than about 50 cubic A, I get 11 to 16 on the four larger proteins. The ranking by volume, which is what Experiment 1 depends on, is not affected by all the small pockets.
  - Experiment 2 has no P-values like the paper's. Their E-values and P-values come from databases with millions of surfaces. I used the count over all 2,280 pocket pairs instead. The best-of-38 number (0.017) just describes how rare the match is, it is not a calibrated P-value.
  - Experiment 2 is one positive pair, one intermediate pair and two negative pairs, not a database search, and the "strong hit" line (5 or more kept pairs) is a threshold I picked.
  - The pocket numbers in the paper (35 and 33) come from the CASTp server and are numbered differently from mine, which are ranked by volume. My matching pocket is pocket 1 of 1M33 against pocket 1 of 1A8S, and both are the largest in their protein.
  - The random baseline (4%) is the average of 1/(number of pockets) over the 48 enzymes. The paper may define its random baseline differently.


8. NOTE ON USING AI

I used Claude to help me write the code.
