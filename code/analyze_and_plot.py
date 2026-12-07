#!/usr/bin/env python3
"""
analyze_and_plot.py is the last step of runProject.py. It reads the result files, does the statistics, and draws the figure that compares my results with the papers.

It reads these files from outputs/ (made by the earlier steps):
    results_67.csv         Experiment 1, the 67 enzymes (run_experiment.py)
    results_paper.csv      Experiment 1, the 20 enzymes named in the CAST paper, 4 A contact rule
    results_paper_6A.csv   the same 20 enzymes with a 6 A contact rule (sensitivity check)
    results_pairs.csv      Experiment 2, the four protein pairs (run_pairs.py)
    background_pairs.csv   Experiment 2, all the 1M33 vs 1A8S pocket pairs (run_background.py)
    pdb_files_clean/       the cleaned proteins, used to redo the 182 pocket comparisons for the ANOVA

It writes these to outputs/:
    reproduction_summary.png   the four panel figure (A to D below)
    summary.txt                every number in the figure, next to the number from the paper
    summary_stats.csv          the same numbers as a table

The panels:
    A  Experiment 1: how often the ligand site is the largest pocket (random / CAST paper / this project)
    B  Experiment 2: kept residue pairs for the four protein pairs (positive, intermediate, and two negatives)
    C  Experiment 2: all 2,280 pocket pairs of 1M33 vs 1A8S, how many reach each "kept" count
    D  Experiment 2: the Smith-Waterman score of 1M33 pocket 1 against every pocket of the four partners

Usage:  python3 analyze_and_plot.py outputs_folder
        (runProject.py runs it with the outputs folder. The cleaned proteins are read from <outputs_folder>/pdb_files_clean)
"""

import csv
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from compare_pockets import load_pockets, pocket_pattern, compare

# ---- numbers published in the original papers (Liang et al. 1998 CAST; Binkowski et al. 2004 pvSOAR)
PAPER_HITS, PAPER_N = 29, 39          # CAST: ligand site is the largest pocket in 29 of 39 single-pocket sites (74%)
PAPER_CRMSD, PAPER_ORMSD = 1.973, 0.264   # pvSOAR, 1M33 vs 1A8S
PAIR_A, PAIR_B, PAIR_PARTNERS = "1M33", "1A8S", ["1A8S", "2DHC", "1CIL", "1SNC"]
STRONG_KEPT = 5


def wilson(k, n, z=1.96):
    """Wilson 95% confidence interval for a rate k/n (how much a rate from n proteins can wobble)."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


def exp1_numbers(df):
    """Hits / n for the proteins whose ligand is a real ligand (not an additive such as sulfate)."""
    real = df[(df.status == "ok") & (df.ligand_type == "ligand")] if "ligand_type" in df else df[df.status == "ok"]
    return real, int((real.main_rank == 1).sum()), len(real)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    lines, table = [], []

    def say(s=""):
        lines.append(s)
        print(s)

    def add(item, paper, mine):
        table.append([item, paper, mine])

    # ------------------------------------------------------------------ Experiment 1
    r67 = pd.read_csv(out / "results_67.csv")
    real, hits, n = exp1_numbers(r67)
    status = r67.status.value_counts().to_dict()
    n_additive = int(((r67.status == "ok") & (r67.ligand_type == "additive")).sum())
    p_random = float(np.mean(1.0 / real.pockets))                 # chance of picking the ligand pocket at random
    bt_mine = stats.binomtest(hits, n, p_random, alternative="greater").pvalue
    bt_paper = stats.binomtest(PAPER_HITS, PAPER_N, p_random, alternative="greater").pvalue
    fisher_p = stats.fisher_exact([[hits, n - hits], [PAPER_HITS, PAPER_N - PAPER_HITS]])[1]
    ci_mine, ci_paper = wilson(hits, n), wilson(PAPER_HITS, PAPER_N)
    small = real[real.pockets > 0]
    say("EXPERIMENT 1 - is the ligand binding site the largest pocket?  (Liang et al. 1998: 74%)")
    say(f"  proteins in results_67.csv: {len(r67)}   status counts: {status}")
    say(f"  measured with a real ligand: {n}   ligand site = largest pocket: {hits}  ->  {100*hits/n:.0f}%  "
        f"(95% CI {100*ci_mine[0]:.0f}-{100*ci_mine[1]:.0f}%)")
    say(f"  CAST paper: {PAPER_HITS}/{PAPER_N} = {100*PAPER_HITS/PAPER_N:.0f}%  (95% CI {100*ci_paper[0]:.0f}-{100*ci_paper[1]:.0f}%)")
    say(f"  proteins whose only contact was an additive (sulfate, glycerol...), not counted: {n_additive}")
    say(f"  random baseline = mean of 1/(number of pockets) over the {n} proteins = {100*p_random:.1f}%")
    say(f"  binomial test vs random: this project P = {bt_mine:.1e}; paper's counts P = {bt_paper:.1e}")
    say(f"  Fisher exact test, this project vs paper: P = {fisher_p:.2f}  (large P = no detectable difference)")
    add("Exp1 largest-pocket rate", f"{PAPER_HITS}/{PAPER_N} = {100*PAPER_HITS/PAPER_N:.0f}%", f"{hits}/{n} = {100*hits/n:.0f}%")
    add("Exp1 random baseline", "", f"{100*p_random:.1f}%")
    add("Exp1 Fisher P (mine vs paper)", "", f"{fisher_p:.2f}")
    add("Exp1 binomial P vs random", f"{bt_paper:.1e}", f"{bt_mine:.1e}")
    for name, label in (("results_paper.csv", "4 A contact rule"), ("results_paper_6A.csv", "6 A contact rule")):
        f = out / name
        if f.exists():
            d = pd.read_csv(f)
            ok = d[d.status == "ok"]
            say(f"  the 20 enzymes named in the CAST paper, {label}: largest pocket for {int((ok.main_rank == 1).sum())} of {len(ok)}")
            add(f"Exp1 paper-listed 20 enzymes ({label})", "", f"{int((ok.main_rank == 1).sum())}/{len(ok)}")
    big = real.pockets
    say(f"  pockets found per protein (pockets, not counting voids): median {int(big.median())}, range {int(big.min())}-{int(big.max())}"
        "  (the paper reports 10-20 for a medium protein; this project keeps every small pocket)")

    # ------------------------------------------------------------------ Experiment 2
    pairs = pd.read_csv(out / "results_pairs.csv")
    bg = pd.read_csv(out / "background_pairs.csv")
    pos = pairs.iloc[0]
    N = len(bg)
    n_strong = int((bg.kept >= STRONG_KEPT).sum())
    best = bg.loc[(bg.rank_in_A == 1) & (bg.rank_in_B == 1)].iloc[0]
    n_b = int(bg.rank_in_B.max())
    n_as_good = int((bg.kept >= best.kept).sum())              # pairs at least as good as the true match
    p_pair = n_as_good / N                                     # chance that one random pocket pair is that good
    p_best_of_b = 1 - (1 - p_pair) ** n_b
    say()
    say("EXPERIMENT 2 - does pocket comparison find the shared active site?  (Binkowski et al. 2004, 1M33 vs 1A8S)")
    say(f"  1M33 pocket 1 vs 1A8S best pocket: kept {int(pos.kept)} residue pairs, cRMSD {pos.cRMSD:.3f} A, oRMSD {pos.oRMSD:.3f}")
    say(f"  pvSOAR paper: cRMSD {PAPER_CRMSD} A, oRMSD {PAPER_ORMSD}   (mine are smaller = at least as close)")
    add("Exp2 cRMSD 1M33 vs 1A8S (A)", f"{PAPER_CRMSD}", f"{pos.cRMSD:.3f}")
    add("Exp2 oRMSD 1M33 vs 1A8S", f"{PAPER_ORMSD}", f"{pos.oRMSD:.3f}")
    say("  all four pairs (best pocket of the partner):")
    for _, r in pairs.iterrows():
        say(f"    {r['pair']:<14}{r['type']:<13}kept {int(r.kept):>2}  score {int(r.score):>3}  cRMSD {r.cRMSD:.3f}  oRMSD {r.oRMSD:.3f}"
            f"  pockets with >= {STRONG_KEPT} kept: {int(r.iloc[-1])}")
    say(f"  background: {N} pocket pairs (every pocket of {PAIR_A} x every pocket of {PAIR_B}); "
        f"{n_strong} reach >= {STRONG_KEPT} kept")
    say(f"  the true match (rank {int(best.rank_in_A)} x rank {int(best.rank_in_B)}) scores {int(best.score)}; "
        f"mean score of all pairs {bg.score.mean():.1f}")
    say(f"  pocket pairs with {int(best.kept)} or more kept (as good as the true match): {n_as_good} of {N} -> chance for one pair {p_pair:.1e}; "
        f"for the best of {n_b} pockets of {PAIR_B}: P = {p_best_of_b:.4f}")
    add("Exp2 strong hits among all pocket pairs", "", f"{n_strong}/{N}")
    add("Exp2 true-match score vs mean score", "", f"{int(best.score)} vs {bg.score.mean():.1f}")
    add("Exp2 chance of a match this good (one pair / best of 38)", "P-values 1.07e-3 (cRMSD), 3.84e-6 (oRMSD)", f"{p_pair:.1e} / {p_best_of_b:.4f}")

    # 182 comparisons of the query pocket (1M33 pocket 1) against every pocket of the four partners
    clean = out / "pdb_files_clean"
    ca, ia, pa = load_pockets(str(clean / f"{PAIR_A}.pdb"))
    query = pocket_pattern(pa[0], ca, ia)
    groups = {}
    for b in PAIR_PARTNERS:
        cb, ib, pb = load_pockets(str(clean / f"{b}.pdb"))
        groups[b] = [compare(query, pocket_pattern(p, cb, ib)) for p in pb]
    total = sum(len(v) for v in groups.values())
    an_kept = stats.f_oneway(*[[r["kept"] for r in v] for v in groups.values()])
    an_score = stats.f_oneway(*[[r["score"] for r in v] for v in groups.values()])
    say(f"  one-way ANOVA over the {total} comparisons (groups = the four partner proteins): "
        f"kept P = {an_kept.pvalue:.2f}, score P = {an_score.pvalue:.3f}")
    add("Exp2 ANOVA kept / score P", "", f"{an_kept.pvalue:.2f} / {an_score.pvalue:.3f}")

    # ------------------------------------------------------------------ figure
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    a = ax[0, 0]
    rates = [100 * p_random, 100 * PAPER_HITS / PAPER_N, 100 * hits / n]
    cis = [None, ci_paper, ci_mine]
    cols = ["#bbbbbb", "#6c8ebf", "#d79b00"]
    a.bar(["random pocket", "CAST paper\n(29/39)", f"this project\n({hits}/{n})"], rates, color=cols)
    for i, ci in enumerate(cis):
        if ci:
            a.errorbar(i, rates[i], yerr=[[rates[i] - 100 * ci[0]], [100 * ci[1] - rates[i]]], color="k", capsize=4)
    for i, v in enumerate(rates):
        a.text(i, (cis[i][1] * 100 if cis[i] else v) + 3, f"{v:.0f}%", ha="center")
    a.text(1, 104, stars(bt_paper) + " vs random", ha="center", fontsize=8)
    a.text(2, 104, stars(bt_mine) + " vs random", ha="center", fontsize=8)
    a.text(0, 40, f"paper vs mine:\n{stars(fisher_p)} (Fisher P = {fisher_p:.2f})", ha="center", fontsize=8)
    a.set_ylim(0, 112)
    a.set_ylabel("ligand site is the largest pocket (%)")
    a.set_title("A  Exp 1: largest-pocket rate (bars: 95% Wilson CI)", loc="left")

    b = ax[0, 1]
    names = [p.replace(" vs ", "\nvs ") + f"\n({t})" for p, t in zip(pairs["pair"], pairs["type"])]
    colors = ["#2e7d32" if k >= STRONG_KEPT else "#9e9e9e" for k in pairs.kept]
    b.bar(range(len(pairs)), pairs.kept, color=colors)
    b.axhline(STRONG_KEPT, color="r", ls="--", lw=1)
    b.text(len(pairs) - 0.5, STRONG_KEPT + 0.15, f"strong hit: >= {STRONG_KEPT} kept", color="r", ha="right", fontsize=8)
    for i, (_, r) in enumerate(pairs.iterrows()):
        b.text(i, r.kept + 0.15, f"cRMSD {r.cRMSD:.2f}\noRMSD {r.oRMSD:.2f}", ha="center", fontsize=7.5)
    b.set_xticks(range(len(pairs)))
    b.set_xticklabels(names, fontsize=8)
    b.set_ylabel("residue pairs kept after clean-up")
    b.set_ylim(0, max(pairs.kept) + 2)
    b.set_title("B  Exp 2: four protein pairs (paper: cRMSD 1.973, oRMSD 0.264 for 1M33/1A8S)", loc="left", fontsize=9)

    c = ax[1, 0]
    cnt = Counter(bg.kept)
    ks = sorted(cnt)
    c.bar(ks, [cnt[k] for k in ks], color=["#2e7d32" if k >= STRONG_KEPT else "#9e9e9e" for k in ks])
    c.set_yscale("log")
    c.set_xlabel("residue pairs kept")
    c.set_ylabel(f"number of pocket pairs (of {N})")
    c.set_title(f"C  Exp 2: background, {n_strong} of {N} pairs reach >= {STRONG_KEPT} kept", loc="left")
    c.annotate("true match\n(pocket 1 x pocket 1)", (int(best.kept), cnt[int(best.kept)]), xytext=(int(best.kept) - 1.5, 80),
               arrowprops=dict(arrowstyle="->"), ha="center", fontsize=8)

    d = ax[1, 1]
    rng = np.random.default_rng(0)
    for i, bname in enumerate(PAIR_PARTNERS):
        sc = [r["score"] for r in groups[bname]]
        d.scatter(i + rng.uniform(-0.18, 0.18, len(sc)), sc, s=9, color="#6c8ebf", alpha=0.7)
        d.hlines(np.median(sc), i - 0.3, i + 0.3, color="k", lw=2)
    d.set_xticks(range(4))
    d.set_xticklabels([f"{b_}\n(n={len(groups[b_])})" for b_ in PAIR_PARTNERS])
    d.set_ylabel("Smith-Waterman score")
    d.set_title(f"D  Exp 2: 1M33 pocket 1 vs every pocket (ANOVA P = {an_score.pvalue:.3f})", loc="left", fontsize=9)
    d.text(0.12, max(r["score"] for r in groups["1A8S"]), "true match", ha="left", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "reproduction_summary.png", dpi=200)
    plt.close(fig)

    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    with open(out / "summary_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "original paper", "this project"])
        w.writerows(table)
    print("\nWrote reproduction_summary.png, summary.txt, summary_stats.csv")


if __name__ == "__main__":
    main()
