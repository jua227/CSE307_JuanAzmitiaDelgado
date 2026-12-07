#!/usr/bin/env python3
"""
Tests for triangulation.py.
Test A: with equal sizes my result should match scipy's Delaunay. Test B: with the real sizes it should match a 4D lifted convex hull.
Usage:
    python3 test_triangulation.py pdb_files_clean/1M33.pdb
    python3 test_triangulation.py            (uses a random protein-like test set)
"""

import sys
import time
import numpy as np
from scipy.spatial import Delaunay, ConvexHull, cKDTree

from triangulation import regular_triangulation, tet_volumes


def fake_protein(n_target=2000, seed=1):
    rng = np.random.default_rng(seed)
    cand = rng.normal(size=(6 * n_target, 3))
    cand *= (rng.uniform(size=(len(cand), 1)) ** (1 / 3)) / np.linalg.norm(
        cand, axis=1, keepdims=True)
    cand *= 20.0
    removed = np.zeros(len(cand), bool)
    for a, b in sorted(cKDTree(cand).query_pairs(1.25)):
        if not removed[a] and not removed[b]:
            removed[b] = True
    coords = cand[~removed][:n_target]
    radii = rng.choice([1.70, 1.55, 1.52, 1.80], size=len(coords),
                       p=[0.64, 0.18, 0.17, 0.01])
    return coords, radii


def tet_set(tets, n):
    real = tets[(tets < n).all(axis=1)]
    return {tuple(t) for t in np.sort(real, axis=1)}


def compare(name, ours, theirs, pts):
    only_ours = ours - theirs
    only_theirs = theirs - ours
    both = ours & theirs
    vol = lambda S: tet_volumes(pts[np.array(sorted(S))]).sum() if S else 0.0
    frac = vol(only_theirs) / max(vol(theirs), 1e-12)
    ok = (len(only_ours) == 0) and (frac < 1e-3)
    print(f"{name}: ours={len(ours)}  scipy={len(theirs)}  shared={len(both)}  "
          f"only-ours={len(only_ours)}  only-scipy={len(only_theirs)} "
          f"({100 * frac:.4f}% of volume)  -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    if len(sys.argv) == 2:
        from load_atoms import load_atoms, PROBE_RADIUS
        coords, radii, _ = load_atoms(sys.argv[1])
    else:
        from load_atoms import PROBE_RADIUS
        coords, radii = fake_protein()
        print("(no PDB given: using a random protein-like test set)")
    n = len(coords)
    print(f"{n} atoms")

    t0 = time.time()
    triA = regular_triangulation(coords, np.zeros(n))
    print(f"Test A built in {time.time() - t0:.1f}s")
    ptsA = triA["points"]
    ok_a = compare("Test A (equal sizes) ", tet_set(triA["tets"], n),
                   {tuple(t) for t in np.sort(Delaunay(ptsA).simplices, axis=1)},
                   ptsA)

    weights = (radii + PROBE_RADIUS) ** 2
    t0 = time.time()
    triB = regular_triangulation(coords, weights)
    print(f"Test B built in {time.time() - t0:.1f}s "
          f"(hidden atoms: {len(triB['hidden'])})")
    ptsB = triB["points"]
    cen = ptsB - ptsB.mean(axis=0)
    lifted = np.hstack([cen, (np.sum(cen ** 2, axis=1) - weights)[:, None]])
    hull = ConvexHull(lifted)
    lower = hull.equations[:, 3] < 0
    theirsB = {tuple(t) for t in np.sort(hull.simplices[lower], axis=1)}
    ok_b = compare("Test B (real sizes)  ", tet_set(triB["tets"], n), theirsB, ptsB)

    print("ALL TESTS PASSED" if ok_a and ok_b else "SOME TESTS FAILED")


if __name__ == "__main__":
    main()