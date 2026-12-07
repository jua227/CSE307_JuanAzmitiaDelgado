#!/usr/bin/env python3
"""
Test for pockets.py, using a completely different method.

I put a fine 3D grid over the protein and mark every grid point that is outside all the (atom + probe) balls, which is where the center of a water molecule can be. Then I flood-fill those points (scipy.ndimage.label). The group that touches the edge of the box is the outside of the protein, and every other group is a buried cavity.

A grid is only accurate to about one grid spacing, and many pockets have necks that are narrower than that. So I build the grid twice, to squeeze the true answer in between:
  tight grid  the balls are a bit too big (radius + MARGIN), so anything that is buried in the real protein is certainly buried here.
  loose grid  the balls are a bit too small (radius - MARGIN), so anything that is open in the real protein is certainly open here.

  Test 1  Every void from pockets.py has to be buried in the tight grid, and two different voids have to be in two different grid groups.
  Test 2  Every pocket from pockets.py has to reach the outside in the loose grid.
  Test 3  Every group that is buried even in the loose grid (and still has room in the tight grid) has to contain a void from pockets.py.

A void or pocket that has less room than the grid can see is counted as "too small to check", it is not counted as a failure.

Before the protein, Test 0 runs three made-up shapes where the answer is known:
  a hollow ball of atoms           -> exactly 1 void, with a volume close to the inside of the ball
  the same ball with a small hole  -> exactly 1 pocket with 1 mouth
  half of the ball (a bowl)        -> nothing (a bowl drains to the outside)

Usage:  python3 test_pockets.py pdb_files_clean/1A8S.pdb
"""

import sys
import numpy as np
from scipy import ndimage

from load_atoms import load_atoms, PROBE_RADIUS
from triangulation import regular_triangulation
import pockets as pk

STEP = 0.2      # grid spacing, Angstroms
MARGIN = 0.3    # how much the balls are grown / shrunk for the tight / loose grid


def free_space_grid(coords, big_r):
    """3D True/False grid: True where a point is outside every (atom + probe) ball."""
    lo = coords.min(0) - 6.0                          # box = protein + 6 A on every side
    shape = np.ceil((coords.max(0) + 6.0 - lo) / STEP).astype(int) + 1
    free = np.ones(shape, dtype=bool)
    for xyz, r in zip(coords, big_r):
        a = np.maximum(np.floor((xyz - r - lo) / STEP).astype(int), 0)
        b = np.minimum(np.ceil((xyz + r - lo) / STEP).astype(int) + 1, shape)
        gx, gy, gz = (lo[d] + STEP * np.arange(a[d], b[d]) for d in range(3))
        d2 = ((gx - xyz[0]) ** 2)[:, None, None] + ((gy - xyz[1]) ** 2)[None, :, None] \
            + ((gz - xyz[2]) ** 2)[None, None, :]
        free[a[0]:b[0], a[1]:b[1], a[2]:b[2]] &= d2 > r * r
    return free, lo


def shell_of_atoms(n=420, big=8.0):
    """n atom centers spread evenly on a sphere of radius `big` (a hollow ball)."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    ang = i * np.pi * (3.0 - np.sqrt(5.0))            # golden-angle spiral
    ring = np.sqrt(1.0 - z * z)
    return big * np.column_stack([ring * np.cos(ang), ring * np.sin(ang), z])


def test_known_shapes():
    """Test 0: three shapes where the right answer is known in advance."""
    ball = shell_of_atoms()
    ok = True
    cases = [("hollow ball      ", ball, (0, 1)),
             ("ball with a hole ", ball[ball[:, 2] < 8.0 * np.cos(np.radians(35))], (1, 0)),
             ("bowl (half ball) ", ball[ball[:, 2] < 0.0], (0, 0))]
    for name, xyz, want in cases:
        radii = np.full(len(xyz), 1.70)
        info = [("C", "XXX", "A", i, "C") for i in range(len(xyz))]
        found = [p for p in pk.find_pockets(xyz, radii, info, PROBE_RADIUS) if p["volume"] > 50]
        got = (sum(p["kind"] == "pocket" for p in found), sum(p["kind"] == "void" for p in found))
        note = ""
        if want == (0, 1) and got == want:            # volume check: ball of radius 8 - 1.7
            exact = 4.0 / 3.0 * np.pi * (8.0 - 1.70) ** 3
            note = f"  volume {found[0]['volume']:.0f} vs about {exact:.0f} A^3"
            ok &= abs(found[0]["volume"] - exact) < 0.15 * exact
        if want == (1, 0) and got == want:
            note = f"  mouths: {found[0]['mouths']}"
            ok &= found[0]["mouths"] == 1
        ok &= got == want
        print(f"Test 0 {name} pockets, voids = {got}  expected {want}{note}  "
              f"-> {'PASS' if got == want else 'FAIL'}")
    return ok


def main():
    ok0 = test_known_shapes()
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 test_pockets.py <cleaned.pdb>")
    coords, radii, info = load_atoms(sys.argv[1])
    n = len(coords)
    big_r = radii + PROBE_RADIUS

    # --- our answer, plus the best "probe spot" of each pocket/void: the sphere
    #     center of its roomiest tetrahedron (it is outside every ball by R = sqrt(R2))
    tri = regular_triangulation(coords, big_r ** 2)
    found = pk.find_pockets(coords, radii, info, PROBE_RADIUS)
    tet_of = {tuple(sorted(t)): i for i, t in enumerate(tri["tets"].tolist())}

    # --- the two grid answers
    tight, lo = free_space_grid(tri["points"], big_r + MARGIN)
    loose, _ = free_space_grid(tri["points"], big_r - MARGIN)
    g_tight, _ = ndimage.label(tight)                 # 6-neighbor flood fill
    g_loose, n_loose = ndimage.label(loose)
    out_tight, out_loose = g_tight[0, 0, 0], g_loose[0, 0, 0]

    claimed_tight, claimed_loose = {}, set()
    bad_void, bad_pocket, small = 0, 0, 0
    for p in found:
        atoms = set(p["atoms"])
        mine = [i for t, i in tet_of.items() if set(t) <= atoms and tri["R2"][i] > 0]
        best = max(mine, key=lambda i: tri["R2"][i])
        cell = tuple(np.round((tri["centers"][best] - lo) / STEP).astype(int))
        if p["kind"] == "void":
            claimed_loose.add(g_loose[cell])
        # room = gap between the probe spot and the nearest of the 4 balls around it
        r4 = big_r[tri["tets"][best]]
        room = (np.sqrt(tri["R2"][best] + r4 ** 2) - r4).min()
        if room < MARGIN + STEP:                      # too little room for the grid to see
            small += 1
            continue
        if p["kind"] == "void":
            g = g_tight[cell]
            if g != 0 and g != out_tight and g not in claimed_tight:
                claimed_tight[g] = p["rank"]
            else:
                bad_void += 1
        elif g_loose[cell] != out_loose:
            bad_pocket += 1

    # groups buried in the loose grid that still have room in the tight grid
    sure = set(np.unique(g_loose[tight]).tolist()) - {0, out_loose}
    unclaimed = sure - claimed_loose

    n_void = sum(p["kind"] == "void" for p in found)
    print(f"{n} atoms, grid {tight.shape}, spacing {STEP} A, margin {MARGIN} A")
    print(f"pockets.py: {len(found) - n_void} pockets, {n_void} voids "
          f"({small} too small for the grid to check)")
    print(f"grid:       {len(sure)} groups that are certainly buried")
    print(f"Test 1 (voids are buried, one group each):   {'PASS' if bad_void == 0 else f'FAIL ({bad_void})'}")
    print(f"Test 2 (pockets connect to the outside):     {'PASS' if bad_pocket == 0 else f'FAIL ({bad_pocket})'}")
    print(f"Test 3 (no buried group left unexplained):   {'PASS' if not unclaimed else f'FAIL ({len(unclaimed)})'}")
    print("ALL TESTS PASSED" if ok0 and bad_void == 0 and bad_pocket == 0 and not unclaimed else "SOME TESTS FAILED")


if __name__ == "__main__":
    main()
