#!/usr/bin/env python3
"""
Builds the weighted Delaunay triangulation (also called a regular triangulation) of the atoms. I wrote this myself instead of using a library.

The idea: every atom is a sphere. I fill the space between the atom centers with tetrahedra (pyramids with 4 corners, where the corners are atom centers) with no gaps and no overlaps. In a Delaunay triangulation, the sphere through the 4 corners of any tetrahedron does not have any other atom inside it. The pocket finder later uses these tetrahedra to find the empty space (the pockets and voids).

"Weighted" means that the atoms have different sizes. Each atom gets a weight w = radius^2. If all the weights are equal it is the normal Delaunay triangulation, so the same code works for both.

How it works (Bowyer-Watson algorithm):
  BLOCK 1  tet_spheres        the sphere of a tetrahedron (center c and squared radius R2)
  BLOCK 2  start_tetrahedron  a giant tetrahedron that has every atom inside it
  BLOCK 3  the atoms are added one at a time. For each new atom:
             find_conflicting_tets  which tetrahedra does the new atom land inside? (they are not valid anymore)
             find_hole_faces        delete them, which leaves a hole with a surface made of triangles
             fill_hole              connect the new atom to every triangle of that surface
  BLOCK 4  volume check       the tetrahedra have to fill the giant tetrahedron exactly
  BLOCK 5  mark the "outer" tetrahedra (the ones that touch the giant one are outside the protein)

The test for "does atom p land inside the sphere (c, R2)?" is  |p - c|^2 - w_p - R2 < 0.

Usage (quick check):  python3 triangulation.py pdb_files_clean/1M33.pdb
"""

import sys
import time
import numpy as np


# ---------------------------------------------------------------- BLOCK 1
def tet_spheres(P, W):
    """Sphere of each tetrahedron: returns centers (T, 3) and squared radii R2 (T,).

    P : (T, 4, 3) coordinates of the 4 corners of each tetrahedron
    W : (T, 4)    weights of those 4 corners

    The center c is the point with the same "power distance" |c - corner|^2 - weight
    to all 4 corners. Setting corner a equal to corners b, c, d gives 3 linear
    equations for c, solved for all tetrahedra at once with numpy.
    """
    a = P[:, 0]                                              # first corner
    A = 2.0 * (P[:, 1:] - a[:, None, :])                     # coefficients (T, 3, 3)
    sq = np.sum(P * P, axis=2)                               # |corner|^2
    rhs = sq[:, 1:] - sq[:, [0]] - (W[:, 1:] - W[:, [0]])    # right-hand sides (T, 3)
    try:
        c = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        raise RuntimeError("A flat (zero-volume) tetrahedron appeared. "
                           "Try a different jitter or seed.")
    R2 = np.sum((c - a) ** 2, axis=1) - W[:, 0]
    return c, R2


def tet_volumes(P):
    """Volume of each tetrahedron; P has shape (T, 4, 3)."""
    a = P[:, 0]
    M = P[:, 1:] - a[:, None, :]
    return np.abs(np.linalg.det(M)) / 6.0


# ---------------------------------------------------------------- BLOCK 2
def start_tetrahedron(pts):
    """Corners (4, 3) of a giant tetrahedron, 100x the protein's size, around all atoms."""
    center = pts.mean(axis=0)
    big = 100.0 * np.ptp(pts, axis=0).max()
    return center + big * np.array([[1, 1, 1], [1, -1, -1],
                                    [-1, 1, -1], [-1, -1, 1]], dtype=float)


# ---------------------------------------------------------------- BLOCK 3
def find_conflicting_tets(centers, R2, p, w_p):
    """True for every tetrahedron whose sphere the new atom (position p, weight w_p) invades."""
    return (np.sum((centers - p) ** 2, axis=1) - w_p - R2) < 0.0


def find_hole_faces(tets, bad, M):
    """Triangles on the surface of the hole left by deleting the 'bad' tetrahedra.

    Each tetrahedron has 4 triangular faces. A face shared by two deleted
    tetrahedra is inside the hole; a face belonging to exactly ONE deleted
    tetrahedron is on the hole's surface. M is only used to turn a face
    (3 atom numbers) into one number so identical faces can be counted.
    """
    b = tets[bad]
    faces = np.concatenate([b[:, [1, 2, 3]], b[:, [0, 2, 3]],
                            b[:, [0, 1, 3]], b[:, [0, 1, 2]]])
    faces.sort(axis=1)                                       # same face = same sorted triple
    key = (faces[:, 0] * M + faces[:, 1]) * M + faces[:, 2]
    _, first, counts = np.unique(key, return_index=True, return_counts=True)
    return faces[first[counts == 1]]


def fill_hole(i, hole_faces, allp, allw):
    """Connect atom i to every surface triangle: returns the new tetrahedra and their spheres."""
    new = np.hstack([np.full((len(hole_faces), 1), i), hole_faces])
    centers, R2 = tet_spheres(allp[new], allw[new])
    return new, centers, R2


# ---------------------------------------------------------------- main routine
def regular_triangulation(coords, weights, jitter=1e-6, seed=0):
    """Weighted Delaunay triangulation of atoms (Bowyer-Watson).

    coords  : (N, 3) atom centers
    weights : (N,)   weight of each atom ((radius + probe)^2, or all equal for plain Delaunay)
    jitter  : every atom is shifted by up to +-jitter Angstroms in a random direction.
              This breaks perfect ties (4 atoms exactly on one sphere) that would
              confuse the algorithm; 1e-6 A is far below the PDB precision (0.001 A).

    Returns a dict:
        points  (N, 3)  the (slightly jittered) atom centers actually used
        tets    (T, 4)  atom numbers of each tetrahedron's corners; numbers >= N are
                        corners of the giant starting tetrahedron
        centers (T, 3)  sphere center of each tetrahedron
        R2      (T,)    squared sphere radius of each tetrahedron
        outer   (T,)    True if the tetrahedron touches the giant one (= outside the protein)
        hidden  list    atoms that became a corner of no tetrahedron (swallowed by neighbors)
        giant   (4, 3)  corners of the giant starting tetrahedron (these are "atoms" N..N+3)
    """
    n = len(coords)
    rng = np.random.default_rng(seed)
    pts = np.asarray(coords, dtype=float) + rng.uniform(-jitter, jitter, (n, 3))
    w = np.asarray(weights, dtype=float)

    # BLOCK 2: start with only the giant tetrahedron (its corners are "atoms" n..n+3, weight 0)
    allp = np.vstack([pts, start_tetrahedron(pts)])
    allw = np.concatenate([w, np.zeros(4)])
    M = n + 4
    tets = np.array([[n, n + 1, n + 2, n + 3]])
    C, R2 = tet_spheres(allp[tets], allw[tets])
    start_volume = tet_volumes(allp[tets])[0]

    # BLOCK 3: insert the atoms one at a time
    hidden = []
    for i in range(n):
        bad = find_conflicting_tets(C, R2, allp[i], allw[i])
        if not bad.any():
            hidden.append(i)                                 # atom swallowed by its neighbors
            continue
        hole_faces = find_hole_faces(tets, bad, M)
        new, nC, nR2 = fill_hole(i, hole_faces, allp, allw)

        keep = ~bad                                          # drop the bad tetrahedra, add the new ones
        tets = np.vstack([tets[keep], new])
        C = np.vstack([C[keep], nC])
        R2 = np.concatenate([R2[keep], nR2])

    # BLOCK 4: sanity check, the tetrahedra must exactly fill the giant tetrahedron
    total = tet_volumes(allp[tets]).sum()
    if abs(total - start_volume) > 1e-6 * start_volume:
        raise RuntimeError(f"Volume check failed: tetrahedra fill {total:.6g} "
                           f"but the giant tetrahedron has {start_volume:.6g}.")

    # BLOCK 5: tetrahedra that use a corner of the giant one lie outside the protein
    outer = (tets >= n).any(axis=1)
    return {"points": pts, "tets": tets, "centers": C, "R2": R2,
            "outer": outer, "hidden": hidden, "giant": allp[n:]}


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 triangulation.py <cleaned.pdb>")
    from load_atoms import load_atoms, PROBE_RADIUS

    coords, radii, info = load_atoms(sys.argv[1])
    weights = (radii + PROBE_RADIUS) ** 2        # atom size grown by the probe radius
    t0 = time.time()
    tri = regular_triangulation(coords, weights)
    print(f"Atoms:               {len(coords)}")
    print(f"Hidden atoms:        {len(tri['hidden'])}")
    print(f"Tetrahedra total:    {len(tri['tets'])}")
    print(f"  outer (outside):   {int(tri['outer'].sum())}")
    print(f"  inner:             {int((~tri['outer']).sum())}")
    print(f"Time:                {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()