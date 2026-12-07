#!/usr/bin/env python3
"""
Finds the pockets and voids of a protein from its weighted Delaunay triangulation, measures them, and lists the atoms and residues that line each one. The method is from Liang, Edelsbrunner & Woodward (1998).

The idea: every atom is a ball with a radius of (van der Waals radius + probe radius). The center of a water molecule (the probe) can only be where there is no ball. triangulation.py fills the space with tetrahedra, and this file sorts them to find the places where a water molecule fits and is closed in by the protein.

How it works:
  BLOCK 1  find_empty_tets   A tetrahedron is "empty" if its sphere has R2 > 0. That means there is a point between its 4 atoms that is outside all 4 balls, so there is room for a water molecule. (R2 <= 0 means the 4 balls overlap and seal it off. All the sealed tetrahedra together are the alpha shape, which is the body of the protein.)
  BLOCK 2  find_neighbors    Which tetrahedron is on the other side of each of the 4 faces.
  BLOCK 3  wall_faces        Is the triangle between two tetrahedra sealed by its 3 atoms (a wall)?
  BLOCK 4  flows_to_outside  The discrete flow. A tetrahedron "flows" through a face when its sphere center is beyond that face (this is the 3D version of an obtuse triangle). I follow the flow, and if it ends up outside the protein then the tetrahedron is only a shallow dent and not a pocket.
  BLOCK 5  group_pockets     The empty tetrahedra that are left are joined together when they share an open triangle (one that is not a wall). Each group is one pocket.
  BLOCK 6  count_mouths      A mouth is made of the open triangles between a pocket and the outside. 0 mouths means it is a void (a closed cavity), 1 or more means it is a pocket.
  BLOCK 7  pocket_volume     The volume of the tetrahedra of the group minus the parts of the atoms that are inside them.
  BLOCK 8  lining            The atoms at the corners of the tetrahedra of a pocket, and the residues that those atoms belong to.

Usage:  python3 pockets.py pdb_files_clean/1A8S.pdb
"""

import sys
import numpy as np

from triangulation import regular_triangulation, tet_volumes

# The 4 faces of a tetrahedron with corners (0, 1, 2, 3). Face k is the one
# OPPOSITE corner k, so it uses the other three corners.
FACE_CORNERS = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])

SAMPLES_PER_A3 = 200     # random points per cubic Angstrom used to measure volume


# ---------------------------------------------------------------- BLOCK 1
def find_empty_tets(R2, outer):
    """True for every tetrahedron inside the protein's hull that has room for the probe."""
    return (R2 > 0.0) & ~outer


# ---------------------------------------------------------------- BLOCK 2
def find_neighbors(tets, M):
    """neighbors[t, k] = the tetrahedron sharing face k of tetrahedron t (-1 if none).

    Every triangle belongs to at most 2 tetrahedra. Turn each face (3 atom
    numbers, sorted) into one number, sort those numbers, and equal numbers end
    up next to each other: those two tetrahedra are neighbors.
    """
    T = len(tets)
    faces = np.sort(tets[:, FACE_CORNERS], axis=2).reshape(-1, 3)       # (4T, 3)
    key = (faces[:, 0] * M + faces[:, 1]) * M + faces[:, 2]
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]                            # pairs of equal faces
    a, b = order[:-1][same], order[1:][same]
    neighbors = np.full(4 * T, -1)
    neighbors[a] = b // 4                                               # face number -> tetrahedron number
    neighbors[b] = a // 4
    return neighbors.reshape(T, 4)


# ---------------------------------------------------------------- BLOCK 3
def triangle_spheres(P, W):
    """Smallest sphere of each triangle: centers (F, 3) and squared radii R2 (F,).

    Same idea as tet_spheres in triangulation.py, with 3 corners: the center is
    the point IN THE TRIANGLE'S PLANE with the same power distance to all 3
    corners. R2 <= 0 means the 3 balls have a common overlap on the triangle.
    """
    a = P[:, 0]
    u, v = P[:, 1] - a, P[:, 2] - a
    uu, uv, vv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1)
    r1 = uu - (W[:, 1] - W[:, 0])
    r2 = vv - (W[:, 2] - W[:, 0])
    det = 4.0 * (uu * vv - uv * uv)
    s = (2.0 * vv * r1 - 2.0 * uv * r2) / det
    t = (2.0 * uu * r2 - 2.0 * uv * r1) / det
    c = a + s[:, None] * u + t[:, None] * v
    return c, ((c - a) ** 2).sum(1) - W[:, 0]


def wall_faces(tets, neighbors, R2, allp, allw):
    """wall[t, k] = True if face k of tetrahedron t is sealed (part of the alpha shape).

    A triangle is a wall if
      (a) a tetrahedron on either side of it is sealed (R2 <= 0), or
      (b) its own 3 balls overlap on it (triangle R2 <= 0) and no 4th atom from
          either neighboring tetrahedron pokes into the triangle's sphere.
    """
    T = len(tets)
    face_atoms = tets[:, FACE_CORNERS]                                  # (T, 4, 3)
    c, r2 = triangle_spheres(allp[face_atoms].reshape(-1, 3, 3),
                             allw[face_atoms].reshape(-1, 3))
    c, r2 = c.reshape(T, 4, 3), r2.reshape(T, 4)

    # does the 4th atom of THIS tetrahedron poke into the triangle's sphere?
    opposite = tets                                                     # corner k is opposite face k
    poke = (((allp[opposite] - c) ** 2).sum(2) - allw[opposite] - r2) < 0.0

    # the same question for the tetrahedron on the other side of the face
    back = np.zeros((T, 4), dtype=int)                                  # which face of the neighbor is this one
    for k in range(4):
        nb = neighbors[:, k]
        ok = nb >= 0
        back[ok, k] = np.argmax(neighbors[nb[ok]] == np.arange(T)[ok, None], axis=1)
    nb_safe = np.where(neighbors >= 0, neighbors, 0)
    poke_other = np.where(neighbors >= 0, poke[nb_safe, back], False)

    sealed = R2 <= 0.0
    side_sealed = sealed[:, None] | np.where(neighbors >= 0, sealed[nb_safe], False)
    return side_sealed | ((r2 <= 0.0) & ~poke & ~poke_other)


# ---------------------------------------------------------------- BLOCK 4
def flow_faces(tets, centers, allp):
    """flow[t, k] = True if tetrahedron t flows out through its face k.

    That happens when the sphere center and corner k are on OPPOSITE sides of
    face k (the center has left the tetrahedron through that face).
    """
    P = allp[tets]                                                      # (T, 4, 3)
    flow = np.zeros((len(tets), 4), dtype=bool)
    for k in range(4):
        f0, f1, f2 = (P[:, j] for j in FACE_CORNERS[k])
        normal = np.cross(f1 - f0, f2 - f0)                             # arrow sticking out of the face
        side_corner = ((P[:, k] - f0) * normal).sum(1)
        side_center = ((centers - f0) * normal).sum(1)
        flow[:, k] = side_corner * side_center < 0.0
    return flow


def flows_to_outside(empty, outer, neighbors, flow):
    """True for every empty tetrahedron whose flow reaches the outside of the protein.

    Start from the outer tetrahedra and walk the flow BACKWARDS: any empty
    tetrahedron that flows into one already marked gets marked too.
    """
    drains = outer.copy()
    todo = list(np.flatnonzero(outer))
    while todo:
        t = todo.pop()
        for k in range(4):
            nb = neighbors[t, k]                                        # does nb flow into t?
            if nb < 0 or drains[nb] or not empty[nb]:
                continue
            if flow[nb][neighbors[nb] == t].any():
                drains[nb] = True
                todo.append(nb)
    return drains & empty


# ---------------------------------------------------------------- BLOCK 5
def group_pockets(in_pocket, neighbors, wall):
    """Give every pocket tetrahedron a group number (-1 = not in a pocket).

    Two pocket tetrahedra are in the same group if they share an open triangle.
    """
    label = np.full(len(in_pocket), -1)
    n_groups = 0
    for start in np.flatnonzero(in_pocket):
        if label[start] >= 0:
            continue
        label[start] = n_groups
        todo = [start]
        while todo:
            t = todo.pop()
            for k in range(4):
                nb = neighbors[t, k]
                if nb >= 0 and in_pocket[nb] and label[nb] < 0 and not wall[t, k]:
                    label[nb] = n_groups
                    todo.append(nb)
        n_groups += 1
    return label, n_groups


# ---------------------------------------------------------------- BLOCK 6
def count_mouths(members, tets, label, neighbors, wall):
    """Number of mouths of one pocket, and the atoms on the rims of its mouths.

    A mouth triangle is an open triangle between a pocket tetrahedron and a
    tetrahedron that is NOT in a pocket (it drains to the outside). Mouth
    triangles that share an edge are one and the same mouth.
    """
    mouth = []                                                          # each mouth triangle = 3 atom numbers
    for t in members:
        for k in range(4):
            nb = neighbors[t, k]
            if not wall[t, k] and (nb < 0 or label[nb] < 0):
                mouth.append(sorted(tets[t, FACE_CORNERS[k]]))
    if not mouth:
        return 0, set()

    group = list(range(len(mouth)))                                     # group[i] = mouth number of triangle i
    for i in range(len(mouth)):
        for j in range(i):
            if len(set(mouth[i]) & set(mouth[j])) == 2 and group[i] != group[j]:
                old, new = group[i], group[j]
                group = [new if g == old else g for g in group]
    return len(set(group)), {a for tri in mouth for a in tri}


# ---------------------------------------------------------------- BLOCK 7
def pocket_volume(members, tets, allp, radii, rng):
    """Volume (cubic Angstroms) of one pocket = its tetrahedra minus the atoms inside them.

    Returns (tetrahedra volume, volume outside all van der Waals atoms).
    Measured by throwing random points into each tetrahedron and counting the
    share that lands outside every atom.
    """
    corners = allp[tets[members]]                                       # (m, 4, 3)
    vols = tet_volumes(corners)
    atom_xyz, atom_r2 = allp[:len(radii)], radii ** 2

    free = 0.0
    for tet, vol in zip(corners, vols):
        # atoms close enough to matter: inside this tetrahedron's bounding box + 2 A
        near = np.all((atom_xyz > tet.min(0) - 2.0) & (atom_xyz < tet.max(0) + 2.0), axis=1)
        n = max(50, int(vol * SAMPLES_PER_A3))
        w = rng.dirichlet(np.ones(4), size=n)                           # random mix of the 4 corners
        pts = w @ tet                                                   # = random points inside the tetrahedron
        d2 = ((pts[:, None, :] - atom_xyz[near][None, :, :]) ** 2).sum(2)
        free += vol * np.mean((d2 > atom_r2[near]).all(axis=1))
    return vols.sum(), free


# ---------------------------------------------------------------- main routine
def find_pockets(coords, radii, info, probe, seed=0):
    """Find, measure and describe every pocket and void.

    Returns a list of dicts, largest volume first. Each dict has:
        rank      1 = largest
        kind      "pocket" (has a mouth) or "void" (no mouth)
        mouths    number of mouth openings
        n_tets    number of empty tetrahedra in it
        tet_vol   volume of those tetrahedra
        volume    volume not occupied by atoms (used for ranking)
        atoms     sorted atom numbers lining it (index into coords / info)
        rim       atom numbers on the rim of its mouths
        residues  sorted (chain, residue_number, residue_name) lining it
    """
    n = len(coords)
    weights = (radii + probe) ** 2
    tri = regular_triangulation(coords, weights)
    tets, centers, R2, outer = tri["tets"], tri["centers"], tri["R2"], tri["outer"]
    allp = np.vstack([tri["points"], tri["giant"]])                     # atoms, then the 4 giant corners
    allw = np.concatenate([weights, np.zeros(4)])

    empty = find_empty_tets(R2, outer)                                  # BLOCK 1
    neighbors = find_neighbors(tets, n + 4)                             # BLOCK 2

    # BLOCK 3. Outer tetrahedra are not part of the protein, so for the wall
    # test a face on the protein's hull has "no neighbor" (-1) on its outer side.
    is_outer_nb = (neighbors >= 0) & outer[np.where(neighbors >= 0, neighbors, 0)]
    wall = wall_faces(tets, np.where(is_outer_nb, -1, neighbors), R2, allp, allw)

    flow = flow_faces(tets, centers, allp)                              # BLOCK 4
    drains = flows_to_outside(empty, outer, neighbors, flow)
    in_pocket = empty & ~drains
    label, n_groups = group_pockets(in_pocket, neighbors, wall)         # BLOCK 5

    rng = np.random.default_rng(seed)
    pockets = []
    for g in range(n_groups):
        members = np.flatnonzero(label == g)
        mouths, rim = count_mouths(members, tets, label, neighbors, wall)   # BLOCK 6
        tet_vol, volume = pocket_volume(members, tets, allp, radii, rng)    # BLOCK 7
        atoms = sorted(set(tets[members].ravel().tolist()))                 # BLOCK 8
        residues = sorted({(info[a][2], info[a][3], info[a][1]) for a in atoms})
        pockets.append({"kind": "pocket" if mouths else "void", "mouths": mouths,
                        "n_tets": len(members), "tet_vol": tet_vol, "volume": volume,
                        "atoms": atoms, "rim": sorted(rim), "residues": residues})

    pockets.sort(key=lambda p: -p["volume"])
    for rank, p in enumerate(pockets, start=1):
        p["rank"] = rank
    return pockets


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 pockets.py <cleaned.pdb>")
    from load_atoms import load_atoms, PROBE_RADIUS

    coords, radii, info = load_atoms(sys.argv[1])
    pockets = find_pockets(coords, radii, info, PROBE_RADIUS)

    n_void = sum(p["kind"] == "void" for p in pockets)
    print(f"Atoms: {len(coords)}   pockets: {len(pockets) - n_void}   voids: {n_void}")
    print("rank  kind    mouths  tets  volume(A^3)  atoms  residues")
    for p in pockets:
        print(f"{p['rank']:>4}  {p['kind']:<6}  {p['mouths']:>6}  {p['n_tets']:>4}  "
              f"{p['volume']:>11.1f}  {len(p['atoms']):>5}  {len(p['residues']):>8}")
    top = pockets[0]
    print(f"\nResidues lining the largest ({top['kind']} 1):")
    print("  " + " ".join(f"{name}{num}" for _, num, name in top["residues"]))


if __name__ == "__main__":
    main()
