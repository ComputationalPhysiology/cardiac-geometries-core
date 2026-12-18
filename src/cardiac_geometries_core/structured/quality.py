"""Mesh quality and conformity checks.

Used by the tests and by :func:`~cardiac_geometries_core.structured.blocks.assemble` as a
self-check. Quadrilateral and triangle meshes are taken to lie in the xy-plane.
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Tuple

import numpy as np

from .mesh import GRID_NODE_OFFSETS, SIMPLEX_EDGES, TDIM, Mesh

#: Number of corners of each cell type.
N_CORNERS: Dict[str, int] = {"hexahedron": 8, "quadrilateral": 4, "tetrahedron": 4, "triangle": 3}

#: Number of corners of a facet of each cell type.
FACET_CORNERS: Dict[str, int] = {
    "hexahedron": 4,
    "quadrilateral": 2,
    "tetrahedron": 3,
    "triangle": 2,
}


def facet_nodes(cell_type: str, order: int) -> np.ndarray:
    """Local node indices of each facet of a cell, shape (facets, nodes per facet).

    The corners of each facet come first.
    """
    if cell_type in ("hexahedron", "quadrilateral"):
        offsets = np.array(GRID_NODE_OFFSETS[(cell_type, order)])
        return np.array(
            [
                np.flatnonzero(offsets[:, axis] == side)
                for axis in range(offsets.shape[1])
                for side in (0, order)
            ]
        )
    n_corners = N_CORNERS[cell_type]
    edges = SIMPLEX_EDGES[cell_type]
    facets = []
    for corners in itertools.combinations(range(n_corners), n_corners - 1):
        nodes = list(corners)
        if order == 2:
            nodes += [
                n_corners + e for e, (a, b) in enumerate(edges) if a in corners and b in corners
            ]
        facets.append(nodes)
    return np.array(facets)


def _corner_frames(cell_type: str) -> List[Tuple[int, ...]]:
    """For each corner: (corner, neighbour along each local direction..., sign).

    ``sign * det(edges to the neighbours)`` is positive for a positively oriented cell.
    """
    if cell_type in ("hexahedron", "quadrilateral"):
        corners = [tuple(c) for c in GRID_NODE_OFFSETS[(cell_type, 1)]]
        frames = []
        for i, c in enumerate(corners):
            neighbours = []
            for axis in range(len(c)):
                flipped = list(c)
                flipped[axis] = 1 - flipped[axis]
                neighbours.append(corners.index(tuple(flipped)))
            frames.append((i, *neighbours, (-1) ** sum(c)))
        return frames
    if cell_type == "tetrahedron":  # even permutations of (0, 1, 2, 3)
        return [(0, 1, 2, 3, 1), (1, 0, 3, 2, 1), (2, 3, 0, 1, 1), (3, 2, 1, 0, 1)]
    return [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1)]  # triangle


#: Scale making the regular simplex give 1: 1 / det of its normalised corner frame.
_SIMPLEX_SCALE = {"tetrahedron": np.sqrt(2.0), "triangle": 2.0 / np.sqrt(3.0)}


def corner_scaled_jacobians(points: np.ndarray, cells: np.ndarray, cell_type: str) -> np.ndarray:
    """Scaled Jacobian at every corner of every cell, shape (cells, corners).

    ``det(e1, e2[, e3]) / (|e1| |e2| [|e3|])``, with ``e_i`` the edges from a corner to its
    neighbouring corners (2D: the z-component of the cross product). Only the corner nodes
    of ``cells`` are used. A corner with a zero-length edge gives 0.
    """
    tdim = TDIM[cell_type]
    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells)
    values = []
    for frame in _corner_frames(cell_type):
        corner, neighbours, sign = frame[0], frame[1:-1], frame[-1]
        origin = points[cells[:, corner]]
        edges = np.stack([points[cells[:, n]] - origin for n in neighbours], axis=1)
        if tdim == 3:
            det = np.linalg.det(edges)
        else:
            det = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
        lengths = np.prod(np.linalg.norm(edges, axis=2), axis=1)
        safe = np.where(lengths > 0, lengths, 1.0)
        values.append(np.where(lengths > 0, sign * det / safe, 0.0))
    result = np.stack(values, axis=1)
    return result * _SIMPLEX_SCALE.get(cell_type, 1.0)


def scaled_jacobians(mesh: Mesh) -> np.ndarray:
    """The minimum scaled Jacobian over the corners of each cell, shape (cells,).

    1 for a unit cube or square and for the regular tetrahedron or triangle; negative for
    an inverted cell.
    """
    return corner_scaled_jacobians(mesh.points, mesh.cells, mesh.cell_type).min(axis=1)


def _facets(mesh: Mesh) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All facets of all cells: (nodes (cells*facets, nodes), keys, inverse, counts).

    ``keys`` are the distinct facets as sorted corner tuples; ``inverse`` maps each facet
    of each cell to its key; ``counts`` is the number of cells sharing each key.
    """
    local = facet_nodes(mesh.cell_type, mesh.order)
    nodes = np.asarray(mesh.cells)[:, local].reshape(-1, local.shape[1])
    corners = np.sort(nodes[:, : FACET_CORNERS[mesh.cell_type]], axis=1)
    keys, inverse, counts = np.unique(corners, axis=0, return_inverse=True, return_counts=True)
    return nodes, keys, inverse.reshape(-1), counts


def boundary_facets(mesh: Mesh) -> np.ndarray:
    """The facets that belong to exactly one cell, as sorted corner tuples (sorted rows)."""
    _, keys, _, counts = _facets(mesh)
    return keys[counts == 1]


def check_conforming(mesh: Mesh) -> None:
    """Raise ``ValueError`` naming the first violation of conformity.

    Checks, in this order, that:

    - no cell repeats a node;
    - no facet is shared by more than two cells;
    - two cells sharing the corners of a facet also share all its higher-order nodes;
    - no facet is in two facet groups (or twice in one);
    - every facet in a facet group is a boundary facet;
    - every boundary facet is in a facet group. (So a block face left unmarked must
      coincide with another block's face.)
    """
    cells = np.asarray(mesh.cells)
    ordered = np.sort(cells, axis=1)
    repeats = np.flatnonzero(np.any(ordered[:, 1:] == ordered[:, :-1], axis=1))
    if len(repeats) > 0:
        c = repeats[0]
        raise ValueError(f"Cell {c} repeats a node: {cells[c].tolist()}")

    nodes, keys, inverse, counts = _facets(mesh)
    n_facets = len(facet_nodes(mesh.cell_type, mesh.order))
    crowded = np.flatnonzero(counts > 2)
    if len(crowded) > 0:
        k = crowded[0]
        owners = np.flatnonzero(inverse == k) // n_facets
        raise ValueError(
            f"Facet {keys[k].tolist()} is shared by {counts[k]} cells: {owners.tolist()}"
        )

    occurrence = np.argsort(inverse, kind="stable")
    shared = np.flatnonzero(counts[inverse[occurrence]] == 2)
    first, second = occurrence[shared[0::2]], occurrence[shared[1::2]]
    mismatch = np.flatnonzero(
        np.any(np.sort(nodes[first], axis=1) != np.sort(nodes[second], axis=1), axis=1)
    )
    if len(mismatch) > 0:
        a, b = first[mismatch[0]], second[mismatch[0]]
        raise ValueError(
            f"Cells {a // n_facets} and {b // n_facets} share the corners of facet "
            f"{keys[inverse[a]].tolist()} but not its higher-order nodes"
        )

    _check_facet_groups(mesh, keys, counts)


def _check_facet_groups(mesh: Mesh, keys: np.ndarray, counts: np.ndarray) -> None:
    n_corners = keys.shape[1]
    facet_groups = [g for g in mesh.groups if g.dim == mesh.tdim - 1]
    marked_keys = [np.sort(np.asarray(g.entities)[:, :n_corners], axis=1) for g in facet_groups]
    owner = np.concatenate(
        [np.full(len(k), i) for i, k in enumerate(marked_keys)] + [np.zeros(0, int)]
    )
    marked = np.concatenate(marked_keys + [np.zeros((0, n_corners), dtype=keys.dtype)])

    distinct, first, inverse, multiplicity = np.unique(
        marked, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    inverse = inverse.reshape(-1)
    if np.any(multiplicity > 1):
        k = np.flatnonzero(multiplicity > 1)[0]
        names = [facet_groups[i].name for i in owner[inverse == k]]
        raise ValueError(
            f"Facet {distinct[k].tolist()} is marked more than once, in groups "
            + " and ".join(repr(n) for n in names)
        )

    boundary = keys[counts == 1]
    on_boundary = rows_in(distinct, boundary)
    if not np.all(on_boundary):
        k = np.flatnonzero(~on_boundary)[0]
        name = facet_groups[owner[first[k]]].name
        raise ValueError(
            f"Group {name!r} marks facet {distinct[k].tolist()}, which is not a boundary facet"
        )

    unmarked = ~rows_in(boundary, distinct)
    if np.any(unmarked):
        k = np.flatnonzero(unmarked)[0]
        centroid = np.asarray(mesh.points)[boundary[k]].mean(axis=0)
        raise ValueError(
            f"Boundary facet {boundary[k].tolist()} at {centroid.tolist()} has no marker "
            "(is a block face unmatched?)"
        )


def rows_in(rows: np.ndarray, table: np.ndarray) -> np.ndarray:
    """For each row of ``rows``, whether it is a row of ``table`` (both 2D int arrays)."""
    if len(rows) == 0 or len(table) == 0:
        return np.zeros(len(rows), dtype=bool)
    both = np.concatenate([table, rows])
    _, inverse = np.unique(both, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    present = np.zeros(inverse.max() + 1, dtype=bool)
    present[inverse[: len(table)]] = True
    return present[inverse[len(table) :]]


def facet_normals(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The right-hand normal of each facet, from its corners: a line (in the xy-plane) turned
    clockwise (the outward normal of a counter-clockwise boundary), a triangle's edge cross
    product, a quadrilateral's diagonal cross product."""
    p = points[corners]
    if corners.shape[1] == 2:
        tangent = p[:, 1] - p[:, 0]
        return np.stack([tangent[:, 1], -tangent[:, 0], np.zeros(len(p))], axis=-1)
    if corners.shape[1] == 3:
        return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])


def check_facets_outward(mesh: Mesh) -> None:
    """Check that every facet of every facet group points out of the cell it bounds.

    A facet's normal (:func:`facet_normals`) must have a positive dot product with the facet's
    corner centroid minus its cell's corner centroid.

    Raises
    ------
    ValueError
        If a group has facets pointing into the mesh (the message names the first such group
        and counts them), or if the mesh has no facet groups.
    """
    n_corners = FACET_CORNERS[mesh.cell_type]
    local = facet_nodes(mesh.cell_type, mesh.order)[:, :n_corners]
    cells = np.asarray(mesh.cells)
    keys = np.sort(cells[:, local], axis=2).reshape(-1, n_corners)
    owner = {tuple(k): i // len(local) for i, k in enumerate(keys.tolist())}
    cell_centres = mesh.points[cells[:, : N_CORNERS[mesh.cell_type]]].mean(axis=1)
    checked = 0
    for g in mesh.groups:
        if g.dim != mesh.tdim - 1:
            continue
        corners = np.asarray(g.entities)[:, :n_corners]
        owners = [owner[tuple(sorted(f))] for f in corners.tolist()]
        outward = mesh.points[corners].mean(axis=1) - cell_centres[owners]
        dots = np.einsum("ij,ij->i", facet_normals(mesh.points, corners), outward)
        if not np.all(dots > 0):
            raise ValueError(
                f"{g.name}: {int(np.sum(dots <= 0))} of {len(dots)} facets point into the mesh"
            )
        checked += len(dots)
    if checked == 0:
        raise ValueError("no facet groups to check")


def _lagrange_1d(t: np.ndarray, order: int) -> Tuple[np.ndarray, np.ndarray]:
    """Lagrange basis on [0, 1] and its derivative, shape (order + 1, k), indexed by grid
    offset (0, 1 = the midpoint for order 2, then the far end)."""
    if order == 1:
        return np.array([1 - t, t]), np.array([-np.ones_like(t), np.ones_like(t)])
    values = np.array([2 * (t - 0.5) * (t - 1), -4 * t * (t - 1), 2 * t * (t - 0.5)])
    derivatives = np.array([4 * t - 3, -8 * t + 4, 4 * t - 1])
    return values, derivatives


def _grid_gradients(cell_type: str, order: int, xi: np.ndarray) -> np.ndarray:
    """Gradients of the gmsh-ordered basis functions of a quadrilateral or hexahedron."""
    dim = xi.shape[1]
    basis = [_lagrange_1d(xi[:, d], order) for d in range(dim)]
    offsets = GRID_NODE_OFFSETS[(cell_type, order)]
    grads = np.zeros((len(xi), len(offsets), dim))
    for node, offset in enumerate(offsets):
        for d in range(dim):
            factor = np.ones(len(xi))
            for e in range(dim):
                values, derivatives = basis[e]
                factor = factor * (derivatives if e == d else values)[offset[e]]
            grads[:, node, d] = factor
    return grads


def _simplex_gradients(cell_type: str, order: int, xi: np.ndarray) -> np.ndarray:
    """Gradients of the gmsh-ordered P1 or P2 basis functions of a triangle or tetrahedron."""
    dim = xi.shape[1]
    lam = np.column_stack([1 - xi.sum(axis=1), xi])
    dlam = np.vstack([-np.ones(dim), np.eye(dim)])
    edges = SIMPLEX_EDGES[cell_type]
    grads = np.zeros((len(xi), dim + 1 + (len(edges) if order == 2 else 0), dim))
    for i in range(dim + 1):
        scale = (4 * lam[:, i] - 1) if order == 2 else np.ones(len(xi))
        grads[:, i] = scale[:, None] * dlam[i]
    if order == 2:
        for e, (a, b) in enumerate(edges):
            grads[:, dim + 1 + e] = 4 * (
                lam[:, b][:, None] * dlam[a] + lam[:, a][:, None] * dlam[b]
            )
    return grads


def jacobian_determinants(mesh: Mesh, points_per_axis: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """The determinant of the isoparametric map at the Gauss points of every cell.

    The rule is a tensor Gauss rule with ``points_per_axis`` points per axis, collapsed onto
    the unit triangle or tetrahedron (Duffy) for simplices. Quadrilaterals and triangles use
    the x and y coordinates only.

    Returns
    -------
    det : numpy.ndarray
        The determinants, shape ``(cells, q)``.
    weights : numpy.ndarray
        The weights, shape ``(q,)``, scaled so that ``(det * weights).sum()`` is the volume
        of the mesh (its area in 2D).
    """
    dim = TDIM[mesh.cell_type]
    g, w = np.polynomial.legendre.leggauss(points_per_axis)
    g, w = (g + 1) / 2, w / 2
    xi = np.array(list(itertools.product(g, repeat=dim)))
    weights = np.prod(np.array(list(itertools.product(w, repeat=dim))), axis=1)
    if mesh.cell_type in ("hexahedron", "quadrilateral"):
        grads = _grid_gradients(mesh.cell_type, mesh.order, xi)
    else:
        if dim == 3:
            a, b, c = xi.T
            weights = weights * (1 - a) ** 2 * (1 - b)
            xi = np.column_stack([a, b * (1 - a), c * (1 - a) * (1 - b)])
        else:
            a, b = xi.T
            weights = weights * (1 - a)
            xi = np.column_stack([a, b * (1 - a)])
        grads = _simplex_gradients(mesh.cell_type, mesh.order, xi)
    nodes = mesh.points[np.asarray(mesh.cells)][..., :dim]
    jacobians = np.einsum("cnx,qnd->cqxd", nodes, grads)
    return np.linalg.det(jacobians), weights
