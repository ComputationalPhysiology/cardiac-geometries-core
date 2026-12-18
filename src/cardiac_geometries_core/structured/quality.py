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
