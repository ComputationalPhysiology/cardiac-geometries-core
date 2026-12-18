"""Blocks: parametric maps of the unit square or cube, merged into one conforming mesh."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .mesh import GRID_NODE_OFFSETS, Mesh, PhysicalGroup
from .quality import N_CORNERS, check_conforming, corner_scaled_jacobians, rows_in

#: Nodes are merged when closer than this times the bounding-box diagonal.
MERGE_TOLERANCE = 1e-9

_CELL_TYPE = {3: "hexahedron", 2: "quadrilateral"}
_FACET_TYPE = {3: "quadrilateral", 2: "line"}
_AXES = "uvw"

#: The block faces whose grid facets (see :func:`_grid_entities`) point into a positively
#: oriented block: a face grid of the axes (a, b) has the normal a x b, which is -u on u0,
#: +v on v1 and +w on w0. In 2D the same faces (u0, v1) run clockwise.
_INWARD_FACES = ("u0", "v1", "w0")
#: The node permutation that reverses a facet, per (facet type, order): quadrilateral
#: corners 0 1 2 3 -> 0 3 2 1 (edge nodes 4 5 6 7 -> 7 6 5 4, the centre 8 stays); lines
#: swap their ends (the midpoint, node 2, stays).
_REVERSED = {
    ("quadrilateral", 1): [0, 3, 2, 1],
    ("quadrilateral", 2): [0, 3, 2, 1, 7, 6, 5, 4, 8],
    ("line", 1): [1, 0],
    ("line", 2): [1, 0, 2],
}


@dataclass(frozen=True)
class Block:
    """A structured grid of cells: a parametric map of the unit square (2D) or cube (3D).

    ``map`` takes ``tdim`` arrays of parameters in [0, 1], all of the same shape, and
    returns the points, shape ``(..., 3)``. ``n`` is the number of cells per parameter
    direction. ``faces`` names the marker of each boundary face of the block
    (``"u0"``, ``"u1"``, ``"v0"``, ``"v1"``, and in 3D ``"w0"``, ``"w1"``; ``"u0"`` is
    the face ``u == 0``). A face not listed is interior: it must coincide with a face of
    another block (or with another face of the same block).
    """

    map: Callable[..., np.ndarray]
    n: Tuple[int, ...]
    faces: Mapping[str, str]


def cells_along(length: float, size: float, minimum: int = 1, even: bool = False) -> int:
    """Number of cells of about ``size`` along ``length``: ``max(minimum, ceil(length / size))``,
    rounded up to an even number if ``even``.

    A quotient within 1e-9 (relative) above an integer counts as that integer, so round-off
    in ``length / size`` does not add a cell.
    """
    if not (math.isfinite(length) and math.isfinite(size)):
        raise ValueError(f"The length and size must be finite, got length={length}, size={size}")
    if not size > 0:
        raise ValueError(f"The cell size must be positive, got size={size}")
    if not length >= 0:
        raise ValueError(f"The length must be non-negative, got length={length}")
    quotient = length / size
    count = max(minimum, math.ceil(quotient - 1e-9 * max(quotient, 1.0)))
    if even and count % 2 == 1:
        count += 1
    return count


def merge_points(points: np.ndarray, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    """Merge points closer than ``tol``. Returns ``(unique, inverse)`` with
    ``unique[inverse] ~ points``.

    Points whose coordinates all differ by less than ``tol`` are merged; points with a
    coordinate differing by ``2 * tol`` or more are not merged (unless chained through
    others). Each cluster is represented by its first point, and the clusters are numbered
    in order of their first point, so the result is deterministic.

    The coordinates are quantised to cells of ``2 * tol`` with each axis's grid shifted by 0
    or half a cell: two points within ``tol`` per coordinate share a cell in at least one
    of the 8 shifted grids, wherever they fall. Clusters are joined across the grids by
    propagating the minimum point index.
    """
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    if n == 0:
        return points.reshape(0, 3), np.zeros(0, dtype=np.int64)
    scaled = points / (2.0 * tol)
    groupings = []
    for shift in itertools.product((0.0, 0.5), repeat=points.shape[1]):
        keys = np.floor(scaled + np.array(shift)).astype(np.int64)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        groupings.append(inverse.reshape(-1))

    labels = np.arange(n)
    while True:
        previous = labels
        for inverse in groupings:
            smallest = np.full(inverse.max() + 1, n)
            np.minimum.at(smallest, inverse, labels)
            labels = smallest[inverse]
        labels = labels[labels]
        if np.array_equal(labels, previous):
            break

    representatives, inverse = np.unique(labels, return_inverse=True)
    return points[representatives], inverse.reshape(-1).astype(np.int64)


def _grid_entities(ids: np.ndarray, kind: str, order: int) -> np.ndarray:
    """The entities of a structured node grid ``ids`` (``order * n + 1`` nodes per
    direction), in gmsh node order, shape (entities, nodes per entity)."""
    offsets = np.array(GRID_NODE_OFFSETS[(kind, order)])
    n = [(s - 1) // order for s in ids.shape]
    base = order * np.indices(n).reshape(len(n), -1).T
    return np.stack([ids[tuple((base + off).T)] for off in offsets], axis=1).astype(np.int64)


def _evaluate(block: Block, order: int, index: int) -> Tuple[np.ndarray, Dict[str, str]]:
    """The node grid of ``block``, positively oriented, and its face names (swapped to
    follow a flip)."""
    tdim = len(block.n)
    params = np.meshgrid(*(np.linspace(0.0, 1.0, order * k + 1) for k in block.n), indexing="ij")
    grid = np.asarray(block.map(*params), dtype=np.float64)
    expected = tuple(order * k + 1 for k in block.n) + (3,)
    if grid.shape != expected:
        raise ValueError(
            f"The map of block {index} returned shape {grid.shape}, expected {expected}"
        )

    faces = dict(block.faces)
    ids = np.arange(int(np.prod(expected[:-1]))).reshape(expected[:-1])
    corners = _grid_entities(ids, _CELL_TYPE[tdim], order)[:, : N_CORNERS[_CELL_TYPE[tdim]]]
    jacobians = corner_scaled_jacobians(grid.reshape(-1, 3), corners, _CELL_TYPE[tdim])
    if np.all(jacobians < 0):
        grid = np.flip(grid, axis=tdim - 1)
        last = _AXES[tdim - 1]
        swap = {f"{last}0": f"{last}1", f"{last}1": f"{last}0"}
        faces = {swap.get(face, face): name for face, name in faces.items()}
    elif not np.all(jacobians > 0):
        raise ValueError(
            f"Block {index} has inverted or degenerate cells (minimum scaled Jacobian "
            f"{jacobians.min():.3g}, maximum {jacobians.max():.3g}): its map folds over"
        )
    return grid, faces


def _validate(
    blocks: Sequence[Block],
    order: int,
    markers: Mapping[str, Tuple[int, int]],
    ridges: Mapping[str, Tuple[str, str]],
    peaks: Mapping[str, Sequence[float]],
) -> int:
    """Check the arguments of :func:`assemble`; return the topological dimension."""
    if order not in (1, 2):
        raise ValueError(f"The order must be 1 or 2, got order={order}")
    if len(blocks) == 0:
        raise ValueError("Need at least one block")
    tdims = {len(b.n) for b in blocks}
    if len(tdims) != 1 or not tdims <= {2, 3}:
        raise ValueError(
            f"All blocks need the same number (2 or 3) of directions, got {sorted(tdims)}"
        )
    tdim = tdims.pop()

    def check_marker(name: str, dim: int, what: str) -> None:
        if name not in markers:
            raise ValueError(f"The {what} marker {name!r} is not in markers")
        if markers[name][0] != dim:
            raise ValueError(
                f"The {what} marker {name!r} needs dimension {dim}, got {markers[name][0]}"
            )

    cell_groups = [name for name, (dim, _) in markers.items() if dim == tdim]
    if len(cell_groups) != 1:
        raise ValueError(f"markers needs exactly one entry of dimension {tdim}, got {cell_groups}")
    valid_faces = {f"{axis}{side}" for axis in _AXES[:tdim] for side in "01"}
    for i, block in enumerate(blocks):
        if not all(isinstance(k, (int, np.integer)) and not isinstance(k, bool) for k in block.n):
            raise ValueError(f"Block {i} needs integer cell counts, got n={tuple(block.n)}")
        if any(k < 1 for k in block.n):
            raise ValueError(
                f"Block {i} needs at least one cell per direction, got n={tuple(block.n)}"
            )
        for face, name in block.faces.items():
            if face not in valid_faces:
                raise ValueError(
                    f"Block {i} has an unknown face {face!r}; allowed: {sorted(valid_faces)}"
                )
            check_marker(name, tdim - 1, "facet")
    for name, between in ridges.items():
        check_marker(name, tdim - 2, "ridge")
        if len(between) != 2 or between[0] == between[1]:
            raise ValueError(
                f"The ridge {name!r} needs two different facet markers, got {tuple(between)}"
            )
        for facet_name in between:
            check_marker(facet_name, tdim - 1, f"facet (of ridge {name!r})")
    for name, coordinates in peaks.items():
        check_marker(name, 0, "peak")
        if np.shape(coordinates) != (3,):
            raise ValueError(f"The peak {name!r} needs 3 coordinates, got {coordinates}")
    return tdim


def _ridge(facets_a: np.ndarray, facets_b: np.ndarray, tdim: int, order: int) -> np.ndarray:
    """The edges (3D) or nodes (2D) shared by a facet of ``facets_a`` and one of ``facets_b``."""
    if len(facets_a) == 0 or len(facets_b) == 0:
        return np.zeros((0, 1 if tdim == 2 else order + 1), dtype=np.int64)
    if tdim == 2:
        return np.intersect1d(facets_a[:, :2], facets_b[:, :2]).reshape(-1, 1)

    def edges(quads: np.ndarray) -> np.ndarray:
        lines = [quads[:, [k, (k + 1) % 4]] for k in range(4)]
        if order == 2:
            lines = [np.column_stack([line, quads[:, 4 + k]]) for k, line in enumerate(lines)]
        return np.concatenate(lines).reshape(-1, order + 1)

    lines_a, lines_b = edges(facets_a), edges(facets_b)
    keys_a = np.sort(lines_a[:, :2], axis=1)
    shared = rows_in(keys_a, np.sort(lines_b[:, :2], axis=1))
    _, first = np.unique(keys_a[shared], axis=0, return_index=True)
    return lines_a[shared][first]


def assemble(
    blocks: Sequence[Block],
    order: int,
    markers: Mapping[str, Tuple[int, int]],
    ridges: Optional[Mapping[str, Tuple[str, str]]] = None,
    peaks: Optional[Mapping[str, Sequence[float]]] = None,
) -> Mesh:
    """Merge ``blocks`` into one conforming hexahedral (3D) or quadrilateral (2D) mesh.

    Args:
        blocks: The blocks, all of the same dimension.
        order: 1 or 2. Each block's map is evaluated at ``order * n + 1`` parameter
            values per direction, so second-order nodes come from the map.
        markers: name -> (dim, tag). Exactly one entry has the blocks' dimension; that
            group holds all cells. Facet groups come from the blocks' ``faces``.
        ridges: name -> the two facet markers it lies between: the edges (2D: nodes)
            shared by a facet of each.
        peaks: name -> the exact coordinates of a node: that single node.

    Nodes closer than ``1e-9`` times the bounding-box diagonal are merged. A left-handed
    block is flipped in its last direction (w, or v in 2D), and its face names follow.
    Boundary facets point out of the mesh, as in gmsh: the right-hand normal of a
    quadrilateral points out of its cell, and a line runs with the cell on its left
    (counter-clockwise around the domain), its outward normal on the right.
    Groups with no entities are left out; the rest are sorted by (dim, tag).

    Raises:
        ValueError: on bad arguments, a block whose map folds over, a peak with no node,
            or a non-conforming result (see
            :func:`~cardiac_geometries_core.structured.quality.check_conforming`).
    """
    ridges = {} if ridges is None else ridges
    peaks = {} if peaks is None else peaks
    tdim = _validate(blocks, order, markers, ridges, peaks)

    grids: List[np.ndarray] = []
    block_faces: List[Dict[str, str]] = []
    for i, block in enumerate(blocks):
        grid, faces = _evaluate(block, order, i)
        grids.append(grid)
        block_faces.append(faces)

    all_points = np.concatenate([g.reshape(-1, 3) for g in grids])
    diagonal = float(np.linalg.norm(all_points.max(axis=0) - all_points.min(axis=0)))
    if diagonal == 0:
        raise ValueError("All block points coincide")
    tol = MERGE_TOLERANCE * diagonal
    points, inverse = merge_points(all_points, tol)

    entities: Dict[str, List[np.ndarray]] = {name: [] for name in markers}
    cell_name = next(name for name, (dim, _) in markers.items() if dim == tdim)
    start = 0
    for grid, faces in zip(grids, block_faces):
        shape = grid.shape[:-1]
        size = int(np.prod(shape))
        ids = inverse[start : start + size].reshape(shape)
        start += size
        entities[cell_name].append(_grid_entities(ids, _CELL_TYPE[tdim], order))
        for face, name in faces.items():
            axis = _AXES.index(face[0])
            face_ids = np.take(ids, 0 if face[1] == "0" else -1, axis=axis)
            facets = _grid_entities(face_ids, _FACET_TYPE[tdim], order)
            if face in _INWARD_FACES:
                facets = facets[:, _REVERSED[(_FACET_TYPE[tdim], order)]]
            entities[name].append(facets)

    def stacked(name: str) -> np.ndarray:
        return (
            np.concatenate(entities[name]) if entities[name] else np.zeros((0, 1), dtype=np.int64)
        )

    for name, (a, b) in ridges.items():
        ridge = _ridge(stacked(a), stacked(b), tdim, order)
        if len(ridge) == 0:
            raise ValueError(f"The ridge {name!r} between {a!r} and {b!r} has no entities")
        entities[name].append(ridge)
    for name, coordinates in peaks.items():
        distance = np.linalg.norm(points - np.asarray(coordinates, dtype=np.float64), axis=1)
        nodes = np.flatnonzero(distance < tol)
        if len(nodes) != 1:
            raise ValueError(
                f"The peak {name!r} at {tuple(coordinates)} matches {len(nodes)} nodes, need 1"
            )
        entities[name].append(nodes.reshape(1, 1))

    groups = [
        PhysicalGroup(name=name, dim=dim, tag=tag, entities=stacked(name).astype(np.int64))
        for name, (dim, tag) in markers.items()
        if entities[name] and len(stacked(name)) > 0
    ]
    groups.sort(key=lambda g: (g.dim, g.tag))
    mesh = Mesh(
        points=points,
        cells=stacked(cell_name),
        cell_type=_CELL_TYPE[tdim],  # type: ignore[arg-type]
        order=order,
        groups=tuple(groups),
    )
    check_conforming(mesh)
    return mesh
