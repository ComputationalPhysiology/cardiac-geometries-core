"""Hexahedra to tetrahedra, quadrilaterals to triangles.

**Face diagonals.** Every quadrilateral (a face of a hexahedron, a quadrilateral facet, or
a 2D cell) is split along the diagonal through its smallest global node index. Two cells
sharing a face, and the facet group holding it, then pick the same diagonal, so the split
mesh is conforming without any communication between cells.

**Tetrahedra per hexahedron.** The six face diagonals of a hexahedron form one of 64
configurations. Following Dompierre, Labbé, Vallet and Camarero (1999), "How to subdivide
pyramids, prisms and hexahedra into tetrahedra" (8th International Meshing Roundtable),
a hexahedron is split into 5 or 6 tetrahedra with no new vertex. Rather than transcribe
their table, :func:`_triangulations` enumerates, once, every triangulation of the cube
whose vertices are its corners (there are 74), keyed by the face diagonals it uses. Each
hexahedron takes, among the splits matching its diagonals, the one with the largest
minimum corner scaled Jacobian on its actual corners. 46 configurations have such a
split, including all 42 that the smallest-index rule can produce (the tests check all
8! corner numberings), so on an undistorted hexahedron no Steiner point is ever needed.

**Steiner points.** A hexahedron whose configuration has no 5- or 6-tetrahedron split,
or whose every such split has an inverted tetrahedron (a strongly distorted hexahedron),
gets a Steiner point S and 12 tetrahedra: each face triangle (on the same diagonals)
joined to S. S is the hexahedron's centre node (node 26) at order 2, and the mean of its
8 corners at order 1, so no block map is needed and :class:`Mesh` keeps no parameters.
These tetrahedra are interior to the hexahedron, so the boundary is unaffected.

**Order 2.** Every edge of a tetrahedron is a hexahedron edge, a face diagonal or a body
diagonal, whose midpoint is the hexahedron's edge, face-centre or centre node. The edges
from a corner to a Steiner point are the exception: their midpoints are the straight
midpoints, added as new nodes.

New nodes are appended after the existing ones, so the original node numbering is kept.
Ridges (lines) and peaks (points) carry over unchanged; quadrilateral facets become two
triangles each, split along the same diagonal as the adjacent cell.
"""

from __future__ import annotations

import functools
import itertools
from typing import Dict, List, Set, Tuple

import numpy as np

from .mesh import GRID_NODE_OFFSETS, SIMPLEX_EDGES, Mesh, PhysicalGroup
from .quality import check_conforming, corner_scaled_jacobians, rows_in

#: A split of the cube: its tetrahedra as positively oriented tuples of corners.
Triangulation = Tuple[Tuple[int, ...], ...]

_CORNERS = np.array(GRID_NODE_OFFSETS[("hexahedron", 1)], dtype=np.int64)


def _face_corners() -> List[Tuple[int, int, int, int]]:
    """The corners of each face of the hexahedron (u0, u1, v0, v1, w0, w1), in cyclic order."""
    faces = []
    for axis in range(3):
        for side in (0, 1):
            on_face = [int(c) for c in np.flatnonzero(_CORNERS[:, axis] == side)]
            first = on_face[0]
            # Cyclic order: the two neighbours of ``first`` on the face, then its opposite.
            differ = [int(np.sum(_CORNERS[c] != _CORNERS[first])) for c in on_face]
            neighbours = [c for c, d in zip(on_face, differ) if d == 1]
            opposite = next(c for c, d in zip(on_face, differ) if d == 2)
            faces.append((first, neighbours[0], opposite, neighbours[1]))
    return faces


_FACES = _face_corners()


def _midpoint_table(cell_type: str) -> Dict[Tuple[int, int], int]:
    """(corner a, corner b) -> local index of the order-2 node at their midpoint."""
    corners = np.array(GRID_NODE_OFFSETS[(cell_type, 1)], dtype=np.int64)
    nodes = {o: i for i, o in enumerate(GRID_NODE_OFFSETS[(cell_type, 2)])}
    table = {}
    for a, b in itertools.combinations(range(len(corners)), 2):
        table[(a, b)] = table[(b, a)] = nodes[tuple(int(x) for x in corners[a] + corners[b])]
    return table


_POINTS = [tuple(int(x) for x in c) for c in _CORNERS]


def _orientation(
    a: Tuple[int, ...], b: Tuple[int, ...], c: Tuple[int, ...], d: Tuple[int, ...]
) -> int:
    """Six times the signed volume of the tetrahedron (a, b, c, d), exact on integers."""
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    w = [d[i] - a[i] for i in range(3)]
    return (
        u[0] * (v[1] * w[2] - v[2] * w[1])
        - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
    )


def _side(tri: Tuple[int, ...], vertex: int) -> int:
    """Sign of the orientation of (triangle, corner); vertex -1 is the cube's centre."""
    double = [tuple(2 * x for x in _POINTS[k]) for k in tri]
    point = (1, 1, 1) if vertex < 0 else tuple(2 * x for x in _POINTS[vertex])
    volume = _orientation(double[0], double[1], double[2], point)
    return (volume > 0) - (volume < 0)


def _on_boundary(tri: Tuple[int, ...]) -> bool:
    """Whether a triangle of corners lies in a face of the cube."""
    return any(len({_POINTS[k][axis] for k in tri}) == 1 for axis in range(3))


@functools.lru_cache(maxsize=None)
def _triangulations() -> Dict[int, Tuple[Triangulation, ...]]:
    """Every triangulation of the unit cube with vertices at its corners, by configuration.

    A configuration is a 6-bit number: bit ``f`` is set when face ``f`` is split along
    the diagonal through its corners 1 and 3 (in ``_FACES`` order) rather than 0 and 2.
    Configurations with no triangulation are missing from the result. (There are 74
    triangulations, in 46 configurations; every configuration the smallest-index rule
    can produce has one, see ``tests/structured/test_split.py``.)

    The search fills the cube from its boundary triangles. It takes the smallest triangle
    still missing a tetrahedron on its open side, and tries each corner there as the
    fourth vertex. A new face either closes an open triangle from the other side, or
    becomes open; a face on the cube's surface must be one of the given triangles. When
    nothing is open, the positively oriented tetrahedra form a chain whose boundary is
    the cube's surface, so they cover the cube exactly once: they are a triangulation.
    """
    result: Dict[int, Tuple[Triangulation, ...]] = {}
    for config in range(64):
        boundary: Dict[Tuple[int, ...], int] = {}
        for f, face in enumerate(_FACES):
            a, b = (face[1], face[3]) if config >> f & 1 else (face[0], face[2])
            for c in face:
                if c not in (a, b):
                    tri = tuple(sorted((a, b, c)))
                    boundary[tri] = _side(tri, -1)
        found: Set[Triangulation] = set()

        def search(open_: Dict[Tuple[int, ...], int], tets: Triangulation, volume: int) -> None:
            if not open_:
                found.add(tuple(sorted(tets)))
                return
            tri = min(open_)
            for v in range(8):
                if v in tri or _side(tri, v) != open_[tri]:
                    continue
                tet = tri + (v,)
                size = abs(_orientation(*(_POINTS[k] for k in tet)))
                if volume + size > 6:
                    continue
                after = dict(open_)
                valid = True
                for face in itertools.combinations(sorted(tet), 3):
                    opposite = next(k for k in tet if k not in face)
                    if face in after:
                        valid &= _side(face, opposite) == after.pop(face)
                    elif _on_boundary(face):
                        valid = False  # across the other diagonal of a cube face
                    else:
                        after[face] = -_side(face, opposite)
                if valid:
                    positive = tet if _side(tri, v) > 0 else (tri[1], tri[0], tri[2], v)
                    search(after, tets + (positive,), volume + size)

        search(boundary, (), 0)
        if found:
            result[config] = tuple(sorted(found, key=lambda t: (len(t), t)))
    return result


def _steiner_tetrahedra(config: int) -> Triangulation:
    """The 12 tetrahedra of a configuration around a Steiner point (written 8): each face
    triangle joined to it, positively oriented."""
    tets = []
    for f, face in enumerate(_FACES):
        k = config >> f & 1
        a, b, c, d = face[k:] + face[:k]  # split along (a, c)
        for tri in ((a, b, c), (a, c, d)):
            if _side(tri, -1) < 0:  # the centre must be on the positive side
                tri = (tri[1], tri[0], tri[2])
            tets.append(tri + (8,))
    return tuple(tets)


def _hexahedron_configs(cells: np.ndarray) -> np.ndarray:
    """The diagonal configuration (see :func:`_triangulations`) of each hexahedron."""
    config = np.zeros(len(cells), dtype=np.int64)
    for f, face in enumerate(_FACES):
        nodes = cells[:, list(face)]
        smallest = np.argmin(nodes, axis=1)
        config |= (smallest % 2 == 1).astype(np.int64) << f
    return config


def _split_quadrilaterals(quads: np.ndarray, order: int) -> np.ndarray:
    """Two triangles per quadrilateral (gmsh order, order 1 or 2), along the diagonal
    through the smallest node index; the triangles of quadrilateral ``q`` are rows
    ``2q`` and ``2q + 1``, and keep its orientation."""
    mid = _midpoint_table("quadrilateral") if order == 2 else {}
    out = np.empty((2 * len(quads), 3 if order == 1 else 6), dtype=np.int64)
    through_odd = np.argmin(quads[:, :4], axis=1) % 2 == 1
    for odd in (False, True):
        a, b, c, d = (1, 2, 3, 0) if odd else (0, 1, 2, 3)
        local = []
        for tri in ((a, b, c), (a, c, d)):
            nodes = list(tri)
            if order == 2:
                nodes += [mid[(tri[i], tri[j])] for i, j in SIMPLEX_EDGES["triangle"]]
            local.append(nodes)
        rows = np.flatnonzero(through_odd == odd)
        out[2 * rows] = quads[rows][:, local[0]]
        out[2 * rows + 1] = quads[rows][:, local[1]]
    return out


def _local_tetrahedra(tets: Triangulation, order: int) -> np.ndarray:
    """Local node indices of each tetrahedron, into the hexahedron's nodes extended by
    (order 1) the Steiner point as node 8, or (order 2) the midpoint of corner ``c`` and
    the Steiner point (node 26) as node ``27 + c``. ``tets`` writes the Steiner point 8."""
    mid = _midpoint_table("hexahedron") if order == 2 else {}
    steiner = 26 if order == 2 else 8
    rows = []
    for tet in tets:
        nodes = [steiner if v == 8 else v for v in tet]
        if order == 2:
            for i, j in SIMPLEX_EDGES["tetrahedron"]:
                a, b = tet[i], tet[j]
                if 8 in (a, b):
                    nodes.append(27 + (b if a == 8 else a))
                else:
                    nodes.append(mid[(a, b)])
        rows.append(nodes)
    return np.array(rows, dtype=np.int64)


def _min_jacobians(points: np.ndarray, nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """The minimum tetrahedron scaled Jacobian of each hexahedron, splitting it into
    ``tets`` (local indices into the rows of ``nodes``)."""
    jacobians = corner_scaled_jacobians(points, nodes[:, tets].reshape(-1, 4), "tetrahedron")
    return jacobians.reshape(len(nodes), -1).min(axis=1)


def _split_hexahedra(
    points: np.ndarray, cells: np.ndarray, order: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split hexahedra into tetrahedra.

    Returns ``(new_points, tets, owner)``: the points to append, the tetrahedra (global
    node indices, with new points numbered from ``len(points)``) and the hexahedron of
    each tetrahedron, sorted by hexahedron.
    """
    table = _triangulations()
    configs = _hexahedron_configs(cells)
    new_points: List[np.ndarray] = []
    n_points = len(points)
    tets: List[np.ndarray] = []
    owners: List[np.ndarray] = []

    def add(hexes: np.ndarray, nodes: np.ndarray, local: np.ndarray) -> None:
        tets.append(nodes[:, local].reshape(-1, local.shape[1]))
        owners.append(np.repeat(hexes, len(local)))

    for config in np.unique(configs).tolist():
        hexes = np.flatnonzero(configs == config)
        corners = cells[hexes, :8]
        candidates = table.get(config, ())
        best = np.zeros(len(hexes), dtype=np.int64)
        steiner = np.ones(len(hexes), dtype=bool)
        if candidates:
            quality = np.stack([_min_jacobians(points, corners, np.array(c)) for c in candidates])
            best = np.argmax(quality, axis=0)
            steiner = quality.max(axis=0) <= 0
        for k, candidate in enumerate(candidates):
            chosen = (best == k) & ~steiner
            if np.any(chosen):
                add(hexes[chosen], cells[hexes[chosen]], _local_tetrahedra(candidate, order))
        if not np.any(steiner):
            continue

        # A Steiner point in each remaining hexahedron (local numbering: _local_tetrahedra).
        hexes, corners = hexes[steiner], corners[steiner]
        start = n_points + sum(len(p) for p in new_points)
        if order == 1:
            new_points.append(points[corners].mean(axis=1))
            nodes = np.column_stack([corners, start + np.arange(len(hexes))])
        else:
            centre = points[cells[hexes, 26]]
            new_points.append((0.5 * (points[corners] + centre[:, None, :])).reshape(-1, 3))
            nodes = np.column_stack(
                [cells[hexes], start + np.arange(8 * len(hexes)).reshape(-1, 8)]
            )
        add(hexes, nodes, _local_tetrahedra(_steiner_tetrahedra(config), order))

    owner = np.concatenate(owners)
    by_hexahedron = np.argsort(owner, kind="stable")
    added = np.concatenate(new_points) if new_points else np.zeros((0, 3))
    return added, np.concatenate(tets)[by_hexahedron], owner[by_hexahedron]


def to_simplices(mesh: Mesh) -> Mesh:
    """Split a hexahedral mesh into tetrahedra, or a quadrilateral mesh into triangles.

    The order is kept. Facet groups are split along the same diagonals as the cells;
    the cell group holds the pieces of its cells; ridges and peaks are unchanged. The
    existing nodes keep their numbers, and new nodes (Steiner points, and at order 2 the
    midpoints of edges to them) come after them. See the module docstring for the method.

    Raises:
        ValueError: if ``mesh`` is not hexahedral or quadrilateral, or if the result is
            not conforming or has a tetrahedron with a non-positive scaled Jacobian
            (possible only for a badly distorted hexahedron).
    """
    if mesh.cell_type not in ("hexahedron", "quadrilateral"):
        raise ValueError(
            f"Can only split hexahedra and quadrilaterals, got {mesh.cell_type!r} cells"
        )
    cells = np.asarray(mesh.cells, dtype=np.int64)
    points = np.asarray(mesh.points, dtype=np.float64)
    if mesh.cell_type == "hexahedron":
        added, simplices, owner = _split_hexahedra(points, cells, mesh.order)
        points = np.vstack([points, added])
        cell_type = "tetrahedron"
    else:
        simplices = _split_quadrilaterals(cells, mesh.order)
        owner = np.repeat(np.arange(len(cells)), 2)
        cell_type = "triangle"

    groups = []
    for g in mesh.groups:
        entities = np.asarray(g.entities, dtype=np.int64)
        if g.dim == mesh.tdim:
            members = rows_in(np.sort(cells, axis=1), np.sort(entities, axis=1))
            entities = simplices[members[owner]]
        elif g.dim == 2 and mesh.tdim == 3:
            entities = _split_quadrilaterals(entities, mesh.order)
        groups.append(PhysicalGroup(name=g.name, dim=g.dim, tag=g.tag, entities=entities))

    result = Mesh(
        points=points,
        cells=simplices,
        cell_type=cell_type,  # type: ignore[arg-type]
        order=mesh.order,
        groups=tuple(groups),
    )
    check_conforming(result)
    jacobians = corner_scaled_jacobians(points, simplices, cell_type).min(axis=1)
    if not np.all(jacobians > 0):
        bad = int(np.argmin(jacobians))
        raise ValueError(
            f"Splitting gives an inverted {cell_type} (scaled Jacobian {jacobians[bad]:.3g}) "
            f"in cell {int(owner[bad])}: the {mesh.cell_type} is too distorted to split"
        )
    return result
