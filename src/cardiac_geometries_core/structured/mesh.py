"""Mesh container and the gmsh node orderings of higher-order cells.

Nothing in this module (or in the rest of the ``structured`` package) imports gmsh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

try:  # Python >= 3.8
    from typing import Literal
except ImportError:  # pragma: no cover
    from typing_extensions import Literal  # type: ignore[assignment]

CellType = Literal["hexahedron", "quadrilateral", "tetrahedron", "triangle"]

#: Topological dimension of each cell type.
TDIM: Dict[str, int] = {"hexahedron": 3, "tetrahedron": 3, "quadrilateral": 2, "triangle": 2}

#: Number of nodes of each entity type, per order.
NODES_PER_ENTITY: Dict[Tuple[str, int], int] = {
    ("point", 1): 1,
    ("point", 2): 1,
    ("line", 1): 2,
    ("line", 2): 3,
    ("triangle", 1): 3,
    ("triangle", 2): 6,
    ("quadrilateral", 1): 4,
    ("quadrilateral", 2): 9,
    ("tetrahedron", 1): 4,
    ("tetrahedron", 2): 10,
    ("hexahedron", 1): 8,
    ("hexahedron", 2): 27,
}

#: The gmsh element type number of each entity type, per order.
GMSH_ELEMENT_TYPE: Dict[Tuple[str, int], int] = {
    ("point", 1): 15,
    ("point", 2): 15,
    ("line", 1): 1,
    ("line", 2): 8,
    ("triangle", 1): 2,
    ("triangle", 2): 9,
    ("quadrilateral", 1): 3,
    ("quadrilateral", 2): 10,
    ("tetrahedron", 1): 4,
    ("tetrahedron", 2): 11,
    ("hexahedron", 1): 5,
    ("hexahedron", 2): 12,
}

#: Local grid index offsets of the nodes of a structured cell, in gmsh node order
#: (corners, then edges, then faces, then the centre). Add the offsets to the cell's
#: lowest grid index ``(i, j, k)`` (times the order) to find its nodes in a node grid.
#: Keyed by ``(cell_type, order)``; verified against ``gmsh.model.mesh.getElementProperties``.
GRID_NODE_OFFSETS: Dict[Tuple[str, int], Tuple[Tuple[int, ...], ...]] = {
    ("line", 1): ((0,), (1,)),
    ("line", 2): ((0,), (2,), (1,)),
    ("quadrilateral", 1): ((0, 0), (1, 0), (1, 1), (0, 1)),
    ("quadrilateral", 2): (
        (0, 0),
        (2, 0),
        (2, 2),
        (0, 2),
        (1, 0),
        (2, 1),
        (1, 2),
        (0, 1),
        (1, 1),
    ),
    ("hexahedron", 1): (
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ),
    ("hexahedron", 2): (
        (0, 0, 0),
        (2, 0, 0),
        (2, 2, 0),
        (0, 2, 0),
        (0, 0, 2),
        (2, 0, 2),
        (2, 2, 2),
        (0, 2, 2),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (2, 1, 0),
        (2, 0, 1),
        (1, 2, 0),
        (2, 2, 1),
        (0, 2, 1),
        (1, 0, 2),
        (0, 1, 2),
        (2, 1, 2),
        (1, 2, 2),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
        (2, 1, 1),
        (1, 2, 1),
        (1, 1, 2),
        (1, 1, 1),
    ),
}

#: The corner pairs whose midpoints are the edge nodes of a second-order simplex, in gmsh
#: order: node ``n_corners + e`` is the midpoint of ``SIMPLEX_EDGES[cell_type][e]``.
SIMPLEX_EDGES: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "triangle": ((0, 1), (1, 2), (2, 0)),
    "tetrahedron": ((0, 1), (1, 2), (2, 0), (3, 0), (3, 2), (3, 1)),
}


def entity_type(cell_type: str, dim: int) -> str:
    """Name of the entity type of a physical group of dimension ``dim`` in a mesh of ``cell_type``."""
    tdim = TDIM[cell_type]
    if dim == tdim:
        return cell_type
    if dim == 0:
        return "point"
    if dim == 1:
        return "line"
    if dim == 2 and tdim == 3:
        return "quadrilateral" if cell_type == "hexahedron" else "triangle"
    raise ValueError(f"No entities of dimension {dim} in a {cell_type} mesh")


@dataclass(frozen=True)
class PhysicalGroup:
    """A named set of mesh entities of one dimension, all carrying the same tag."""

    name: str
    dim: int  # 0 points, 1 lines, 2 surfaces, 3 volumes
    tag: int
    entities: np.ndarray  # (k, nodes per entity) int64, gmsh node order; dim 0: (k, 1)


@dataclass(frozen=True)
class Mesh:
    """A conforming mesh of one cell type with physical groups."""

    points: np.ndarray  # (n, 3) float64
    cells: np.ndarray  # (m, nodes per cell) int64, gmsh node order
    cell_type: CellType
    order: int  # 1 or 2
    groups: Tuple[PhysicalGroup, ...]  # one group of dim == tdim covers all cells

    @property
    def tdim(self) -> int:
        return TDIM[self.cell_type]

    def group(self, name: str) -> PhysicalGroup:
        for g in self.groups:
            if g.name == name:
                return g
        raise KeyError(f"No physical group {name!r}; available: {[g.name for g in self.groups]}")
