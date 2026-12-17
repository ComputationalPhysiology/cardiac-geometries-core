"""The slab: one block."""

from __future__ import annotations

import numpy as np

from .blocks import Block, cells_along
from .build import build_mesh
from .mesh import Mesh

MARKERS = {
    "X0": (2, 1),
    "X1": (2, 2),
    "Y0": (2, 3),
    "Y1": (2, 4),
    "Z0": (2, 5),
    "Z1": (2, 6),
    "Myocardium": (3, 7),
}


def slab(
    lx: float = 20.0,
    ly: float = 7.0,
    lz: float = 3.0,
    dx: float = 1.0,
    cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh:
    """The box from the origin to (``lx``, ``ly``, ``lz``), with about ``dx`` sized cells.

    Each direction has ``cells_along(length, dx)`` cells. ``cell_type`` is "tetrahedron" or
    "hexahedron" (the tetrahedra split the hexahedra).
    """
    n = tuple(cells_along(length, dx) for length in (lx, ly, lz))
    size = np.array([lx, ly, lz], dtype=float)

    def box(u, v, w):
        return size * np.stack([u, v, w], axis=-1)

    faces = dict(u0="X0", u1="X1", v0="Y0", v1="Y1", w0="Z0", w1="Z1")
    return build_mesh([Block(box, n, faces)], cell_type, order, MARKERS)
