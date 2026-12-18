"""The step every structured shape ends with: blocks to a mesh of the requested cell type."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

from .blocks import Block, assemble
from .mesh import TDIM, Mesh
from .split import to_simplices


def build_mesh(
    blocks: Sequence[Block],
    cell_type: str,
    order: int,
    markers: Mapping[str, Tuple[int, int]],
    ridges: Optional[Mapping[str, Tuple[str, str]]] = None,
    peaks: Optional[Mapping[str, Sequence[float]]] = None,
) -> Mesh:
    """Assemble ``blocks`` (see :func:`~.blocks.assemble`) and, for ``cell_type`` "tetrahedron"
    (2D: "triangle"), split the hexahedra (quadrilaterals) into simplices.

    Every shape function calls this with the cell type that ``utils.resolve_mesh_backend`` returned.
    """
    if cell_type not in TDIM:
        raise ValueError(f"Unknown cell type {cell_type!r}")
    if TDIM[cell_type] != len(blocks[0].n):
        raise ValueError(
            f"Cell type {cell_type!r} is {TDIM[cell_type]}D but the shape is "
            f"{len(blocks[0].n)}D: use {'a 3D' if len(blocks[0].n) == 3 else 'a 2D'} cell type"
        )
    mesh = assemble(blocks, order, markers, ridges=ridges, peaks=peaks)
    if cell_type in ("tetrahedron", "triangle"):
        mesh = to_simplices(mesh)
    return mesh
