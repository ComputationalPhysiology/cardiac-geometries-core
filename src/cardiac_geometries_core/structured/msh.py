"""MSH 2.2 ASCII writer (no gmsh needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

from .mesh import GMSH_ELEMENT_TYPE, NODES_PER_ENTITY, Mesh, entity_type


def write_msh(mesh: Mesh, path: Union[str, Path]) -> Path:
    """Write ``mesh`` as a MSH 2.2 ASCII file and return the path.

    Elements of lower dimension come first, then the cells. Each element carries the
    tags (physical tag, elementary tag = physical tag). Empty groups are not written.
    """
    path = Path(path)
    groups = sorted((g for g in mesh.groups if len(g.entities) > 0), key=lambda g: g.dim)

    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]

    lines.append("$PhysicalNames")
    lines.append(str(len(groups)))
    for g in groups:
        lines.append(f'{g.dim} {g.tag} "{g.name}"')
    lines.append("$EndPhysicalNames")

    lines.append("$Nodes")
    lines.append(str(len(mesh.points)))
    for i, p in enumerate(np.asarray(mesh.points, dtype=np.float64).tolist(), start=1):
        lines.append(f"{i} {p[0]!r} {p[1]!r} {p[2]!r}")
    lines.append("$EndNodes")

    n_elements = sum(len(g.entities) for g in groups)
    lines.append("$Elements")
    lines.append(str(n_elements))
    element_id = 1
    for g in groups:
        kind = entity_type(mesh.cell_type, g.dim)
        expected = NODES_PER_ENTITY[(kind, mesh.order)]
        entities = np.asarray(g.entities, dtype=np.int64)
        if entities.ndim != 2 or entities.shape[1] != expected:
            raise ValueError(
                f"Group {g.name!r} needs {expected} nodes per {kind} at order {mesh.order}, "
                f"got shape {entities.shape}"
            )
        gmsh_type = GMSH_ELEMENT_TYPE[(kind, mesh.order)]
        for entity in entities + 1:
            nodes = " ".join(map(str, entity))
            lines.append(f"{element_id} {gmsh_type} 2 {g.tag} {g.tag} {nodes}")
            element_id += 1
    lines.append("$EndElements")

    path.write_text("\n".join(lines) + "\n")
    return path
