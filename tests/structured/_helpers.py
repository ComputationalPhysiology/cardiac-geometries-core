"""Helpers shared by the tests of the structured meshes."""

from pathlib import Path

import numpy as np

from cardiac_geometries_core.structured.quality import FACET_CORNERS, check_facets_outward


def facet_keys(mesh, entities):
    """Sorted corner-node tuples of facets (corners are the first nodes of every entity)."""
    corners = FACET_CORNERS[mesh.cell_type]
    return {tuple(sorted(row[:corners])) for row in np.asarray(entities).tolist()}


def assert_facets_outward(mesh):
    """Every facet of every facet group points out of the cell it bounds."""
    check_facets_outward(mesh)


def gmsh_group_measures(path):
    """(dim, tag, name) -> total length/area/volume of the group (points: their number), read
    back with gmsh (linear simplices only; the corners are the first nodes of every element)."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.merge(Path(path).as_posix())
        groups = {}
        for dim, tag in gmsh.model.getPhysicalGroups():
            measure = 0.0
            for entity in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
                types, _, node_tags = gmsh.model.mesh.getElements(dim, entity)
                for element_type, nodes in zip(types, node_tags):
                    per = gmsh.model.mesh.getElementProperties(element_type)[3]
                    for conn in np.asarray(nodes).reshape(-1, per):
                        pts = np.array(
                            [gmsh.model.mesh.getNode(int(i))[0] for i in conn[: dim + 1]]
                        )
                        edges = pts[1:] - pts[0]
                        if dim == 0:
                            measure += 1
                        elif dim == 1:
                            measure += np.linalg.norm(edges[0])
                        elif dim == 3:
                            measure += abs(np.linalg.det(edges)) / 6
                        else:
                            measure += np.linalg.norm(np.cross(edges[0], edges[1])) / 2
            groups[(dim, tag, gmsh.model.getPhysicalName(dim, tag))] = measure
        return groups
    finally:
        gmsh.finalize()
