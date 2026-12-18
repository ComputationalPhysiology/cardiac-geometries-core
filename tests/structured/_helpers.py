"""Helpers shared by the tests of the structured meshes."""

from pathlib import Path

import numpy as np

from cardiac_geometries_core.structured.quality import FACET_CORNERS, N_CORNERS, facet_nodes


def facet_keys(mesh, entities):
    """Sorted corner-node tuples of facets (corners are the first nodes of every entity)."""
    corners = FACET_CORNERS[mesh.cell_type]
    return {tuple(sorted(row[:corners])) for row in np.asarray(entities).tolist()}


def facet_normals(points, corners):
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


def assert_facets_outward(mesh):
    """Every facet of every facet group points out of the cell it bounds: its normal
    (:func:`facet_normals`) has a positive dot product with the facet's corner centroid
    minus its cell's corner centroid."""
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
        assert np.all(dots > 0), f"{g.name}: {np.sum(dots <= 0)} of {len(dots)} facets point in"
        checked += len(dots)
    assert checked > 0, "no facet groups to check"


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
