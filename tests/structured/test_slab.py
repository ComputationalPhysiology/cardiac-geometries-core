import importlib.util
from pathlib import Path

import numpy as np
import pytest

import cardiac_geometries_core as cgc
from cardiac_geometries_core import structured
from cardiac_geometries_core.structured.quality import (
    boundary_facets,
    check_conforming,
    scaled_jacobians,
)

SLAB_MARKERS = {
    "X0": (2, 1),
    "X1": (2, 2),
    "Y0": (2, 3),
    "Y1": (2, 4),
    "Z0": (2, 5),
    "Z1": (2, 6),
    "Myocardium": (3, 7),
}
# face name -> (axis, side)
PLANES = {"X0": (0, 0), "X1": (0, 1), "Y0": (1, 0), "Y1": (1, 1), "Z0": (2, 0), "Z1": (2, 1)}
SIZE = (20.0, 7.0, 3.0)


def facet_keys(mesh, entities):
    """Sorted corner-node tuples of facets (corners are the first nodes of every entity)."""
    corners = 4 if mesh.cell_type == "hexahedron" else 3
    return {tuple(sorted(row[:corners])) for row in entities.tolist()}


@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("order", [1, 2])
def test_slab_numpy(cell_type, order):
    mesh = structured.slab(cell_type=cell_type, order=order)
    assert mesh.cell_type == cell_type
    assert mesh.order == order
    check_conforming(mesh)
    minimum = scaled_jacobians(mesh).min()
    assert minimum > (0.99 if cell_type == "hexahedron" else 0.4)

    assert {g.name: (g.dim, g.tag) for g in mesh.groups} == SLAB_MARKERS

    facets = [g for g in mesh.groups if g.dim == 2]
    union = set()
    for g in facets:
        keys = facet_keys(mesh, g.entities)
        assert not keys & union  # each facet carries one tag
        union |= keys
        axis, side = PLANES[g.name]
        assert np.abs(mesh.points[np.unique(g.entities)][:, axis] - side * SIZE[axis]).max() < 1e-14
    assert union == facet_keys(mesh, boundary_facets(mesh))


def gmsh_group_measures(path):
    """(dim, tag, name) -> total length/area/volume of the group, read back with gmsh
    (linear simplices only; the corners are the first nodes of every element)."""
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
                        if dim == 3:
                            measure += abs(np.linalg.det(edges)) / 6
                        else:
                            measure += np.linalg.norm(np.cross(edges[0], edges[1])) / 2
            groups[(dim, tag, gmsh.model.getPhysicalName(dim, tag))] = measure
        return groups
    finally:
        gmsh.finalize()


@pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="needs gmsh")
def test_slab_matches_gmsh(tmp_path):
    numpy_groups = gmsh_group_measures(cgc.slab(mesh_name=tmp_path / "numpy.msh"))
    gmsh_groups = gmsh_group_measures(cgc.slab(mesh_name=tmp_path / "gmsh.msh", mesher="gmsh"))
    assert numpy_groups.keys() == gmsh_groups.keys()
    assert set(numpy_groups) == {(d, t, n) for n, (d, t) in SLAB_MARKERS.items()}
    for key, value in numpy_groups.items():
        assert value == pytest.approx(gmsh_groups[key], rel=1e-10)


def test_slab_coarse():
    mesh = structured.slab(dx=100, cell_type="hexahedron")
    assert len(mesh.cells) == 1
    check_conforming(mesh)


@pytest.mark.parametrize(
    "kwargs, allowed",
    [
        ({"cell_type": "prism"}, ["tetrahedron", "hexahedron"]),
        ({"cell_type": "quadrilateral"}, ["tetrahedron", "hexahedron"]),
        ({"mesher": "netgen"}, ["numpy", "gmsh"]),
        ({"cell_type": "hexahedron", "mesher": "gmsh"}, ["numpy"]),
        ({"order": 3}, ["1 or 2", "gmsh"]),
        ({"order": 0}, ["1 or 2", "gmsh"]),
    ],
)
def test_bad_arguments(kwargs, allowed, tmp_path):
    with pytest.raises(ValueError) as e:
        cgc.slab(mesh_name=tmp_path / "bad.msh", **kwargs)
    for name in allowed:
        assert name in str(e.value)


def test_slab_temporary_name():
    path = cgc.slab()
    try:
        assert path.suffix == ".msh" and path.is_file()
        text = path.read_text()
        assert "$MeshFormat" in text and "$EndElements" in text
    finally:
        path.unlink()


def test_resolve_mesher():
    from cardiac_geometries_core.utils import resolve_mesher

    assert resolve_mesher("hexahedron", None, "numpy", 3) == ("hexahedron", "numpy")
    assert resolve_mesher("tetrahedron", None, "gmsh", 3) == ("tetrahedron", "gmsh")
    assert resolve_mesher("tetrahedron", "numpy", "gmsh", 2) == ("triangle", "numpy")
    assert resolve_mesher("hexahedron", None, "numpy", 2) == ("quadrilateral", "numpy")
    assert resolve_mesher("quadrilateral", None, "numpy", 2) == ("quadrilateral", "numpy")
    with pytest.raises(ValueError, match="numpy"):
        resolve_mesher("quadrilateral", "gmsh", "numpy", 2)
