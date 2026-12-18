import importlib.util

import numpy as np
import pytest
from _helpers import assert_facets_outward, facet_keys, gmsh_group_measures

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
    assert_facets_outward(mesh)


@pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="needs gmsh")
def test_slab_matches_gmsh(tmp_path):
    numpy_groups = gmsh_group_measures(cgc.slab(mesh_name=tmp_path / "numpy.msh"))
    gmsh_groups = gmsh_group_measures(
        cgc.slab(mesh_name=tmp_path / "gmsh.msh", mesh_backend="gmsh")
    )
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
        ({"mesh_backend": "netgen"}, ["numpy", "gmsh"]),
        ({"cell_type": "hexahedron", "mesh_backend": "gmsh"}, ["numpy"]),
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


def test_resolve_mesh_backend(monkeypatch):
    from cardiac_geometries_core import utils
    from cardiac_geometries_core.utils import resolve_mesh_backend

    # this checks the arguments only; test_optional_gmsh.py checks a missing gmsh
    monkeypatch.setattr(utils, "require_gmsh", lambda numpy_alternative=False: None)

    assert resolve_mesh_backend("hexahedron", None, "numpy", 3) == ("hexahedron", "numpy")
    assert resolve_mesh_backend("tetrahedron", None, "gmsh", 3) == ("tetrahedron", "gmsh")
    assert resolve_mesh_backend("tetrahedron", "numpy", "gmsh", 2) == ("triangle", "numpy")
    assert resolve_mesh_backend("hexahedron", None, "numpy", 2) == ("quadrilateral", "numpy")
    assert resolve_mesh_backend("quadrilateral", None, "numpy", 2) == ("quadrilateral", "numpy")
    # hexahedra (quadrilaterals) pick numpy whatever the generator's default backend
    assert resolve_mesh_backend("hexahedron", None, "gmsh", 3) == ("hexahedron", "numpy")
    assert resolve_mesh_backend("quadrilateral", None, "gmsh", 2) == ("quadrilateral", "numpy")
    assert resolve_mesh_backend("hexahedron", None, "gmsh", 2) == ("quadrilateral", "numpy")
    with pytest.raises(ValueError, match="numpy"):
        resolve_mesh_backend("hexahedron", "gmsh", "gmsh", 3)
    with pytest.raises(ValueError, match="numpy"):
        resolve_mesh_backend("quadrilateral", "gmsh", "numpy", 2)


@pytest.mark.parametrize("cell_type", ["triangle", "quadrilateral"])
def test_slab_rejects_2d_cell_types(cell_type):
    with pytest.raises(ValueError, match="3D"):
        structured.slab(cell_type=cell_type)
