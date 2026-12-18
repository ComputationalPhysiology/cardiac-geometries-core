"""The 2D LV section: the numpy backend (one block in depth and angle, triangles or
quadrilaterals), and its agreement with the gmsh backend."""

import importlib.util
import math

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

needs_gmsh = pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="needs gmsh")

LV_2D_MARKERS = {
    "ENDOPT": (0, 1),
    "EPIPT": (0, 2),
    "APEX": (1, 3),
    "MYOCARDIUM": (2, 4),
    "ENDO": (1, 5),
    "EPI": (1, 6),
    "BASE": (1, 7),
    "ENDORING": (0, 8),
    "EPIRING": (0, 9),
}
DEFAULTS = {
    "r_short_endo": 7.0,
    "r_short_epi": 10.0,
    "r_long_endo": 17.0,
    "r_long_epi": 20.0,
    "mu_apex_endo": -math.pi,
    "mu_base_endo": -math.acos(5 / 17),
    "mu_apex_epi": -math.pi,
    "mu_base_epi": -math.acos(5 / 20),
}
# The plan's target of 0.2 holds (measured minima: triangles 0.40, quadrilaterals 0.66) except
# for the one or two cells of a size larger than the shape, a cell as long as the section.
MIN_SJ = 0.2
SHAPES = {
    "default": {},
    "fine": {"psize_ref": 1.0},
    "coarse": {"psize_ref": 100.0},
    "off_axis": {"mu_apex_endo": -2.8, "mu_apex_epi": -2.9},
    "mixed_apex": {"mu_apex_endo": -math.pi, "mu_apex_epi": -2.9},
    "flat_base": {  # the apex at +x, the section at y >= 0
        "mu_apex_endo": 0.0,
        "mu_apex_epi": 0.0,
        "mu_base_endo": math.acos(-5 / 17),
        "mu_base_epi": math.acos(-5 / 20),
    },
}


def args_of(kwargs):
    return {**DEFAULTS, **kwargs}


def ellipse_residual(points, r_long, r_short):
    return (points[:, 0] / r_long) ** 2 + (points[:, 1] / r_short) ** 2 - 1


def analytic_area(args):
    """The area of the section: the shoelace formula on the closed boundary, the epicardial
    arc from the apex to the base, the base line, the endocardial arc back, the apex line."""
    mu = np.linspace(0, 1, 20001)

    def arc(layer):
        m = args[f"mu_apex_{layer}"] + mu * (args[f"mu_base_{layer}"] - args[f"mu_apex_{layer}"])
        return np.stack(
            [args[f"r_long_{layer}"] * np.cos(m), args[f"r_short_{layer}"] * np.sin(m)], axis=1
        )

    loop = np.vstack([arc("epi"), arc("endo")[::-1]])
    x, y = loop[:, 0], loop[:, 1]
    return abs(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def gradients(cell_type, xi):
    """The gradients of the second-order shape functions (gmsh node order) at the points
    ``xi`` (n, 2): shape (n, nodes, 2)."""
    x, y = xi.T
    if cell_type == "triangle":
        l0 = 1 - x - y
        # corners 0 1 2, edges 01 12 20
        dl = {0: (-1, -1), 1: (1, 0), 2: (0, 1)}
        lam = {0: l0, 1: x, 2: y}
        out = []
        for i in range(3):
            out.append([(4 * lam[i] - 1) * dl[i][k] for k in range(2)])
        for i, j in ((0, 1), (1, 2), (2, 0)):
            out.append([4 * (lam[i] * dl[j][k] + lam[j] * dl[i][k]) for k in range(2)])
        return np.array(out).transpose(2, 0, 1)

    def line(t):  # the three 1D functions on [0, 1] at 0, 1 and the midpoint
        values = np.stack([(1 - t) * (1 - 2 * t), t * (2 * t - 1), 4 * t * (1 - t)])
        derivatives = np.stack([4 * t - 3, 4 * t - 1, 4 - 8 * t])
        return values, derivatives

    fx, dx = line(x)
    fy, dy = line(y)
    # corners (0,0) (1,0) (1,1) (0,1); edges 01 12 23 30; centre; 1D index 0 -> 0, 1 -> 1, 2 -> mid
    nodes = [(0, 0), (1, 0), (1, 1), (0, 1), (2, 0), (1, 2), (2, 1), (0, 2), (2, 2)]
    return np.array([[dx[i] * fy[j], fx[i] * dy[j]] for i, j in nodes]).transpose(2, 0, 1)


def smallest_jacobian(mesh):
    """The smallest Jacobian determinant over the Gauss points of a second-order mesh."""
    g, _ = np.polynomial.legendre.leggauss(4)
    g = (g + 1) / 2
    xi = np.array([(a, b) for a in g for b in g])
    if mesh.cell_type == "triangle":
        xi = np.column_stack([xi[:, 0], xi[:, 1] * (1 - xi[:, 0])])
    grads = gradients(mesh.cell_type, xi)
    jac = np.einsum("cnx,qnd->cqxd", mesh.points[mesh.cells][..., :2], grads)
    return np.linalg.det(jac).min()


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("cell_type", ["triangle", "quadrilateral"])
@pytest.mark.parametrize("shape", SHAPES)
def test_lv2d_numpy(shape, cell_type, order):
    args = args_of(SHAPES[shape])
    mesh = structured.lv_ellipsoid_2D(**{**SHAPES[shape], "cell_type": cell_type, "order": order})
    assert mesh.cell_type == cell_type and mesh.order == order
    check_conforming(mesh)
    assert scaled_jacobians(mesh).min() > (0 if shape == "coarse" else MIN_SJ)
    assert {g.name: (g.dim, g.tag) for g in mesh.groups} == LV_2D_MARKERS
    assert np.all(mesh.points[:, 2] == 0)

    union = set()
    for g in mesh.groups:
        if g.dim == 1:
            keys = facet_keys(mesh, g.entities)
            assert not keys & union
            union |= keys
    assert union == facet_keys(mesh, boundary_facets(mesh))
    assert_facets_outward(mesh)

    for surface in ("endo", "epi"):
        # every node of the curve, edge nodes included at order 2
        nodes = mesh.points[np.unique(mesh.group(surface.upper()).entities)]
        residual = ellipse_residual(nodes, args[f"r_long_{surface}"], args[f"r_short_{surface}"])
        assert np.abs(residual).max() < 1e-12, surface
        name = "ENDOPT" if surface == "endo" else "EPIPT"
        (node,) = mesh.group(name).entities.ravel()
        mu = args[f"mu_apex_{surface}"]
        apex = [args[f"r_long_{surface}"] * math.cos(mu), args[f"r_short_{surface}"] * math.sin(mu)]
        assert np.allclose(mesh.points[node, :2], apex, rtol=0, atol=1e-12)
        ring = "ENDORING" if surface == "endo" else "EPIRING"
        (node,) = mesh.group(ring).entities.ravel()
        mu = args[f"mu_base_{surface}"]
        base = [args[f"r_long_{surface}"] * math.cos(mu), args[f"r_short_{surface}"] * math.sin(mu)]
        assert np.allclose(mesh.points[node, :2], base, rtol=0, atol=1e-12)
    if order == 2:  # the curved cells don't fold inside
        assert smallest_jacobian(mesh) > 0


def test_lv2d_accepts_3d_names():
    for three, two in (("tetrahedron", "triangle"), ("hexahedron", "quadrilateral")):
        mesh = structured.lv_ellipsoid_2D(cell_type=three)
        assert mesh.cell_type == two
    with pytest.raises(ValueError, match="cell_type"):
        structured.lv_ellipsoid_2D(cell_type="pyramid")


@pytest.mark.parametrize(
    "kwargs, parameter",
    [
        ({"r_short_endo": 0.0}, "r_short_endo"),
        ({"r_long_epi": -1.0}, "r_long_epi"),
        ({"r_short_endo": 11.0}, "r_short_endo"),
        ({"psize_ref": 0.0}, "psize_ref"),
        ({"mu_base_endo": -math.pi}, "mu_base_endo"),
        ({"order": 3}, "order"),
    ],
)
def test_lv2d_bad_arguments(kwargs, parameter):
    with pytest.raises(ValueError, match=parameter):
        structured.lv_ellipsoid_2D(**kwargs)


def test_lv2d_default_backend_and_dispatch(tmp_path):
    """The default stays gmsh (triangles); quadrilaterals select numpy; gmsh quadrilaterals
    raise."""
    with pytest.raises(ValueError, match="numpy"):
        cgc.lv_ellipsoid_2D(tmp_path / "a.msh", cell_type="quadrilateral", mesh_backend="gmsh")
    path = cgc.lv_ellipsoid_2D(tmp_path / "q.msh", cell_type="hexahedron")
    text = path.read_text()
    assert " 3 " in text.split("$Elements")[1]  # a quadrilateral element
    path = cgc.lv_ellipsoid_2D(tmp_path / "t.msh", cell_type="tetrahedron", mesh_backend="numpy")
    assert path.exists()


@needs_gmsh
def test_lv2d_default_is_gmsh(tmp_path):
    """Without a backend the file is gmsh's: its Netgen/Delaunay triangles are not the
    structured mesh's (the structured one has the cell count below)."""
    default = gmsh_group_measures(cgc.lv_ellipsoid_2D(tmp_path / "d.msh"))
    gmsh_ = gmsh_group_measures(cgc.lv_ellipsoid_2D(tmp_path / "g.msh", mesh_backend="gmsh"))
    assert default == gmsh_


@needs_gmsh
@pytest.mark.parametrize("size", [3.0, 1.5])
def test_lv2d_matches_gmsh(size, tmp_path):
    numpy_groups = gmsh_group_measures(
        cgc.lv_ellipsoid_2D(tmp_path / "n.msh", mesh_backend="numpy", psize_ref=size)
    )
    gmsh_groups = gmsh_group_measures(
        cgc.lv_ellipsoid_2D(tmp_path / "g.msh", mesh_backend="gmsh", psize_ref=size)
    )
    assert numpy_groups.keys() == gmsh_groups.keys()
    assert set(numpy_groups) == {(d, t, n) for n, (d, t) in LV_2D_MARKERS.items()}
    for key, value in numpy_groups.items():
        if key[0] >= 1:  # lengths and the area
            assert abs(value / gmsh_groups[key] - 1) < 0.02, key


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("cell_type", ["triangle", "quadrilateral"])
def test_lv2d_dolfinx_round_trip(cell_type, order, tmp_path):
    """The written file reads back in DOLFINx with the right cells, area and facet tags."""
    pytest.importorskip("dolfinx")
    import ufl
    from mpi4py import MPI

    from dolfinx import fem
    from dolfinx.io import gmsh as dgmsh

    mesh = structured.lv_ellipsoid_2D(cell_type=cell_type, order=order)
    path = structured.write_msh(mesh, tmp_path / "lv.msh")
    dmesh, cell_tags, facet_tags = dgmsh.read_from_msh(str(path), MPI.COMM_WORLD, 0, gdim=2)[:3]
    assert dmesh.topology.cell_name() == cell_type
    assert dmesh.geometry.cmaps[0].degree == order
    assert len(cell_tags.find(4)) == len(mesh.cells)

    dx = ufl.Measure("dx", domain=dmesh, metadata={"quadrature_degree": 8})
    area = dmesh.comm.allreduce(
        fem.assemble_scalar(fem.form(fem.Constant(dmesh, 1.0) * dx)), op=MPI.SUM
    )
    exact = analytic_area(DEFAULTS)
    # linear cells cut the corners of the curved surfaces: the area is a little low
    assert abs(area / exact - 1) < (2e-2 if order == 1 else 1e-4), (area, exact)

    for name in ("APEX", "ENDO", "EPI", "BASE"):
        dim, tag = LV_2D_MARKERS[name]
        assert len(facet_tags.find(tag)) == len(mesh.group(name).entities), name
    assert sorted(set(facet_tags.values)) == [3, 5, 6, 7]
