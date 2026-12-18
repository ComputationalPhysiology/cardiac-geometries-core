import importlib.util
import itertools

import numpy as np
import pytest
from _helpers import assert_facets_outward, facet_keys, gmsh_group_measures

import cardiac_geometries_core as cgc
from cardiac_geometries_core import structured
from cardiac_geometries_core.structured.mesh import GRID_NODE_OFFSETS, SIMPLEX_EDGES
from cardiac_geometries_core.structured.quality import (
    boundary_facets,
    check_conforming,
    scaled_jacobians,
)

needs_gmsh = pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="needs gmsh")

CYLINDER_MARKERS = {
    "INSIDE": (2, 1),
    "OUTSIDE": (2, 2),
    "TOP": (2, 3),
    "BOTTOM": (2, 4),
    "VOLUME": (3, 5),
    "INSIDE_TOP": (2, 6),
    "INSIDE_BOTTOM": (2, 7),
    "INSIDE_CURVED": (2, 8),
    "INSIDE_FLAT": (2, 9),
    "OUTSIDE_CURVED": (2, 10),
    "OUTSIDE_FLAT": (2, 11),
}

# id -> (function name, keyword arguments)
SHAPES = {
    "defaults": ("cylinder", {}),
    "closed": ("cylinder", {"floor_thickness": 3.0, "roof_thickness": 3.0}),
    "floor-only": ("cylinder", {"floor_thickness": 3.0}),
    "solid": ("cylinder", {"inner_radius": 0.0}),
    "elliptical": ("cylinder_elliptical", {}),
    "elliptical-ry25": ("cylinder_elliptical", {"outer_radius_y": 25.0}),
}


def geometry(name, kwargs):
    """The shape's dimensions with the defaults filled in: inner and outer (rx, ry), height,
    floor and roof thickness."""
    if name == "cylinder":
        args = {"inner_radius": 10.0, "outer_radius": 15.0, **kwargs}
        inner = (args["inner_radius"],) * 2
        outer = (args["outer_radius"],) * 2
    else:
        args = {"inner_radius_x": 10.0, "outer_radius_x": 20.0, **kwargs}
        inner = (args["inner_radius_x"], args.get("inner_radius_y") or args["inner_radius_x"])
        outer = (args["outer_radius_x"], args.get("outer_radius_y") or args["outer_radius_x"])
    height = kwargs.get("height", 40.0)
    floor = kwargs.get("floor_thickness", 0.0)
    roof = kwargs.get("roof_thickness", 0.0)
    return inner, outer, height, floor, roof


def ellipse_residual(points, radii):
    """(x / rx)^2 + (y / ry)^2 - 1: zero on the ellipse, relative to its size."""
    return (points[:, 0] / radii[0]) ** 2 + (points[:, 1] / radii[1]) ** 2 - 1.0


# --- Isoparametric Jacobians, to see that curved second-order cells don't fold inside -----


def _lagrange_1d(t):
    """Quadratic Lagrange basis on the nodes 0, 1/2, 1 and its derivative, shape (3, k)."""
    values = np.array([2 * (t - 0.5) * (t - 1), -4 * t * (t - 1), 2 * t * (t - 0.5)])
    derivatives = np.array([4 * t - 3, -8 * t + 4, 4 * t - 1])
    return values, derivatives


def _hexahedron_gradients(xi):
    """Gradients of the 27 gmsh-ordered Q2 basis functions at points xi (k, 3): (k, 27, 3)."""
    basis = [_lagrange_1d(xi[:, d]) for d in range(3)]
    grads = np.zeros((len(xi), 27, 3))
    for node, offset in enumerate(GRID_NODE_OFFSETS[("hexahedron", 2)]):
        for d in range(3):
            factor = np.ones(len(xi))
            for e in range(3):
                values, derivatives = basis[e]
                factor = factor * (derivatives if e == d else values)[offset[e]]
            grads[:, node, d] = factor
    return grads


def _tetrahedron_gradients(xi):
    """Gradients of the 10 gmsh-ordered P2 basis functions at points xi (k, 3): (k, 10, 3)."""
    lam = np.column_stack([1 - xi.sum(axis=1), xi])
    dlam = np.array([[-1.0, -1.0, -1.0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    grads = np.zeros((len(xi), 10, 3))
    for i in range(4):
        grads[:, i] = (4 * lam[:, i] - 1)[:, None] * dlam[i]
    for e, (a, b) in enumerate(SIMPLEX_EDGES["tetrahedron"]):
        grads[:, 4 + e] = 4 * (lam[:, b][:, None] * dlam[a] + lam[:, a][:, None] * dlam[b])
    return grads


def quadrature_volume(mesh):
    """(the volume, the smallest Jacobian determinant over the quadrature points) of a
    second-order mesh, by Gauss quadrature of the isoparametric map."""
    g, w = np.polynomial.legendre.leggauss(4)
    g, w = (g + 1) / 2, w / 2
    xi = np.array(list(itertools.product(g, repeat=3)))
    weights = np.prod(np.array(list(itertools.product(w, repeat=3))), axis=1)
    if mesh.cell_type == "tetrahedron":  # collapse the cube onto the tetrahedron (Duffy)
        a, b, c = xi.T
        jac = (1 - a) ** 2 * (1 - b)
        xi = np.column_stack([a, b * (1 - a), c * (1 - a) * (1 - b)])
        weights = weights * jac
        grads = _tetrahedron_gradients(xi)
    else:
        grads = _hexahedron_gradients(xi)
    nodes = mesh.points[mesh.cells]  # (cells, nodes, 3)
    jacobians = np.einsum("cnx,qnd->cqxd", nodes, grads)
    det = np.linalg.det(jacobians)
    return float((det * weights).sum()), float(det.min())


# --- The tests ----------------------------------------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("shape", SHAPES)
def test_cylinder_numpy(shape, cell_type, order):
    name, kwargs = SHAPES[shape]
    mesh = getattr(structured, name)(cell_type=cell_type, order=order, **kwargs)
    assert mesh.cell_type == cell_type and mesh.order == order
    check_conforming(mesh)
    # The plan's target is 0.3. The hexahedra reach 0.707 (the O-grid's corners); split
    # into tetrahedra, the anisotropic cells at the square's corners and the floor/roof
    # discs give 0.17 to 0.38 (gmsh: 0.29 to 0.36), so tetrahedra get 0.15 (R4).
    assert scaled_jacobians(mesh).min() > (0.3 if cell_type == "hexahedron" else 0.15)

    inner, outer, height, floor, roof = geometry(name, kwargs)
    solid = inner[0] == 0 or floor + roof >= height
    markers = {g.name: (g.dim, g.tag) for g in mesh.groups}
    assert markers.items() <= CYLINDER_MARKERS.items()
    expected = {"OUTSIDE", "TOP", "BOTTOM", "VOLUME"}
    if not solid:
        expected.add("INSIDE")
        if floor > 0:
            expected.add("INSIDE_BOTTOM")
        if roof > 0:
            expected.add("INSIDE_TOP")
    assert set(markers) == expected

    union = set()
    for g in mesh.groups:
        if g.dim != 2:
            continue
        keys = facet_keys(mesh, g.entities)
        assert not keys & union  # each facet carries one tag
        union |= keys
        nodes = mesh.points[np.unique(g.entities)]
        if g.name in ("INSIDE", "OUTSIDE"):
            radii = inner if g.name == "INSIDE" else outer
            assert np.abs(ellipse_residual(nodes, radii)).max() < 1e-12, g.name
            if g.name == "INSIDE":  # the cavity's wall
                assert nodes[:, 2].min() == pytest.approx(floor)
                assert nodes[:, 2].max() == pytest.approx(height - roof)
        else:
            z = {"TOP": height, "BOTTOM": 0.0, "INSIDE_TOP": height - roof, "INSIDE_BOTTOM": floor}
            assert np.abs(nodes[:, 2] - z[g.name]).max() < 1e-12 * height, g.name
    assert union == facet_keys(mesh, boundary_facets(mesh))
    assert_facets_outward(mesh)

    if order == 2:  # the curved cells don't fold inside, and their volume is the shape's
        cavity = np.pi * inner[0] * inner[1] * (height - floor - roof) if not solid else 0.0
        exact = np.pi * outer[0] * outer[1] * height - cavity
        volume, smallest = quadrature_volume(mesh)
        assert smallest > 0
        assert volume == pytest.approx(exact, rel=2e-3)


def gmsh_shape(name, kwargs):
    """The arguments that make the same shape with gmsh. gmsh's elliptical disk needs
    rx >= ry, so a shape with ry > rx is made rotated by 90 degrees (swapping x and y), which
    changes no area or volume."""
    if name == "cylinder_elliptical":
        (irx, iry), (orx, ory), *_ = geometry(name, kwargs)
        if ory > orx:
            kwargs = {**kwargs, "inner_radius_x": iry, "inner_radius_y": irx}
            kwargs.update(outer_radius_x=ory, outer_radius_y=orx)
    return kwargs


@needs_gmsh
@pytest.mark.parametrize("shape", SHAPES)
def test_cylinder_matches_gmsh(shape, tmp_path):
    name, kwargs = SHAPES[shape]
    function = getattr(cgc, name)
    default = 5.0 if name == "cylinder" else 10.0
    gaps = []
    for size in (default, default / 2):
        numpy_groups = gmsh_group_measures(
            function(mesh_name=tmp_path / "numpy.msh", char_length=size, **kwargs)
        )
        gmsh_groups = gmsh_group_measures(
            function(
                mesh_name=tmp_path / "gmsh.msh",
                char_length=size,
                mesh_backend="gmsh",
                verbose=False,
                **gmsh_shape(name, kwargs),
            )
        )
        assert numpy_groups.keys() == gmsh_groups.keys()
        assert {(d, t, n) for d, t, n in numpy_groups} <= {
            (d, t, n) for n, (d, t) in CYLINDER_MARKERS.items()
        }
        gaps.append({key: abs(value / gmsh_groups[key] - 1) for key, value in numpy_groups.items()})
    # The plan's target is 2% at the default size. Measured: up to 2.3% (the closed cylinder's
    # INSIDE_TOP/BOTTOM, where gmsh's coarser inner circle is 3.9% short of the exact area and
    # numpy's 1.6%) and 2.1% (the elliptical volumes: numpy's polygons are 2.6% short, gmsh's
    # inner and outer errors cancel to 0.5%). So 3% at the default size (R4), and halving the
    # size must shrink every gap (measured: to at most 0.85%).
    for key, gap in gaps[0].items():
        assert gap < 0.03, (key, gap)
        assert gaps[1][key] < max(gap, 1e-3), (key, gap, gaps[1][key])
        assert gaps[1][key] < 0.01, (key, gaps[1][key])


@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
def test_cylinder_thin_floor(cell_type):
    mesh = structured.cylinder(floor_thickness=0.04, cell_type=cell_type)
    check_conforming(mesh)
    assert scaled_jacobians(mesh).min() > 0
    assert mesh.group("INSIDE_BOTTOM").entities.size > 0


@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("shape", SHAPES)
def test_cylinder_coarse(shape, cell_type):
    name, kwargs = SHAPES[shape]
    mesh = getattr(structured, name)(char_length=100, cell_type=cell_type, **kwargs)
    check_conforming(mesh)
    assert len(mesh.cells) > 0
    assert scaled_jacobians(mesh).min() > 0


@pytest.mark.parametrize(
    "kwargs, parameter",
    [
        ({"inner_radius": 20.0, "outer_radius": 15.0}, "inner_radius"),
        ({"inner_radius": -1.0}, "inner_radius"),
        ({"height": 0.0}, "height"),
        ({"floor_thickness": 30.0, "roof_thickness": 20.0}, "thickness"),
        ({"floor_thickness": -1.0}, "floor_thickness"),
        ({"char_length": 0.0}, "char_length"),
        ({"floor_thickness": 1e-8}, "floor_thickness"),
        ({"roof_thickness": 1e-8}, "roof_thickness"),
        ({"floor_thickness": 20.0, "roof_thickness": 20.0 - 1e-8}, "cavity"),
    ],
)
def test_cylinder_bad_dimensions(kwargs, parameter):
    with pytest.raises(ValueError, match=parameter):
        structured.cylinder(**kwargs)


@pytest.mark.parametrize(
    "kwargs, parameter",
    [
        ({"inner_radius_x": 25.0}, "inner_radius_x"),
        ({"inner_radius_y": 0.0}, "inner_radius_y"),
        ({"inner_radius_x": 10.0, "inner_radius_y": 21.0}, "inner_radius_y"),
    ],
)
def test_cylinder_elliptical_bad_dimensions(kwargs, parameter):
    with pytest.raises(ValueError, match=parameter):
        structured.cylinder_elliptical(**kwargs)


def test_cylinder_writes_numpy_by_default(tmp_path):
    path = cgc.cylinder(mesh_name=tmp_path / "c.msh", cell_type="hexahedron")
    lines = path.read_text().split("$Elements\n")[1].split("$EndElements")[0].splitlines()[1:]
    assert {int(line.split()[1]) for line in lines} == {3, 5}  # quadrilaterals and hexahedra
    with pytest.raises(ValueError, match="numpy"):
        cgc.cylinder_elliptical(
            mesh_name=tmp_path / "e.msh", cell_type="hexahedron", mesh_backend="gmsh"
        )
