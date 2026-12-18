import dataclasses
import itertools

import numpy as np
import pytest
from _helpers import assert_facets_outward

from cardiac_geometries_core.structured import Mesh, PhysicalGroup, write_msh
from cardiac_geometries_core.structured.blocks import Block, assemble
from cardiac_geometries_core.structured.mesh import GRID_NODE_OFFSETS
from cardiac_geometries_core.structured.quality import (
    check_conforming,
    facet_nodes,
    scaled_jacobians,
)
from cardiac_geometries_core.structured import split as splitting
from cardiac_geometries_core.structured.split import to_simplices

CUBE_MARKERS = {
    "X0": (2, 1),
    "X1": (2, 2),
    "Y0": (2, 3),
    "Y1": (2, 4),
    "Z0": (2, 5),
    "Z1": (2, 6),
    "Myocardium": (3, 7),
}
SIDE_NAMES = (("X0", "X1"), ("Y0", "Y1"), ("Z0", "Z1"))


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)

    def map(u, v, w):
        return lo + (hi - lo) * np.stack([u, v, w], axis=-1)

    return map


def boxes(m, n=(2, 2, 2), size=(1.0, 1.0, 1.0)):
    """The box [0, size] as m[0] x m[1] x m[2] box blocks; every outer face is marked."""
    size = np.asarray(size, float)
    blocks = []
    for index in itertools.product(*(range(k) for k in m)):
        faces = {}
        for axis, i in enumerate(index):
            if i == 0:
                faces["uvw"[axis] + "0"] = SIDE_NAMES[axis][0]
            if i == m[axis] - 1:
                faces["uvw"[axis] + "1"] = SIDE_NAMES[axis][1]
        lo = size * np.array(index) / m
        blocks.append(Block(box(lo, lo + size / m), n, faces))
    return blocks


def renumber(mesh, permutation):
    """``mesh`` with node ``i`` renamed ``permutation[i]``."""
    points = np.empty_like(mesh.points)
    points[permutation] = mesh.points
    groups = tuple(dataclasses.replace(g, entities=permutation[g.entities]) for g in mesh.groups)
    return dataclasses.replace(mesh, points=points, cells=permutation[mesh.cells], groups=groups)


def tet_volumes(mesh):
    p = mesh.points[mesh.cells[:, :4]]
    return np.linalg.det(p[:, 1:] - p[:, :1]) / 6.0


def triangle_areas(points, triangles):
    p = points[triangles[:, :3]]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return 0.5 * (np.linalg.norm(cross, axis=1) if cross.ndim == 2 else np.abs(cross))


def quad_areas(points, quads):
    return triangle_areas(points, quads[:, [0, 1, 2]]) + triangle_areas(points, quads[:, [0, 2, 3]])


def check_split(mesh, split):
    """What every split must satisfy, whatever the mesh."""
    simplex = {"hexahedron": "tetrahedron", "quadrilateral": "triangle"}[mesh.cell_type]
    assert split.cell_type == simplex
    assert split.order == mesh.order
    check_conforming(split)
    assert scaled_jacobians(split).min() > 0
    np.testing.assert_array_equal(split.points[: len(mesh.points)], mesh.points)
    assert [(g.name, g.dim, g.tag) for g in split.groups] == [
        (g.name, g.dim, g.tag) for g in mesh.groups
    ]
    for g, h in zip(mesh.groups, split.groups):
        if g.dim < mesh.tdim - 1:  # ridges and peaks are kept as they are
            np.testing.assert_array_equal(h.entities, g.entities)
        elif g.dim == mesh.tdim - 1 and mesh.tdim == 3:  # each quadrilateral: 2 triangles
            assert len(h.entities) == 2 * len(g.entities)
        elif g.dim == mesh.tdim - 1:
            np.testing.assert_array_equal(h.entities, g.entities)
        else:
            assert len(h.entities) == len(split.cells)
    # Each facet in a group has the nodes (not just the corners) of its cell's facet.
    local = facet_nodes(split.cell_type, split.order)
    faces = split.cells[:, local].reshape(-1, local.shape[1])
    n = split.tdim
    by_corners = {tuple(sorted(f[:n])): sorted(f) for f in faces.tolist()}
    for h in split.groups:
        if h.dim == split.tdim - 1:
            for f in h.entities.tolist():
                assert by_corners[tuple(sorted(f[:n]))] == sorted(f), h.name


def n_steiner(mesh, split):
    """The hexahedra split around a Steiner point: at order 1 each adds one point."""
    assert mesh.order == 1
    return len(split.points) - len(mesh.points)


# --- The plan's tests ---------------------------------------------------------------


def tets_per_cell(split, shape):
    """How many tetrahedra lie in each cell of a ``shape`` grid of the unit cube."""
    centroids = split.points[split.cells[:, :4]].mean(axis=1)
    index = np.floor(centroids * np.array(shape)).astype(int)
    return np.bincount(np.ravel_multi_index(index.T, shape), minlength=int(np.prod(shape)))


def test_split_is_conforming_and_valid():
    mesh = assemble(boxes((3, 3, 3)), order=1, markers=CUBE_MARKERS)
    assert len(mesh.cells) == 216
    shuffled = renumber(mesh, np.random.default_rng(0).permutation(len(mesh.points)))
    split = to_simplices(shuffled)
    check_split(shuffled, split)
    assert abs(tet_volumes(split).sum() - 1.0) < 1e-12
    # On undistorted hexahedra no numbering needs a Steiner point (see
    # test_every_corner_numbering_of_a_hexahedron); the shuffle gives both 5 and 6.
    assert n_steiner(shuffled, split) == 0
    sizes = np.bincount(tets_per_cell(split, (6, 6, 6)))
    assert sizes[5] > 0 and sizes[6] > 0 and sizes.sum() == sizes[5] + sizes[6] == 216


def test_split_keeps_groups():
    mesh = assemble(boxes((2, 1, 1), size=(2.0, 1.0, 1.0)), order=1, markers=CUBE_MARKERS)
    split = to_simplices(mesh)
    check_split(mesh, split)
    x0, tri = mesh.group("X0").entities, split.group("X0").entities
    assert tri.shape == (2 * len(x0), 3)
    np.testing.assert_array_equal(split.points[tri][..., 0], 0.0)
    assert abs(triangle_areas(split.points, tri).sum() - quad_areas(mesh.points, x0).sum()) < 1e-12
    assert abs(triangle_areas(split.points, tri).sum() - 1.0) < 1e-12


def quarter_annulus_3d(u, v, w):
    r = 1.0 + u
    t = 0.5 * np.pi * v
    return np.stack([r * np.cos(t), r * np.sin(t), 0.5 * w], axis=-1)


ANNULUS_MARKERS = {"INNER": (2, 1), "OUTER": (2, 2), "SIDES": (2, 3), "Domain": (3, 4)}
ANNULUS_FACES = {
    "u0": "INNER",
    "u1": "OUTER",
    "v0": "SIDES",
    "v1": "SIDES",
    "w0": "SIDES",
    "w1": "SIDES",
}


def test_split_order2_nodes_on_surface():
    mesh = assemble(
        [Block(quarter_annulus_3d, (2, 4, 2), ANNULUS_FACES)], order=2, markers=ANNULUS_MARKERS
    )
    split = to_simplices(mesh)
    check_split(mesh, split)
    assert split.cells.shape[1] == 10
    inner = split.group("INNER").entities
    assert inner.shape == (2 * len(mesh.group("INNER").entities), 6)
    radius = np.linalg.norm(split.points[inner][..., :2], axis=-1)
    np.testing.assert_allclose(radius, 1.0, rtol=0, atol=1e-14)
    outer = split.group("OUTER").entities
    radius = np.linalg.norm(split.points[outer][..., :2], axis=-1)
    np.testing.assert_allclose(radius, 2.0, rtol=0, atol=1e-14)


def quarter_annulus(u, v):
    r = 1.0 + u
    t = 0.5 * np.pi * v
    return np.stack([r * np.cos(t), r * np.sin(t), np.zeros_like(r)], axis=-1)


ANNULUS_2D_MARKERS = {"INNER": (1, 1), "OUTER": (1, 2), "SIDES": (1, 3), "Domain": (2, 4)}
ANNULUS_2D_FACES = {"u0": "INNER", "u1": "OUTER", "v0": "SIDES", "v1": "SIDES"}


@pytest.mark.parametrize("order", [1, 2])
def test_split_quadrilaterals(order):
    markers = {**ANNULUS_2D_MARKERS, "CORNER": (0, 5)}
    mesh = assemble(
        [Block(quarter_annulus, (3, 4), ANNULUS_2D_FACES)],
        order=order,
        markers=markers,
        peaks={"CORNER": (1.0, 0.0, 0.0)},
    )
    shuffled = renumber(mesh, np.random.default_rng(1).permutation(len(mesh.points)))
    for m in (mesh, shuffled):
        split = to_simplices(m)
        check_split(m, split)
        assert split.cells.shape == (2 * len(m.cells), 3 * order)
        assert len(split.points) == len(m.points)  # no new nodes in 2D
        # Each quadrilateral's two triangles cover it.
        quads = m.cells[:, :4]
        np.testing.assert_allclose(
            triangle_areas(split.points, split.cells).reshape(-1, 2).sum(axis=1),
            quad_areas(m.points, quads),
            rtol=1e-13,
        )


# --- Diagonal choices and Steiner points -----------------------------------------------

CORNERS = np.array(GRID_NODE_OFFSETS[("hexahedron", 1)], dtype=float)
# The faces of the gmsh hexahedron, corners in cyclic order.
HEX_FACES = [[0, 3, 7, 4], [1, 2, 6, 5], [0, 1, 5, 4], [3, 2, 6, 7], [0, 1, 2, 3], [4, 5, 6, 7]]
ALL_FACES = {f"{a}{s}": "S" for a in "uvw" for s in "01"}
ONE_HEX_MARKERS = {"S": (2, 1), "V": (3, 2)}


def separate_hexahedra(numberings):
    """One unit cube per row of ``numberings``, cube ``h`` shifted by 2h in x: corner ``c``
    of cube ``h`` is node ``numberings[h, c]``. All faces are in one group."""
    numberings = np.asarray(numberings, dtype=np.int64)
    count = len(numberings)
    points = np.empty((8 * count, 3))
    shift = np.zeros((count, 3))
    shift[:, 0] = 2.0 * np.arange(count)
    points[numberings] = CORNERS[None, :, :] + shift[:, None, :]
    faces = np.concatenate([numberings[:, f] for f in HEX_FACES])
    groups = (PhysicalGroup("S", 2, 1, faces), PhysicalGroup("V", 3, 2, numberings))
    return Mesh(points, numberings, "hexahedron", 1, groups)


def test_every_corner_numbering_of_a_hexahedron():
    """All 8! numberings of a cube's corners, so every diagonal configuration the
    smallest-index rule can give: each splits into 5 or 6 positive tetrahedra of total
    volume 1, with no Steiner point."""
    permutations = np.array(list(itertools.permutations(range(8))), dtype=np.int64)
    numberings = permutations + 8 * np.arange(len(permutations))[:, None]
    mesh = separate_hexahedra(numberings)
    split = to_simplices(mesh)
    check_split(mesh, split)
    assert n_steiner(mesh, split) == 0
    cube = np.floor(split.points[split.cells[:, :4]].mean(axis=1)[:, 0] / 2.0).astype(int)
    sizes = np.bincount(cube, minlength=len(permutations))
    assert set(sizes.tolist()) == {5, 6}
    volumes = np.bincount(cube, weights=tet_volumes(split))
    np.testing.assert_allclose(volumes, 1.0, rtol=0, atol=1e-14)
    assert len(set(splitting._hexahedron_configs(permutations).tolist())) == 42


def test_triangulations_of_the_cube():
    """The enumeration finds the 74 triangulations of the 3-cube known from the
    literature (De Loera, Rambau and Santos, "Triangulations", 2010): 2 with 5
    tetrahedra, 72 with 6."""
    table = splitting._triangulations()
    found = [t for splits in table.values() for t in splits]
    assert len(found) == 74
    assert sorted(len(t) for t in found) == [5] * 2 + [6] * 72
    assert len(table) == 46
    for tets in found:
        volumes = tet_volumes(Mesh(CORNERS, np.array(tets), "tetrahedron", 1, ()))
        assert np.all(volumes > 0)
        assert abs(volumes.sum() - 1.0) < 1e-15


def trilinear(corners):
    corners = np.asarray(corners, float)

    def map(u, v, w):
        weights = [
            (u if c[0] else 1 - u) * (v if c[1] else 1 - v) * (w if c[2] else 1 - w)
            for c in CORNERS
        ]
        return sum(wt[..., None] * p for wt, p in zip(weights, corners))

    return map


# A hexahedron (gmsh corner order) with positive corner Jacobians (minimum 0.38) whose
# only split for the diagonals of assemble's numbering has an inverted tetrahedron
# (-0.38), while the split around its centre is valid (0.23).
NEEDS_STEINER = [
    [-0.2, -0.2, 0.1],
    [1.1, 0.1, -0.1],
    [1.0, 0.9, -0.5],
    [0.4, 1.2, -0.3],
    [0.7, 0.3, 0.7],
    [1.3, -0.2, 0.6],
    [1.1, 0.6, 1.2],
    [0.3, 1.0, 0.6],
]

# Positive corner Jacobians (minimum 0.62), but no split on its diagonals is valid.
UNSPLITTABLE = [
    [-0.2, 0.2, 0.4],
    [1.0, 0.3, 0.1],
    [1.0, 1.1, 0.3],
    [0.0, 0.6, 0.0],
    [-0.1, 0.3, 0.8],
    [1.1, 0.3, 0.8],
    [1.2, 0.6, 0.8],
    [-0.4, 1.0, 0.9],
]


def one_hexahedron(corners, order):
    return assemble(
        [Block(trilinear(corners), (1, 1, 1), ALL_FACES)], order=order, markers=ONE_HEX_MARKERS
    )


@pytest.mark.parametrize("order", [1, 2])
def test_steiner_point_rescues_a_distorted_hexahedron(order):
    mesh = one_hexahedron(NEEDS_STEINER, order)
    assert scaled_jacobians(mesh).min() > 0.35
    split = to_simplices(mesh)
    check_split(mesh, split)
    assert len(split.cells) == 12
    assert scaled_jacobians(split).min() > 0.2
    corners = mesh.points[mesh.cells[0, :8]]
    if order == 1:
        assert len(split.points) == 9
        np.testing.assert_allclose(split.points[8], corners.mean(axis=0), rtol=0, atol=1e-15)
        steiner = 8
    else:
        steiner = mesh.cells[0, 26]  # the centre node, no new corner
        assert len(split.points) == len(mesh.points) + 8
        # The edges to it have straight midpoints, one per corner.
        expected = 0.5 * (corners + mesh.points[steiner])
        np.testing.assert_allclose(split.points[len(mesh.points) :], expected, atol=1e-15)
    assert np.all(np.any(split.cells[:, :4] == steiner, axis=1))
    # The 12 tetrahedra fill the volume inside the triangulated faces: that of the
    # (inverted) split without a Steiner point, by the divergence theorem.
    table = splitting._triangulations()
    (tets,) = table[int(splitting._hexahedron_configs(mesh.cells)[0])]
    plain = mesh.cells[0, :8][np.array(tets)]
    expected_volume = tet_volumes(Mesh(mesh.points, plain, "tetrahedron", 1, ())).sum()
    assert abs(tet_volumes(split).sum() - expected_volume) < 1e-14


def test_unsplittable_hexahedron_is_an_error():
    mesh = one_hexahedron(UNSPLITTABLE, 1)
    assert scaled_jacobians(mesh).min() > 0.6
    with pytest.raises(ValueError, match="inverted tetrahedron .* in cell 0"):
        to_simplices(mesh)


def test_only_hexahedra_and_quadrilaterals():
    mesh = to_simplices(assemble(boxes((1, 1, 1)), order=1, markers=CUBE_MARKERS))
    with pytest.raises(ValueError, match="'tetrahedron'"):
        to_simplices(mesh)


def warp(map):
    """``map`` followed by a smooth, non-affine distortion of the unit cube."""

    def warped(u, v, w):
        p = map(u, v, w)
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        bump = 0.08 * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)
        return np.stack([x + bump + 0.1 * y * z, y + 0.1 * x**2, z + bump], axis=-1)

    return warped


@pytest.mark.parametrize("order", [1, 2])
def test_split_of_a_warped_shuffled_mesh(order):
    blocks = [dataclasses.replace(b, map=warp(b.map)) for b in boxes((3, 3, 3))]
    mesh = assemble(blocks, order=order, markers=CUBE_MARKERS)
    shuffled = renumber(mesh, np.random.default_rng(2).permutation(len(mesh.points)))
    split = to_simplices(shuffled)
    check_split(shuffled, split)
    # No Steiner point is needed, so every node is a hexahedron node (at order 2, mapped).
    assert len(split.points) == len(mesh.points)


# --- Writing and reading back ------------------------------------------------------------


def read_dolfinx(path, gdim=3):
    pytest.importorskip("dolfinx")
    from mpi4py import MPI

    from dolfinx.io import gmsh as dgmsh

    return dgmsh.read_from_msh(str(path), MPI.COMM_WORLD, 0, gdim=gdim)


def measure(mesh):
    import ufl
    from mpi4py import MPI

    from dolfinx import fem

    one = fem.Constant(mesh, 1.0)
    form = one * ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": 6})
    return mesh.comm.allreduce(fem.assemble_scalar(fem.form(form)), op=MPI.SUM)


@pytest.mark.parametrize("order", [1, 2])
def test_split_mesh_reads_in_dolfinx(tmp_path, order):
    mesh = assemble(boxes((2, 1, 1), size=(2.0, 1.0, 1.0)), order=order, markers=CUBE_MARKERS)
    split = to_simplices(mesh)
    path = write_msh(split, tmp_path / f"split{order}.msh")
    domain, cell_tags, facet_tags = read_dolfinx(path)[:3]
    assert domain.topology.cell_name() == "tetrahedron"
    assert domain.geometry.cmaps[0].degree == order
    assert abs(measure(domain) - 2.0) < 1e-12
    for g in split.groups:
        tags = cell_tags if g.dim == 3 else facet_tags
        assert len(tags.find(g.tag)) == len(g.entities), g.name


@pytest.mark.parametrize("order", [1, 2])
def test_split_2d_mesh_reads_in_dolfinx(tmp_path, order):
    mesh = assemble(
        [Block(quarter_annulus, (3, 4), ANNULUS_2D_FACES)],
        order=order,
        markers=ANNULUS_2D_MARKERS,
    )
    split = to_simplices(mesh)
    path = write_msh(split, tmp_path / f"split2d{order}.msh")
    domain, cell_tags, facet_tags = read_dolfinx(path, gdim=2)[:3]
    assert domain.topology.cell_name() == "triangle"
    if order == 1:  # straight triangles
        assert abs(measure(domain) - triangle_areas(split.points, split.cells).sum()) < 1e-12
    else:  # curved triangles nearly follow the circles of the annulus 1 < r < 2
        assert abs(measure(domain) - 0.75 * np.pi) < 1e-3
    for g in split.groups:
        tags = cell_tags if g.dim == 2 else facet_tags
        assert len(tags.find(g.tag)) == len(g.entities), g.name


#: gmsh element type of each (dimension, order) in a simplex mesh.
GMSH_TYPES = {
    (0, 1): 15,
    (0, 2): 15,
    (1, 1): 1,
    (1, 2): 8,
    (2, 1): 2,
    (2, 2): 9,
    (3, 1): 4,
    (3, 2): 11,
}


def split_3d(order):
    return to_simplices(
        assemble(boxes((2, 1, 1), size=(2.0, 1.0, 1.0)), order=order, markers=CUBE_MARKERS)
    )


def split_2d(order):
    mesh = assemble(
        [Block(quarter_annulus, (3, 4), ANNULUS_2D_FACES)],
        order=order,
        markers={**ANNULUS_2D_MARKERS, "CORNER": (0, 5)},
        peaks={"CORNER": (1.0, 0.0, 0.0)},
    )
    return to_simplices(mesh)


@pytest.mark.parametrize("make", [split_3d, split_2d], ids=["3d", "2d"])
@pytest.mark.parametrize("order", [1, 2])
def test_split_mesh_reads_in_gmsh(tmp_path, order, make):
    gmsh = pytest.importorskip("gmsh")
    split = make(order)
    path = write_msh(split, tmp_path / f"split{order}.msh")
    gmsh.initialize(["-v", "0"])
    try:
        gmsh.open(str(path))
        assert gmsh.model.getPhysicalGroups() == [(g.dim, g.tag) for g in split.groups]
        for dim in range(split.tdim + 1):
            types, tags, _ = gmsh.model.mesh.getElements(dim)
            expected = sum(len(g.entities) for g in split.groups if g.dim == dim)
            assert [int(t) for t in types] == ([GMSH_TYPES[(dim, order)]] if expected else [])
            assert sum(len(t) for t in tags) == expected
        assert sum(len(t) for t in gmsh.model.mesh.getElements(split.tdim)[1]) == len(split.cells)
        for g in split.groups:  # each group's elements, through its elementary entities
            count = 0
            for entity in gmsh.model.getEntitiesForPhysicalGroup(g.dim, g.tag):
                types, tags, nodes = gmsh.model.mesh.getElements(g.dim, int(entity))
                assert [int(t) for t in types] == [GMSH_TYPES[(g.dim, order)]], g.name
                count += len(tags[0])
            assert count == len(g.entities), g.name
    finally:
        gmsh.finalize()


@pytest.mark.parametrize("make", [split_3d, split_2d], ids=["3d", "2d"])
@pytest.mark.parametrize("order", [1, 2])
def test_split_keeps_facets_outward(make, order):
    split = make(order)
    assert_facets_outward(split)


@pytest.mark.parametrize("order", [1, 2])
def test_assembled_facets_outward(order):
    """Before splitting: hexahedra (a flipped, curved block among them) and quadrilaterals."""
    hexes = assemble(boxes((2, 1, 1), size=(2.0, 1.0, 1.0)), order=order, markers=CUBE_MARKERS)
    assert_facets_outward(hexes)
    flipped = assemble(
        [Block(lambda u, v, w: quarter_annulus_3d(v, u, w), (4, 2, 2), ANNULUS_FLIPPED_FACES)],
        order=order,
        markers=ANNULUS_MARKERS,
    )
    assert_facets_outward(flipped)
    quads = assemble(
        [Block(quarter_annulus, (3, 4), ANNULUS_2D_FACES)], order=order, markers=ANNULUS_2D_MARKERS
    )
    assert_facets_outward(quads)


#: ANNULUS_FACES for the left-handed map with u and v swapped (assemble flips it in w).
ANNULUS_FLIPPED_FACES = {
    "v0": "INNER",
    "v1": "OUTER",
    "u0": "SIDES",
    "u1": "SIDES",
    "w0": "SIDES",
    "w1": "SIDES",
}
