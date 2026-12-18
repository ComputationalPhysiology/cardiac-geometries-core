import dataclasses

import numpy as np
import pytest

from cardiac_geometries_core.structured import Mesh, PhysicalGroup
from cardiac_geometries_core.structured.blocks import Block, assemble, cells_along, merge_points
from cardiac_geometries_core.structured.quality import (
    boundary_facets,
    check_conforming,
    scaled_jacobians,
)

CUBE_MARKERS = {
    "X0": (2, 1),
    "X1": (2, 2),
    "Y0": (2, 3),
    "Y1": (2, 4),
    "Z0": (2, 5),
    "Z1": (2, 6),
    "Myocardium": (3, 7),
}
FACES = {"u0": "X0", "u1": "X1", "v0": "Y0", "v1": "Y1", "w0": "Z0", "w1": "Z1"}


def box(x0, x1, y0=0.0, y1=1.0, z0=0.0, z1=1.0):
    def map(u, v, w):
        return np.stack([x0 + (x1 - x0) * u, y0 + (y1 - y0) * v, z0 + (z1 - z0) * w], axis=-1)

    return map


def two_cubes(n=(2, 2, 2)):
    """Unit cubes at x in [0, 1] and [1, 2]; every outer face is marked."""
    sides = {"v0": "Y0", "v1": "Y1", "w0": "Z0", "w1": "Z1"}
    return [
        Block(map=box(0.0, 1.0), n=n, faces={"u0": "X0", **sides}),
        Block(map=box(1.0, 2.0), n=n, faces={"u1": "X1", **sides}),
    ]


def quarter_annulus(u, v):
    r = 1.0 + u
    t = 0.5 * np.pi * v
    return np.stack([r * np.cos(t), r * np.sin(t), np.zeros_like(r)], axis=-1)


ANNULUS_MARKERS = {"INNER": (1, 1), "OUTER": (1, 2), "SIDES": (1, 3), "Domain": (2, 4)}
ANNULUS_FACES = {"u0": "INNER", "u1": "OUTER", "v0": "SIDES", "v1": "SIDES"}


# --- The plan's tests ---------------------------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
def test_two_blocks_share_a_face(order):
    mesh = assemble(two_cubes(), order=order, markers=CUBE_MARKERS)
    assert mesh.cell_type == "hexahedron"
    assert mesh.order == order
    assert mesh.cells.shape == (16, 8 if order == 1 else 27)
    n_nodes = (4 * order + 1) * (2 * order + 1) ** 2
    assert len(mesh.points) == n_nodes  # 45 at order 1
    check_conforming(mesh)
    assert len(mesh.group("X0").entities) == 4
    assert len(mesh.group("Myocardium").entities) == 16
    np.testing.assert_array_equal(mesh.points[mesh.group("X0").entities][..., 0], 0.0)
    assert len(boundary_facets(mesh)) == 40


def test_left_handed_map_is_flipped():
    def mirrored(u, v, w):
        return np.stack([u, v, -w], axis=-1)  # z in [-1, 0], left-handed

    for order in (1, 2):
        mesh = assemble([Block(mirrored, (2, 3, 4), FACES)], order=order, markers=CUBE_MARKERS)
        assert scaled_jacobians(mesh).min() > 0
        np.testing.assert_allclose(scaled_jacobians(mesh), 1.0)
        # The markers follow the geometric faces: w0 is z = 0, w1 is z = -1.
        np.testing.assert_array_equal(mesh.points[mesh.group("Z0").entities][..., 2], 0.0)
        np.testing.assert_array_equal(mesh.points[mesh.group("Z1").entities][..., 2], -1.0)


def test_order2_nodes_come_from_the_map():
    mesh = assemble(
        [Block(quarter_annulus, (3, 4), ANNULUS_FACES)], order=2, markers=ANNULUS_MARKERS
    )
    assert mesh.cell_type == "quadrilateral"
    assert mesh.cells.shape == (12, 9)
    inner = np.unique(mesh.group("INNER").entities)
    assert len(inner) == 2 * 4 + 1  # corners and mid nodes of the u == 0 face
    np.testing.assert_allclose(np.linalg.norm(mesh.points[inner], axis=1), 1.0, rtol=0, atol=1e-14)
    on_circle = np.abs(np.linalg.norm(mesh.points, axis=1) - 1.0) < 1e-14
    assert np.count_nonzero(on_circle) == len(inner)
    assert scaled_jacobians(mesh).min() > 0
    check_conforming(mesh)


def test_ridges_and_peaks():
    markers = {**CUBE_MARKERS, "RIDGE": (1, 8), "CORNER": (0, 9)}
    mesh = assemble(
        two_cubes(),
        order=1,
        markers=markers,
        ridges={"RIDGE": ("X0", "Y0")},
        peaks={"CORNER": (0.0, 0.0, 0.0)},
    )
    ridge = mesh.group("RIDGE")
    assert ridge.dim == 1
    assert ridge.entities.shape == (2, 2)
    np.testing.assert_array_equal(mesh.points[ridge.entities][..., :2], 0.0)
    corner = mesh.group("CORNER")
    assert corner.dim == 0
    assert corner.entities.shape == (1, 1)
    np.testing.assert_array_equal(mesh.points[corner.entities[0, 0]], [0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="CORNER"):
        assemble(two_cubes(), order=1, markers=markers, peaks={"CORNER": (0.3, 0.3, 0.3)})


def test_cells_along():
    assert cells_along(10, 3) == 4
    assert cells_along(10, 300) == 1
    assert cells_along(10, 3, even=True) == 4
    assert cells_along(10, 4, even=True) == 4
    assert cells_along(1, 1, minimum=2) == 2


# --- Further behaviour ----------------------------------------------------------------


def test_cells_along_ignores_round_off_and_rejects_bad_sizes():
    assert cells_along(1.1, 0.1) == 11  # 1.1 / 0.1 == 11.000000000000002
    assert cells_along(10, 3, minimum=5, even=True) == 6
    with pytest.raises(ValueError, match="size"):
        cells_along(1, 0)


def test_ridges_at_order2_have_mid_nodes():
    markers = {**CUBE_MARKERS, "RIDGE": (1, 8)}
    mesh = assemble(two_cubes(), order=2, markers=markers, ridges={"RIDGE": ("Y0", "Z0")})
    ridge = mesh.group("RIDGE").entities
    assert ridge.shape == (4, 3)  # y = z = 0 along x in [0, 2], 2 segments per block
    p = mesh.points[ridge]
    np.testing.assert_array_equal(p[..., 1:], 0.0)
    np.testing.assert_allclose(p[:, 2, 0], 0.5 * (p[:, 0, 0] + p[:, 1, 0]))


def test_2d_ridges_are_points():
    markers = {**ANNULUS_MARKERS, "INNER_SIDE": (0, 5), "TIP": (0, 6)}
    mesh = assemble(
        [Block(quarter_annulus, (3, 4), ANNULUS_FACES)],
        order=1,
        markers=markers,
        ridges={"INNER_SIDE": ("INNER", "SIDES")},
        peaks={"TIP": (2.0, 0.0, 0.0)},
    )
    nodes = mesh.points[mesh.group("INNER_SIDE").entities[:, 0]]
    np.testing.assert_allclose(sorted(map(tuple, np.round(nodes, 12))), [(0, 1, 0), (1, 0, 0)])
    assert mesh.group("TIP").entities.shape == (1, 1)


def test_groups_are_sorted_and_empty_groups_dropped():
    markers = {"Myocardium": (3, 7), **CUBE_MARKERS, "UNUSED": (2, 99), "R": (1, 50)}
    mesh = assemble(two_cubes(), order=1, markers=markers)
    assert [g.name for g in mesh.groups] == ["X0", "X1", "Y0", "Y1", "Z0", "Z1", "Myocardium"]
    for g in mesh.groups:
        assert g.entities.dtype == np.int64
    assert mesh.points.dtype == np.float64 and mesh.cells.dtype == np.int64


def test_periodic_seam_is_merged():
    """A single block whose map wraps around: the u0 and u1 faces coincide."""

    def ring(u, v, w):
        t = 2 * np.pi * u
        r = 1.0 + v
        return np.stack([r * np.cos(t), r * np.sin(t), w], axis=-1)

    faces = {"v0": "Y0", "v1": "Y1", "w0": "Z0", "w1": "Z1"}
    mesh = assemble([Block(ring, (8, 2, 1), faces)], order=2, markers=CUBE_MARKERS)
    assert len(mesh.points) == (2 * 8) * (2 * 2 + 1) * (2 * 1 + 1)
    assert scaled_jacobians(mesh).min() > 0


def test_merge_points_across_quantisation_boundaries():
    """Points closer than the tolerance merge wherever they fall on the quantisation grid;
    points two tolerances apart in any coordinate stay apart."""
    rng = np.random.default_rng(1)
    tol = 1e-9
    base = rng.uniform(-1.0, 1.0, size=(2000, 3))
    jitter = rng.uniform(-0.4 * tol, 0.4 * tol, size=base.shape)
    points = np.vstack([base, base + jitter, base - jitter])
    unique, inverse = merge_points(points, tol)
    assert len(unique) == len(base)
    np.testing.assert_array_equal(inverse[: len(base)], np.arange(len(base)))
    np.testing.assert_array_equal(inverse[len(base) : 2 * len(base)], np.arange(len(base)))
    np.testing.assert_array_equal(unique, base)  # the first of each cluster represents it

    apart = np.array([[0.0, 0.0, 0.0], [0.0, 2.0 * tol, 0.0], [0.0, 2.0 * tol, 2.0 * tol]])
    unique, inverse = merge_points(apart, tol)
    assert len(unique) == 3


def test_unmatched_interior_face_is_rejected():
    blocks = two_cubes()
    finer = dataclasses.replace(blocks[1], n=(2, 3, 2))
    with pytest.raises(ValueError, match="no marker"):
        assemble([blocks[0], finer], order=1, markers=CUBE_MARKERS)


def test_unlisted_outer_face_is_rejected():
    blocks = two_cubes()
    faces = dict(blocks[0].faces)
    del faces["w1"]
    with pytest.raises(ValueError, match="no marker"):
        assemble(
            [dataclasses.replace(blocks[0], faces=faces), blocks[1]], order=1, markers=CUBE_MARKERS
        )


def test_marked_interior_face_is_rejected():
    blocks = two_cubes()
    faces = {**blocks[0].faces, "u1": "X1"}
    with pytest.raises(ValueError, match="not a boundary facet"):
        assemble(
            [dataclasses.replace(blocks[0], faces=faces), blocks[1]], order=1, markers=CUBE_MARKERS
        )


def test_folded_map_is_rejected():
    def folded(u, v, w):
        return np.stack([u, v, w * (u - 0.5)], axis=-1)

    with pytest.raises(ValueError, match="inverted"):
        assemble([Block(folded, (2, 1, 1), {})], order=1, markers={"V": (3, 1)})


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"markers": {"X0": (2, 1)}}, "dimension 3"),
        ({"markers": {**CUBE_MARKERS, "Other": (3, 8)}}, "dimension 3"),
        ({"markers": {k: v for k, v in CUBE_MARKERS.items() if k != "Z1"}}, "Z1"),
        ({"markers": {**CUBE_MARKERS, "R": (1, 8)}, "ridges": {"R": ("X0", "NOPE")}}, "NOPE"),
        ({"markers": CUBE_MARKERS, "ridges": {"R": ("X0", "Y0")}}, "'R'"),
        ({"markers": CUBE_MARKERS, "peaks": {"P": (0.0, 0.0, 0.0)}}, "'P'"),
        ({"markers": {**CUBE_MARKERS, "P": (1, 8)}, "peaks": {"P": (0.0, 0.0, 0.0)}}, "'P'"),
        ({"markers": CUBE_MARKERS, "order": 3}, "order"),
    ],
)
def test_bad_arguments(kwargs, match):
    kwargs = {"order": 1, **kwargs}
    with pytest.raises(ValueError, match=match):
        assemble(two_cubes(), **kwargs)


def test_bad_blocks():
    good = two_cubes()[0]
    with pytest.raises(ValueError, match="x0"):
        assemble([dataclasses.replace(good, faces={"x0": "X0"})], order=1, markers=CUBE_MARKERS)
    with pytest.raises(ValueError, match="at least one cell"):
        assemble([dataclasses.replace(good, n=(2, 0, 2))], order=1, markers=CUBE_MARKERS)
    with pytest.raises(ValueError, match="same number"):
        quad = Block(quarter_annulus, (2, 2), ANNULUS_FACES)
        assemble([good, quad], order=1, markers=CUBE_MARKERS)
    with pytest.raises(ValueError, match="shape"):
        assemble([dataclasses.replace(good, map=lambda u, v, w: u)], order=1, markers=CUBE_MARKERS)
    with pytest.raises(ValueError, match="block"):
        assemble([], order=1, markers=CUBE_MARKERS)


# --- quality --------------------------------------------------------------------------


def single_cell_mesh(cell_type, points, groups=()):
    points = np.asarray(points, dtype=float)
    cells = np.arange(len(points), dtype=np.int64)[None]
    return Mesh(points=points, cells=cells, cell_type=cell_type, order=1, groups=tuple(groups))


def test_scaled_jacobians_of_regular_simplices_are_one():
    tet = [(1, -1, -1), (1, 1, 1), (-1, 1, -1), (-1, -1, 1)]
    np.testing.assert_allclose(scaled_jacobians(single_cell_mesh("tetrahedron", tet)), 1.0)
    tri = [(0, 0, 0), (1, 0, 0), (0.5, np.sqrt(3) / 2, 0)]
    np.testing.assert_allclose(scaled_jacobians(single_cell_mesh("triangle", tri)), 1.0)
    inverted = [tet[1], tet[0], tet[2], tet[3]]
    np.testing.assert_allclose(scaled_jacobians(single_cell_mesh("tetrahedron", inverted)), -1.0)


def test_scaled_jacobian_of_a_sheared_hexahedron():
    mesh = assemble(
        [Block(lambda u, v, w: np.stack([u + w, v, w], axis=-1), (1, 1, 1), FACES)],
        order=1,
        markers=CUBE_MARKERS,
    )
    np.testing.assert_allclose(scaled_jacobians(mesh), 1 / np.sqrt(2))


def tet_pair(order=1):
    """Two tetrahedra sharing the face (0, 1, 2), with all outer faces marked."""
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)]
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.int64)
    outer = np.array([[0, 1, 3], [1, 2, 3], [0, 2, 3], [0, 1, 4], [1, 2, 4], [0, 2, 4]])
    groups = (
        PhysicalGroup("S", 2, 1, outer),
        PhysicalGroup("V", 3, 2, cells),
    )
    return Mesh(np.asarray(points, float), cells, "tetrahedron", 1, groups)


def test_check_conforming_on_tetrahedra():
    mesh = tet_pair()
    check_conforming(mesh)
    assert scaled_jacobians(mesh).min() > 0
    expected = np.unique(np.sort(mesh.group("S").entities, axis=1), axis=0)
    np.testing.assert_array_equal(boundary_facets(mesh), expected)


def test_check_conforming_finds_violations():
    mesh = tet_pair()
    s, v = mesh.groups
    overlapping = dataclasses.replace(mesh, groups=(s, PhysicalGroup("T", 2, 3, s.entities[:1]), v))
    with pytest.raises(ValueError, match="'S' and 'T'"):
        check_conforming(overlapping)

    repeated = dataclasses.replace(mesh, cells=np.array([[0, 1, 2, 3], [0, 2, 2, 4]]))
    with pytest.raises(ValueError, match="repeats"):
        check_conforming(repeated)

    triple = dataclasses.replace(mesh, cells=np.array([[0, 1, 2, 3], [0, 2, 1, 4], [0, 1, 2, 4]]))
    with pytest.raises(ValueError, match="3 cells"):
        check_conforming(triple)


def test_check_conforming_finds_mismatched_higher_order_nodes():
    mesh = assemble(two_cubes((1, 1, 1)), order=2, markers=CUBE_MARKERS)
    cells = mesh.cells.copy()
    # Give the second cell its own copy of the centre node of the shared face x = 1.
    shared = 22  # gmsh hexahedron node at the u0 face centre, offset (0, 1, 1)
    points = np.vstack([mesh.points, mesh.points[cells[1, shared]]])
    cells[1, shared] = len(points) - 1
    broken = dataclasses.replace(mesh, points=points, cells=cells)
    with pytest.raises(ValueError, match="higher-order"):
        check_conforming(broken)


# --- Review fixes -------------------------------------------------------------------------


def test_left_handed_2d_map_is_flipped():
    def mirrored(u, v):
        return np.stack([u, -v, np.zeros_like(u)], axis=-1)  # y in [-1, 0], left-handed

    markers = {"X0": (1, 1), "X1": (1, 2), "Y0": (1, 3), "Y1": (1, 4), "Domain": (2, 5)}
    faces = {"u0": "X0", "u1": "X1", "v0": "Y0", "v1": "Y1"}
    for order in (1, 2):
        mesh = assemble([Block(mirrored, (3, 2), faces)], order=order, markers=markers)
        assert scaled_jacobians(mesh).min() > 0
        np.testing.assert_array_equal(mesh.points[mesh.group("Y0").entities][..., 1], 0.0)
        np.testing.assert_array_equal(mesh.points[mesh.group("Y1").entities][..., 1], -1.0)


@pytest.mark.parametrize("between", [("X0", "X0"), ("X0", "Y0", "Z0"), ("X0",)])
def test_ridge_needs_two_different_markers(between):
    markers = {**CUBE_MARKERS, "R": (1, 8)}
    with pytest.raises(ValueError, match="ridge 'R'"):
        assemble(two_cubes(), order=1, markers=markers, ridges={"R": between})


def test_empty_ridge_is_an_error():
    markers = {**CUBE_MARKERS, "R": (1, 8)}
    with pytest.raises(ValueError, match="ridge 'R' between 'X0' and 'X1'"):
        assemble(two_cubes(), order=1, markers=markers, ridges={"R": ("X0", "X1")})


def test_unmarked_boundary_facet_error_names_its_centroid():
    blocks = two_cubes((1, 1, 1))
    faces = {k: v for k, v in blocks[0].faces.items() if k != "u0"}
    with pytest.raises(ValueError, match=r"at \[0\.0, 0\.5, 0\.5\] has no marker"):
        assemble(
            [dataclasses.replace(blocks[0], faces=faces), blocks[1]], order=1, markers=CUBE_MARKERS
        )


@pytest.mark.parametrize(
    "length, size", [(np.inf, 1.0), (np.nan, 1.0), (1.0, np.inf), (1.0, np.nan)]
)
def test_cells_along_rejects_non_finite(length, size):
    with pytest.raises(ValueError, match="finite"):
        cells_along(length, size)


@pytest.mark.parametrize("n", [(2.0, 2, 2), (2.5, 2, 2), (True, 2, 2)])
def test_block_needs_integer_cell_counts(n):
    block = dataclasses.replace(two_cubes()[0], n=n)
    with pytest.raises(ValueError, match="integer"):
        assemble([block], order=1, markers=CUBE_MARKERS)


def test_block_accepts_numpy_integer_cell_counts():
    blocks = [dataclasses.replace(b, n=tuple(np.int64(2) for _ in range(3))) for b in two_cubes()]
    assert len(assemble(blocks, order=1, markers=CUBE_MARKERS).cells) == 16
