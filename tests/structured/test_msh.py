import itertools

import numpy as np
import pytest

from cardiac_geometries_core.structured import Mesh, PhysicalGroup, write_msh
from cardiac_geometries_core.structured.mesh import (
    GRID_NODE_OFFSETS,
    SIMPLEX_EDGES,
)

BUMP = 0.1


def two_hexes(order=1, bump=0.0):
    """Two unit hexahedra side by side (x in [0, 2]); at order 2 the face-centre node of
    the x=0 face is moved by ``-bump`` in x."""
    offsets = GRID_NODE_OFFSETS[("hexahedron", order)]
    nx, ny = 2 * order + 1, order + 1
    ids = {}
    points = []
    for i, j, k in itertools.product(range(nx), range(ny), range(ny)):
        ids[(i, j, k)] = len(points)
        points.append((i / order, j / order, k / order))
    points = np.array(points, dtype=float)
    if order == 2:
        points[ids[(0, 1, 1)], 0] -= bump
    cells = np.array(
        [[ids[(order * c + a, b, d)] for a, b, d in offsets] for c in range(2)],
        dtype=np.int64,
    )
    facet_offsets = GRID_NODE_OFFSETS[("quadrilateral", order)]
    facet = np.array([[ids[(0, b, d)] for b, d in facet_offsets]], dtype=np.int64)
    groups = (
        PhysicalGroup("X0", 2, 1, facet),
        PhysicalGroup("VOLUME", 3, 5, cells),
    )
    return Mesh(points, cells, "hexahedron", order, groups)


def test_group_lookup_lists_names():
    mesh = two_hexes()
    assert mesh.tdim == 3
    assert mesh.group("X0").tag == 1
    with pytest.raises(KeyError, match="VOLUME"):
        mesh.group("nope")


def test_write_msh_rejects_wrong_node_count(tmp_path):
    mesh = two_hexes()
    bad = Mesh(
        mesh.points,
        mesh.cells,
        "hexahedron",
        1,
        (PhysicalGroup("X0", 2, 1, np.zeros((1, 3), dtype=np.int64)),) + mesh.groups[1:],
    )
    with pytest.raises(ValueError, match="X0"):
        write_msh(bad, tmp_path / "bad.msh")


def test_write_msh_skips_empty_groups(tmp_path):
    mesh = two_hexes()
    empty = PhysicalGroup("EMPTY", 2, 9, np.zeros((0, 4), dtype=np.int64))
    path = write_msh(
        Mesh(mesh.points, mesh.cells, "hexahedron", 1, mesh.groups + (empty,)), tmp_path / "m.msh"
    )
    text = path.read_text()
    assert "EMPTY" not in text
    assert text.splitlines()[1] == "2.2 0 8"


def test_write_msh_reads_in_gmsh(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    path = write_msh(two_hexes(), tmp_path / "two.msh")
    gmsh.initialize(["-v", "0"])
    try:
        gmsh.open(str(path))
        assert gmsh.model.getPhysicalGroups() == [(2, 1), (3, 5)]
        assert gmsh.model.getPhysicalName(2, 1) == "X0"
        assert gmsh.model.getPhysicalName(3, 5) == "VOLUME"
        types, tags, _ = gmsh.model.mesh.getElements()
        counts = {int(t): len(tag) for t, tag in zip(types, tags)}
        assert counts == {3: 1, 5: 2}
    finally:
        gmsh.finalize()


def read_dolfinx(path):
    pytest.importorskip("dolfinx")
    from mpi4py import MPI

    from dolfinx.io import gmsh as dgmsh

    return dgmsh.read_from_msh(str(path), MPI.COMM_WORLD, 0, gdim=3)


def volume(mesh):
    import ufl
    from mpi4py import MPI

    from dolfinx import fem

    dx = ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": 8})
    one = fem.Constant(mesh, 1.0)
    return mesh.comm.allreduce(fem.assemble_scalar(fem.form(one * dx)), op=MPI.SUM)


def test_write_msh_reads_in_dolfinx(tmp_path):
    path = write_msh(two_hexes(), tmp_path / "two.msh")
    mesh, cell_tags, facet_tags = read_dolfinx(path)[:3]
    assert mesh.topology.cell_name() == "hexahedron"
    assert abs(volume(mesh) - 2.0) < 1e-12
    assert len(facet_tags.find(1)) == 1
    assert len(cell_tags.find(5)) == 2


def test_write_msh_second_order_volume(tmp_path):
    # Moving the face-centre node of the x=0 face outward by BUMP adds
    # BUMP * integral of (1 - xi^2)(1 - eta^2) over the unit-square face = BUMP * 4/9.
    path = write_msh(two_hexes(order=2, bump=BUMP), tmp_path / "two2.msh")
    mesh = read_dolfinx(path)[0]
    assert mesh.geometry.cmaps[0].degree == 2
    assert abs(volume(mesh) - (2.0 + 4.0 * BUMP / 9.0)) < 1e-10


def test_node_tables_shapes():
    for (kind, order), offsets in GRID_NODE_OFFSETS.items():
        assert len(set(offsets)) == len(offsets)
        assert all(0 <= o <= order for off in offsets for o in off)
    assert len(GRID_NODE_OFFSETS[("hexahedron", 2)]) == 27
    assert len(GRID_NODE_OFFSETS[("quadrilateral", 2)]) == 9
    assert len(GRID_NODE_OFFSETS[("line", 2)]) == 3
    assert SIMPLEX_EDGES["tetrahedron"] == ((0, 1), (1, 2), (2, 0), (3, 0), (3, 2), (3, 1))
    assert SIMPLEX_EDGES["triangle"] == ((0, 1), (1, 2), (2, 0))


GMSH_TYPES = {
    ("line", 1): 1,
    ("line", 2): 8,
    ("quadrilateral", 1): 3,
    ("quadrilateral", 2): 10,
    ("hexahedron", 1): 5,
    ("hexahedron", 2): 12,
}


@pytest.mark.parametrize("key", sorted(GMSH_TYPES))
def test_grid_tables_match_gmsh_reference_nodes(key):
    gmsh = pytest.importorskip("gmsh")
    kind, order = key
    gmsh.initialize(["-v", "0"])
    try:
        _, dim, _, n, local, _ = gmsh.model.mesh.getElementProperties(GMSH_TYPES[key])
    finally:
        gmsh.finalize()
    reference = np.array(local).reshape(n, dim)
    # gmsh reference coordinates run over [-1, 1]; offsets over {0..order}
    expected = np.rint((reference + 1.0) * order / 2.0).astype(int)
    assert np.array_equal(expected, np.array(GRID_NODE_OFFSETS[key]))


@pytest.mark.parametrize("kind", ["triangle", "tetrahedron"])
def test_simplex_edges_match_gmsh_reference_nodes(kind):
    gmsh = pytest.importorskip("gmsh")
    gmsh_type = {"triangle": 9, "tetrahedron": 11}[kind]
    gmsh.initialize(["-v", "0"])
    try:
        _, dim, _, n, local, _ = gmsh.model.mesh.getElementProperties(gmsh_type)
    finally:
        gmsh.finalize()
    ref = np.array(local).reshape(n, dim)
    corners = ref[: dim + 1]
    for e, (a, b) in enumerate(SIMPLEX_EDGES[kind]):
        assert np.allclose(ref[dim + 1 + e], 0.5 * (corners[a] + corners[b]))
