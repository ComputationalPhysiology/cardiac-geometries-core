"""The ``mesh_backend`` argument and the numpy backend's order limit."""

import inspect

import pytest
from click.testing import CliRunner

import cardiac_geometries_core as cgc
from cardiac_geometries_core import cli, utils

GENERATORS = [
    "slab",
    "cylinder",
    "cylinder_racetrack",
    "cylinder_D_shaped",
    "cylinder_cut",
    "cylinder_elliptical",
    "prolate_lv_ellipsoid_flat_base",
    "prolate_lv_ellipsoid",
    "create_benchmark_geometry_land15",
    "lv_ellipsoid_flat_base",
    "lv_ellipsoid",
    "lv_ellipsoid_2D",
    "biv_ellipsoid",
]


@pytest.mark.parametrize("name", GENERATORS)
def test_generators_take_mesh_backend(name):
    parameters = inspect.signature(getattr(cgc, name)).parameters
    assert "mesh_backend" in parameters
    assert "backend" not in parameters


@pytest.mark.parametrize("order", [0, 3, 4])
@pytest.mark.parametrize("default", ["numpy", "gmsh"])
def test_numpy_backend_rejects_orders_other_than_1_and_2(order, default):
    with pytest.raises(ValueError, match="order 1 or 2"):
        utils.resolve_mesh_backend("tetrahedron", "numpy", default, tdim=3, order=order)


@pytest.mark.parametrize("order", [3, 4])
def test_numpy_default_rejects_order_3_and_up(order, tmp_path):
    # the slab and the cylinders use numpy by default; hexahedra always do
    with pytest.raises(ValueError, match="order 1 or 2"):
        cgc.slab(tmp_path / "slab.msh", order=order)
    with pytest.raises(ValueError, match="order 1 or 2"):
        cgc.cylinder(tmp_path / "cylinder.msh", order=order)
    with pytest.raises(ValueError, match="order 1 or 2"):
        cgc.lv_ellipsoid(tmp_path / "lv.msh", order=order, cell_type="hexahedron")
    assert not list(tmp_path.iterdir())


def test_cli_numpy_order_3_is_a_usage_error(tmp_path):
    res = CliRunner().invoke(cli.slab, ["--order", "3", (tmp_path / "slab.msh").as_posix()])
    assert res.exit_code == 2
    assert "order 1 or 2" in res.output
    assert "--mesh-backend gmsh" in res.output or "mesh_backend='gmsh'" in res.output


def msh_groups(path):
    """The physical groups of a .msh file: {(name, dim, tag)}."""
    lines = path.read_text().splitlines()
    start = lines.index("$PhysicalNames")
    groups = set()
    for line in lines[start + 2 : lines.index("$EndPhysicalNames")]:
        dim, tag, name = line.split(maxsplit=2)
        groups.add((name.strip('"'), int(dim), int(tag)))
    return groups


def test_biv_ellipsoid_hex_writes_msh(tmp_path):
    path = cgc.biv_ellipsoid(tmp_path / "biv.msh", cell_type="hexahedron")
    assert msh_groups(path) == {
        ("EPI", 2, 1),
        ("BASE", 2, 2),
        ("LV", 2, 3),
        ("RV", 2, 4),
        ("Myocardium", 3, 1),
    }


def test_biv_ellipsoid_hex_with_gmsh_backend_raises():
    with pytest.raises(ValueError, match="needs mesh_backend='numpy'"):
        cgc.biv_ellipsoid("x.msh", cell_type="hexahedron", mesh_backend="gmsh")
