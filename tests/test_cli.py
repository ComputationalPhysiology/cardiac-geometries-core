import importlib.util
from pathlib import Path
import pytest
from cardiac_geometries_core import cli
from click.testing import CliRunner

needs_gmsh = pytest.mark.skipif(
    importlib.util.find_spec("gmsh") is None, reason="These cases run gmsh, which is not installed"
)


@needs_gmsh
@pytest.mark.parametrize(
    "script",
    [
        cli.cylinder,
        cli.cylinder_racetrack,
        cli.cylinder_D_shaped,
        cli.slab,
        cli.slab_in_bath,
        cli.lv_ellipsoid,
        cli.lv_ellipsoid_2D,
        cli.biv_ellipsoid,
        cli.cylinder_elliptical,
    ],
    ids=[
        "cylinder",
        "cylinder_racetrack",
        "cylinder_D_shaped",
        "slab",
        "slab_in_bath",
        "lv_ellipsoid",
        "lv_ellipsoid_2D",
        "biv_ellipsoid",
        "cylinder_elliptical",
    ],
)
def test_script(script, tmp_path: Path):
    runner = CliRunner()
    path = tmp_path.with_suffix(".msh")
    res = runner.invoke(script, [path.as_posix()])
    assert res.exit_code == 0
    assert path.is_file()


@needs_gmsh
@pytest.mark.parametrize(
    "mode",
    [
        "d_shaped",
        "racetrack",
    ],
)
def test_cylinder_cut(mode: str, tmp_path: Path):
    runner = CliRunner()
    path = tmp_path.with_suffix(".msh")
    res = runner.invoke(cli.cylinder_cut, ["--mode", mode, path.as_posix()])
    assert res.exit_code == 0
    assert path.is_file()


@needs_gmsh
def test_cylinders_with_roof_and_floor(tmp_path: Path):
    runner = CliRunner()
    path = tmp_path.with_suffix(".msh")
    res = runner.invoke(
        cli.cylinder,
        [
            "--ri",
            "10.0",
            "--ro",
            "15.0",
            "--height",
            "40.0",
            "--floor-thickness",
            "5.0",
            "--roof-thickness",
            "5.0",
            path.as_posix(),
        ],
    )
    assert res.exit_code == 0
    assert path.is_file()


def element_orders(path: Path) -> set[int]:
    """Return the orders of the elements of highest dimension in the mesh file"""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.merge(path.as_posix())
        dim = max(d for d, _ in gmsh.model.getEntities())
        element_types, _, _ = gmsh.model.mesh.getElements(dim)
        return {gmsh.model.mesh.getElementProperties(t)[2] for t in element_types}
    finally:
        gmsh.finalize()


@needs_gmsh
@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize(
    "script",
    [
        cli.cylinder,
        cli.cylinder_racetrack,
        cli.cylinder_D_shaped,
        cli.slab,
        cli.slab_in_bath,
        cli.lv_ellipsoid,
        cli.lv_ellipsoid_2D,
        cli.biv_ellipsoid,
        cli.cylinder_elliptical,
    ],
    ids=[
        "cylinder",
        "cylinder_racetrack",
        "cylinder_D_shaped",
        "slab",
        "slab_in_bath",
        "lv_ellipsoid",
        "lv_ellipsoid_2D",
        "biv_ellipsoid",
        "cylinder_elliptical",
    ],
)
def test_script_higher_order(script, order, tmp_path: Path):
    runner = CliRunner()
    path = tmp_path.with_suffix(".msh")
    # the numpy backend makes orders 1 and 2 only
    numpy_default = (
        cli.slab,
        cli.cylinder,
        cli.cylinder_elliptical,
        cli.cylinder_racetrack,
        cli.cylinder_D_shaped,
    )
    mesh_backend = ["--mesh-backend", "gmsh"] if script in numpy_default and order > 2 else []
    res = runner.invoke(script, ["--order", str(order), *mesh_backend, path.as_posix()])
    assert res.exit_code == 0
    assert element_orders(path) == {order}


@pytest.mark.parametrize(
    "script",
    [
        cli.slab,
        cli.cylinder,
        cli.cylinder_elliptical,
        cli.cylinder_racetrack,
        cli.cylinder_D_shaped,
        cli.cylinder_cut,
        cli.lv_ellipsoid,
    ],
    ids=[
        "slab",
        "cylinder",
        "cylinder_elliptical",
        "cylinder_racetrack",
        "cylinder_D_shaped",
        "cylinder_cut",
        "lv_ellipsoid",
    ],
)
def test_cli_cell_type_option(script, tmp_path: Path):
    path = tmp_path / "out.msh"
    res = CliRunner().invoke(script, [path.as_posix(), "--cell-type", "hex"])
    assert res.exit_code == 0, res.output
    # $Elements lines: id type ntags tags... nodes. Types 15 point, 1 line, 3 quad, 5 hex.
    lines = path.read_text().split("$Elements\n")[1].split("$EndElements")[0].splitlines()[1:]
    cell_types = {int(line.split()[1]) for line in lines} - {15, 1}  # the LV's points, rings
    assert cell_types == {3, 5}  # quadrilateral boundary facets and hexahedra, no tetrahedra


def test_cli_cell_type_short_names(tmp_path: Path):
    path = tmp_path / "out.msh"
    res = CliRunner().invoke(cli.slab, [path.as_posix(), "--cell-type", "tet"])
    assert res.exit_code == 0, res.output
    lines = path.read_text().split("$Elements\n")[1].split("$EndElements")[0].splitlines()[1:]
    assert {int(line.split()[1]) for line in lines} == {2, 4}  # triangles and tetrahedra
    # the CLI takes only the short names; the Python API takes the full ones
    res = CliRunner().invoke(cli.slab, [path.as_posix(), "--cell-type", "hexahedron"])
    assert res.exit_code != 0
    assert "'tet'" in res.output and "'hex'" in res.output


def test_cli_lv_2D_quadrilaterals(tmp_path: Path):
    path = tmp_path / "out.msh"
    res = CliRunner().invoke(
        cli.lv_ellipsoid_2D, [path.as_posix(), "--cell-type", "hex", "--order", "2"]
    )
    assert res.exit_code == 0, res.output
    lines = path.read_text().split("$Elements\n")[1].split("$EndElements")[0].splitlines()[1:]
    # points, 3-node lines and 9-node quadrilaterals: no triangles
    assert {int(line.split()[1]) for line in lines} == {15, 8, 10}
    res = CliRunner().invoke(
        cli.lv_ellipsoid_2D, [path.as_posix(), "--cell-type", "hex", "--mesh-backend", "gmsh"]
    )
    assert isinstance(res.exception, SystemExit) and "numpy" in res.output


@pytest.mark.parametrize(
    "args, message",
    [
        (["--cell-type", "hex", "--mesh-backend", "gmsh"], "numpy"),
        (["--order", "3"], "gmsh"),
    ],
    ids=["hexahedron-gmsh", "numpy-order-3"],
)
def test_slab_cli_clean_errors(args, message, tmp_path: Path):
    res = CliRunner().invoke(cli.slab, [(tmp_path / "out.msh").as_posix(), *args])
    assert res.exit_code != 0
    assert isinstance(res.exception, SystemExit)  # a usage error, not a traceback
    assert message in res.output


@needs_gmsh
def test_slab_in_bath_cli_prints_deprecation(tmp_path: Path):
    result = CliRunner().invoke(
        cli.slab_in_bath, [str(tmp_path / "b.msh"), "--dx", "0.2", "--bz", "0.2"]
    )
    assert result.exit_code == 0, result.output
    assert "slab_in_bath is deprecated and will be removed" in result.output


def test_biv_ellipsoid_cli_hex(tmp_path: Path):
    res = CliRunner().invoke(cli.biv_ellipsoid, ["--cell-type", "hex", str(tmp_path / "b.msh")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "b.msh").is_file()
