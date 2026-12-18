import pytest

import cardiac_geometries_core as cgc

gmsh = pytest.importorskip("gmsh")


def test_lv_prolate_flat_base(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    cgc.prolate_lv_ellipsoid_flat_base(mesh_path)


def test_lv_2D(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    cgc.lv_ellipsoid_2D(mesh_path)


def test_lv_prolate(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    cgc.prolate_lv_ellipsoid(mesh_path)


def test_lv_flat_base(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    cgc.lv_ellipsoid_flat_base(mesh_path)


def test_lv_simple(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    cgc.lv_ellipsoid(mesh_path, psize_ref=0.05)


def test_create_benchmark_geometry_land15(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    cgc.create_benchmark_geometry_land15(mesh_name=mesh_path)


def test_slab(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    cgc.slab(mesh_name=mesh_path, mesh_backend="gmsh")


def test_biv_ellipsoid(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    cgc.biv_ellipsoid(mesh_name=mesh_path)


def test_cylinder(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    cgc.cylinder(mesh_name=mesh_path, mesh_backend="gmsh")


def test_invalid_order(tmp_path):
    mesh_path = tmp_path.with_suffix(".msh")
    with pytest.raises(ValueError, match="at least 1"):
        cgc.slab(mesh_name=mesh_path, order=0, mesh_backend="gmsh")


def test_invalid_order_numpy(tmp_path):
    with pytest.raises(ValueError, match="order"):
        cgc.slab(mesh_name=tmp_path / "slab.msh", order=0)


def test_slab_in_bath_deprecated(tmp_path):
    with pytest.warns(
        DeprecationWarning, match="slab_in_bath is deprecated and will be removed"
    ) as record:
        cgc.slab_in_bath(tmp_path / "bath.msh", dx=0.2, bz=0.2)
    assert record[0].filename == __file__, "the warning should point at the caller"
