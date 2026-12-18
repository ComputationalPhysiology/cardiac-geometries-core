"""The gmsh session handling, the fallback for a gmsh without Netgen, and the BiV's markers."""

import os
import sys

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

import cardiac_geometries_core as cgc
from cardiac_geometries_core import utils

# Coarse calls of every function that runs gmsh itself
COARSE = {
    "lv_ellipsoid": {"psize_ref": 0.02},
    "lv_ellipsoid_2D": {},
    "slab": {"dx": 3.0, "mesh_backend": "gmsh"},
    "slab_in_bath": {"dx": 0.1},
    "biv_ellipsoid": {"char_length": 0.8},
    "cylinder": {"verbose": False, "mesh_backend": "gmsh"},
    "cylinder_racetrack": {"verbose": False, "char_length": 5.0, "mesh_backend": "gmsh"},
    "cylinder_D_shaped": {"verbose": False, "char_length": 5.0, "mesh_backend": "gmsh"},
    "cylinder_cut": {"verbose": False, "char_length": 8.0, "mesh_backend": "gmsh"},
    "cylinder_elliptical": {"verbose": False, "mesh_backend": "gmsh"},
}


def _read(path):
    """Physical groups {(dim, tag): name}, node coordinates by tag, and the element types."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.open(str(path))
        groups = {
            (d, t): gmsh.model.getPhysicalName(d, t) for d, t in gmsh.model.getPhysicalGroups()
        }
        tags, x, _ = gmsh.model.mesh.getNodes()
        nodes = np.zeros((int(tags.max()) + 1, 3))
        nodes[tags.astype(np.int64)] = x.reshape(-1, 3)
        types = set(gmsh.model.mesh.getElementTypes())
        triangles = {}
        for d, t in gmsh.model.getPhysicalGroups(2):
            tri = [
                gmsh.model.mesh.getElementsByType(2, e)[1].reshape(-1, 3)
                for e in gmsh.model.getEntitiesForPhysicalGroup(d, t)
            ]
            triangles[gmsh.model.getPhysicalName(d, t)] = np.vstack(tri).astype(np.int64)
        tets = gmsh.model.mesh.getElementsByType(4)[1].reshape(-1, 4).astype(np.int64)
    finally:
        gmsh.finalize()
    return groups, nodes, types, triangles, tets


# biv_ellipsoid doesn't optimize with Netgen, so it has nothing to warn about
NETGEN_WARNS = sorted(set(COARSE) - {"biv_ellipsoid"})


@pytest.mark.filterwarnings("ignore:slab_in_bath is deprecated:DeprecationWarning")
@pytest.mark.parametrize("name", NETGEN_WARNS)
def test_without_netgen_warns_and_meshes(name, tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "has_netgen", lambda: False)
    with pytest.warns(RuntimeWarning, match="without Netgen") as record:
        path = getattr(cgc, name)(mesh_name=tmp_path / "mesh.msh", **COARSE[name])
    # the warning points at the caller's code, not at the package
    assert {w.filename for w in record if "without Netgen" in str(w.message)} == {__file__}
    assert not gmsh.isInitialized()
    _, nodes, types, _, _ = _read(path)
    assert len(nodes) > 1
    assert types & {2, 4}  # triangles (2D) or tetrahedra


def test_has_netgen_reads_build_options():
    gmsh.initialize()
    try:
        expected = "Netgen" in gmsh.option.getString("General.BuildOptions")
        assert utils.has_netgen() == expected
    finally:
        gmsh.finalize()


def test_failed_call_finalizes_gmsh(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("meshing failed")

    with monkeypatch.context() as m:
        m.setattr(gmsh.model.mesh, "generate", fail)
        with pytest.raises(RuntimeError, match="meshing failed"):
            cgc.slab(mesh_name=tmp_path / "failed.msh", dx=3.0, mesh_backend="gmsh")
    assert not gmsh.isInitialized()
    # lv_ellipsoid used to fail after a failed call, building into the half-built model
    path = cgc.lv_ellipsoid(mesh_name=tmp_path / "lv.msh", psize_ref=0.02)
    assert 4 in _read(path)[2]


def test_keeps_the_callers_gmsh_session(tmp_path, monkeypatch):
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("mine")
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        models = gmsh.model.list()  # with gmsh's unnamed default model

        cgc.slab(mesh_name=tmp_path / "slab.msh", dx=3.0, mesh_backend="gmsh")
        cgc.lv_ellipsoid(mesh_name=tmp_path / "lv.msh", psize_ref=0.02)
        assert gmsh.isInitialized()
        assert gmsh.model.list() == models
        assert gmsh.model.getCurrent() == "mine"
        assert gmsh.model.getEntities(3) == [(3, 1)]

        # also when the call fails
        def fail(*args, **kwargs):
            raise RuntimeError("meshing failed")

        with monkeypatch.context() as m:
            m.setattr(gmsh.model.mesh, "generate", fail)
            with pytest.raises(RuntimeError, match="meshing failed"):
                cgc.cylinder(mesh_name=tmp_path / "failed.msh", verbose=False, mesh_backend="gmsh")
        assert gmsh.model.list() == models
        assert gmsh.model.getEntities(3) == [(3, 1)]
    finally:
        gmsh.finalize()


def test_caller_model_with_the_same_name_is_kept(tmp_path):
    """A caller's current model named like the generator's model ("Slab") stays current and
    unchanged; before, the generator's model was left behind as the current model."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("Slab")
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        models = gmsh.model.list()

        cgc.slab(mesh_name=tmp_path / "slab.msh", dx=3.0, mesh_backend="gmsh")
        assert gmsh.model.list() == models
        assert gmsh.model.getCurrent() == "Slab"
        assert gmsh.model.getEntities(3) == [(3, 1)]
        assert gmsh.model.occ.getEntities(3) == [(3, 1)]
    finally:
        gmsh.finalize()


def test_caller_options_are_kept_and_not_used(tmp_path):
    """The generator neither changes the caller's options nor uses them."""
    standalone = _read(cgc.slab(mesh_name=tmp_path / "standalone.msh", dx=3.0, mesh_backend="gmsh"))

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 3)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.MeshSizeFactor", 0.5)
        names = [
            "General.Verbosity",
            "General.Terminal",
            "Mesh.ElementOrder",
            "Mesh.MeshSizeFactor",
            "Mesh.MeshSizeMin",
            "Mesh.MeshSizeMax",
            "Mesh.Optimize",
            "Mesh.OptimizeNetgen",
        ]
        before = {name: gmsh.option.getNumber(name) for name in names}

        path = cgc.slab(
            mesh_name=tmp_path / "nested.msh", dx=3.0, verbose=False, mesh_backend="gmsh"
        )
        assert {name: gmsh.option.getNumber(name) for name in names} == before
    finally:
        gmsh.finalize()

    nested = _read(path)
    assert nested[2] == standalone[2]  # first order elements, as without the caller's options
    assert len(nested[1]) == len(standalone[1])


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts /proc/self/fd")
def test_temporary_mesh_name_closes_its_file():
    def open_files():
        return len(os.listdir("/proc/self/fd"))

    before = open_files()
    paths = [utils.handle_mesh_name() for _ in range(20)]
    try:
        assert open_files() == before
    finally:
        for path in paths:
            path.unlink(missing_ok=True)


BIV_DEFAULTS = {
    "base_cut_z": 1.0,
    "rv_wall_thickness": 0.4,
    "lv_wall_thickness": 0.5,
    "rv_offset_x": 1.0,
    "lv_radius_x": 2.2,
    "lv_radius_y": 2.2,
    "lv_radius_z": 4.5,
    "rv_radius_x": 3.2,
    "rv_radius_y": 2.3,
    "rv_radius_z": 4.3,
}


def _biv_surface(points, p):
    """The marker each triangle (three nodes) should have, from the geometry alone."""
    lv_outer = np.array([p["lv_radius_x"], p["lv_radius_y"], p["lv_radius_z"]])
    rv_outer = np.array([p["rv_radius_x"], p["rv_radius_y"], p["rv_radius_z"]])
    rv_center = np.array([p["rv_offset_x"], 0.0, 0.0])

    def level(center, radii):
        return (((points - center) / radii) ** 2).sum(axis=-1)

    on = {
        "LV": np.abs(level(0.0, lv_outer - p["lv_wall_thickness"]) - 1).max(axis=1),
        "RV": np.abs(level(rv_center, rv_outer - p["rv_wall_thickness"]) - 1).max(axis=1),
        "LV_OUTER": np.abs(level(0.0, lv_outer) - 1).max(axis=1),
        "EPI": np.abs(level(rv_center, rv_outer) - 1).max(axis=1),
    }
    names = np.array(list(on))
    distance = np.vstack(list(on.values()))
    closest = names[np.argmin(distance, axis=0)]
    base = np.all(np.abs(points[:, :, 2] - p["base_cut_z"]) < 1e-6, axis=1)
    assert (
        distance.min(axis=0)[~base].max(initial=0.0) < 1e-2
    )  # every other triangle is on an ellipsoid
    inside_rv = level(rv_center, rv_outer).mean(axis=1) < 1
    expected = np.where(closest == "LV_OUTER", np.where(inside_rv, "RV", "EPI"), closest)
    return np.where(base, "BASE", expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"rv_offset_x": 0.5},
        {"rv_offset_x": 0.8},
        {"rv_offset_x": 0.95},
        {"rv_offset_x": 2.0},
        {"base_cut_z": 0.0},
        {"lv_radius_x": 2.5, "lv_radius_y": 2.5, "rv_offset_x": 1.5},
    ],
)
def test_biv_marks_every_surface_correctly(kwargs, tmp_path):
    """Every boundary triangle is marked, and with the surface it lies on: before, some offsets
    left the LV endocardium unmarked, or marked the RV side of the septum as EPI."""
    path = cgc.biv_ellipsoid(mesh_name=tmp_path / "biv.msh", char_length=0.8, **kwargs)
    groups, nodes, _, triangles, tets = _read(path)
    assert groups == {
        (2, 1): "EPI",
        (2, 2): "BASE",
        (2, 3): "LV",
        (2, 4): "RV",
        (3, 1): "Myocardium",
    }

    faces = np.sort(tets[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1)
    unique, count = np.unique(faces, axis=0, return_counts=True)
    boundary = {tuple(f) for f in unique[count == 1]}
    marked = {tuple(f) for tri in triangles.values() for f in np.sort(tri, axis=1)}
    assert boundary == marked

    p = {**BIV_DEFAULTS, **kwargs}
    for name, tri in triangles.items():
        expected = _biv_surface(nodes[tri], p)
        assert set(expected) == {name}, (
            f"{name}: {dict(zip(*np.unique(expected, return_counts=True)))}"
        )
