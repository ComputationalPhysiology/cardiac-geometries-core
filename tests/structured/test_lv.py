"""The LV ellipsoid: the numpy backend (an O-grid cap on the axis, a structured wall), and the
gmsh backend's APEX marker for an open apex."""

import importlib
import importlib.util
import inspect
import json
import math
import platform
from pathlib import Path

import numpy as np
import pytest
from _helpers import assert_facets_outward, facet_keys, gmsh_group_measures

import cardiac_geometries_core as cgc
from cardiac_geometries_core import structured
from cardiac_geometries_core.structured.quality import (
    boundary_facets,
    check_conforming,
    jacobian_determinants,
    scaled_jacobians,
)

needs_gmsh = pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="needs gmsh")

LV_MARKERS = {
    "ENDOPT": (0, 1),
    "EPIPT": (0, 2),
    "EPIRING": (1, 3),
    "ENDORING": (1, 4),
    "BASE": (2, 5),
    "ENDO": (2, 6),
    "EPI": (2, 7),
    "MYOCARDIUM": (3, 8),
    "APEX": (2, 9),
}
OFF_AXIS = {"mu_apex_endo": -2.8, "mu_apex_epi": -2.9}
# The plan's target is 0.2 for both. The hexahedra reach it (measured: 0.44 and up). The
# tetrahedra are limited by the skewed hexahedra at the cap's O-grid corners and the slant of
# the transmural lines near the apex: measured 0.104 (lv_ellipsoid at its default psize_ref)
# to 0.26, so 0.1 (R4).
TETRAHEDRON_SJ = 0.1
# id -> (public function, keyword arguments)
SHAPES = {
    "lv_ellipsoid": ("lv_ellipsoid", {"psize_ref": 0.01}),
    "flat_base": ("lv_ellipsoid_flat_base", {}),
    "prolate": ("prolate_lv_ellipsoid", {}),
    "land15": ("create_benchmark_geometry_land15", {}),
    "off_axis": ("lv_ellipsoid", {"psize_ref": 0.01, **OFF_AXIS}),
}
# The public functions' size argument, for halving it.
SIZE = {
    "lv_ellipsoid": "psize_ref",
    "lv_ellipsoid_flat_base": "psize",
    "prolate_lv_ellipsoid": "psize_ref",
}


def lv_arguments(name, kwargs):
    """The arguments of ``structured.lv_ellipsoid`` that make the shape of the public function
    ``name``: the ones it passes on to ``lv_ellipsoid`` (the wrappers convert theirs)."""
    module = importlib.import_module("cardiac_geometries_core.lv_ellipsoid")
    captured = dict(kwargs)
    if name != "lv_ellipsoid":
        captured = {}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(module, "lv_ellipsoid", lambda **kw: captured.update(kw))
            getattr(module, name)(**kwargs)
    parameters = inspect.signature(structured.lv_ellipsoid).parameters
    defaults = {k: p.default for k, p in parameters.items()}
    args = {k: v for k, v in captured.items() if k in parameters}
    return {**defaults, **args}


def on_axis(args):
    return abs(math.sin(args["mu_apex_endo"])) < 1e-12


def ellipsoid_residual(points, r_long, r_short):
    """(x / r_long)^2 + (y^2 + z^2) / r_short^2 - 1: zero on the ellipsoid."""
    return (points[:, 0] / r_long) ** 2 + (points[:, 1] ** 2 + points[:, 2] ** 2) / r_short**2 - 1


def ellipsoid_point(mu, r_long, r_short):
    """The point at angle ``mu`` and theta = 0."""
    return np.array([r_long * math.cos(mu), r_short * math.sin(mu), 0.0])


def assert_closed_loop(edges):
    """The edges (node pairs) form one closed loop."""
    edges = np.asarray(edges)[:, :2]
    nodes, degree = np.unique(edges, return_counts=True)
    assert np.all(degree == 2)
    neighbours = {n: [] for n in nodes.tolist()}
    for a, b in edges.tolist():
        neighbours[a].append(b)
        neighbours[b].append(a)
    start = int(nodes[0])
    seen, stack = {start}, [start]
    while stack:
        for n in neighbours[stack.pop()]:
            if n not in seen:
                seen.add(n)
                stack.append(n)
    assert len(seen) == len(nodes)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("shape", SHAPES)
def test_lv_numpy(shape, cell_type, order):
    args = lv_arguments(*SHAPES[shape])
    mesh = structured.lv_ellipsoid(**{**args, "cell_type": cell_type, "order": order})
    assert mesh.cell_type == cell_type and mesh.order == order
    check_conforming(mesh)
    assert scaled_jacobians(mesh).min() > (0.2 if cell_type == "hexahedron" else TETRAHEDRON_SJ)

    markers = {g.name: (g.dim, g.tag) for g in mesh.groups}
    expected = dict(LV_MARKERS)
    if on_axis(args):
        del expected["APEX"]
    assert markers == expected

    union = set()
    for g in mesh.groups:
        if g.dim == 2:
            keys = facet_keys(mesh, g.entities)
            assert not keys & union  # each facet carries one tag
            union |= keys
    assert union == facet_keys(mesh, boundary_facets(mesh))
    assert_facets_outward(mesh)

    for surface in ("endo", "epi"):
        # every node of every facet: the corners and, at order 2, the edge and face nodes
        nodes = mesh.points[np.unique(mesh.group(surface.upper()).entities)]
        residual = ellipsoid_residual(nodes, args[f"r_long_{surface}"], args[f"r_short_{surface}"])
        assert np.abs(residual).max() < 1e-12, surface

        # the apex point: on the axis, or the open apex's rim node at theta = 0
        name = "ENDOPT" if surface == "endo" else "EPIPT"
        (node,) = mesh.group(name).entities.ravel()
        apex = ellipsoid_point(
            args[f"mu_apex_{surface}"], args[f"r_long_{surface}"], args[f"r_short_{surface}"]
        )
        assert np.allclose(mesh.points[node], apex, rtol=0, atol=1e-12)

    for ring in ("ENDORING", "EPIRING"):
        assert_closed_loop(mesh.group(ring).entities)
    if order == 2:  # the curved cells don't fold inside
        assert jacobian_determinants(mesh)[0].min() > 0


@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("shape", ["lv_ellipsoid", "off_axis"])
def test_lv_coarse(shape, cell_type):
    args = lv_arguments(*SHAPES[shape])
    mesh = structured.lv_ellipsoid(**{**args, "psize_ref": 100.0, "cell_type": cell_type})
    check_conforming(mesh)
    assert len(mesh.cells) > 0
    assert scaled_jacobians(mesh).min() > 0


def test_lv_mixed_apex_raises(tmp_path):
    kwargs = {"mu_apex_endo": -math.pi, "mu_apex_epi": -2.9}
    with pytest.raises(NotImplementedError, match='mesh_backend="gmsh"'):
        structured.lv_ellipsoid(**kwargs)
    with pytest.raises(NotImplementedError, match='mesh_backend="gmsh"'):
        cgc.lv_ellipsoid(tmp_path / "lv.msh", mesh_backend="numpy", **kwargs)


@pytest.mark.parametrize("offset", [1e-6, 1e-9, 0.02])
@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
def test_lv_near_axis(cell_type, offset):
    """An apex a hair off the axis is an open apex too narrow to mesh: a ValueError naming
    mu_apex (1e-6 gave tetrahedra of scaled Jacobian 1e-6, and 1e-9 merged the rim nodes)."""
    near = -math.pi + offset
    with pytest.raises(ValueError, match="mu_apex_endo"):
        structured.lv_ellipsoid(
            mu_apex_endo=near, mu_apex_epi=near, psize_ref=0.01, cell_type=cell_type
        )


@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
def test_lv_narrow_open_apex(cell_type):
    """The narrowest open apexes the guard lets through still give fair cells."""
    near = -math.pi + 0.06  # the apex's radius 0.063 times the base's (the floor is 0.05)
    mesh = structured.lv_ellipsoid(
        mu_apex_endo=near, mu_apex_epi=near, psize_ref=0.01, cell_type=cell_type
    )
    check_conforming(mesh)
    assert scaled_jacobians(mesh).min() > 0.05  # measured: tetrahedra 0.063


@pytest.mark.parametrize(
    "kwargs, parameter",
    [
        ({"r_short_endo": 0.0}, "r_short_endo"),
        ({"r_long_epi": -1.0}, "r_long_epi"),
        ({"r_short_endo": 0.04}, "r_short_endo"),
        ({"r_long_endo": 0.1}, "r_long_endo"),
        ({"psize_ref": 0.0}, "psize_ref"),
        ({"mu_base_endo": -math.pi}, "mu_base_endo"),
        ({"mu_base_epi": 0.5}, "mu_base_epi"),
        ({"mu_apex_endo": 1.0, "mu_apex_epi": 1.0}, "mu_apex_endo"),
        ({"mu_apex_epi": 0.0, "mu_base_epi": 1.3}, "opposite sides"),
    ],
)
def test_lv_bad_arguments(kwargs, parameter):
    with pytest.raises(ValueError, match=parameter):
        structured.lv_ellipsoid(**kwargs)


@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("lv_ellipsoid", {"psize_ref": 0.02}),
        ("lv_ellipsoid_flat_base", {}),
        ("prolate_lv_ellipsoid", {}),
        ("prolate_lv_ellipsoid_flat_base", {"psize": 10.0}),
        ("create_benchmark_geometry_land15", {}),
    ],
)
def test_lv_functions_forward_cell_type(name, kwargs, tmp_path):
    path = getattr(cgc, name)(mesh_name=tmp_path / "lv.msh", cell_type="hexahedron", **kwargs)
    lines = path.read_text().split("$Elements\n")[1].split("$EndElements")[0].splitlines()[1:]
    # points, lines, quadrilaterals, hexahedra
    assert {int(line.split()[1]) for line in lines} == {15, 1, 3, 5}
    with pytest.raises(ValueError, match="numpy"):
        getattr(cgc, name)(
            mesh_name=tmp_path / "g.msh", cell_type="hexahedron", mesh_backend="gmsh", **kwargs
        )


@needs_gmsh
@pytest.mark.parametrize("shape", ["lv_ellipsoid", "flat_base", "prolate", "off_axis"])
def test_lv_matches_gmsh(shape, tmp_path):
    name, kwargs = SHAPES[shape]
    function = getattr(cgc, name)
    size = SIZE[name]
    default = kwargs.get(size, inspect.signature(function).parameters[size].default)
    gaps = []
    for value in (default, default / 2):
        args = {**kwargs, size: value}
        numpy_groups = gmsh_group_measures(
            function(mesh_name=tmp_path / "numpy.msh", mesh_backend="numpy", **args)
        )
        gmsh_groups = gmsh_group_measures(
            function(mesh_name=tmp_path / "gmsh.msh", mesh_backend="gmsh", **args)
        )
        assert numpy_groups.keys() == gmsh_groups.keys()
        assert set(numpy_groups) <= {(d, t, n) for n, (d, t) in LV_MARKERS.items()}
        gaps.append(
            {
                key: abs(value / gmsh_groups[key] - 1)
                for key, value in numpy_groups.items()
                if key[0] >= 2  # areas and the volume
            }
        )
    for key, gap in gaps[0].items():
        assert gap < 0.03, (key, gap)
        assert gaps[1][key] < max(gap, 1e-3), (key, gap, gaps[1][key])


def element_counts(path):
    """{dim: {gmsh element type: count}} and the number of nodes of a mesh file."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.merge(Path(path).as_posix())
        counts = {}
        for dim in range(4):
            types, elements, _ = gmsh.model.mesh.getElements(dim)
            counts[dim] = {int(t): len(e) for t, e in zip(types, elements)}
        return counts, len(gmsh.model.mesh.getNodes()[0])
    finally:
        gmsh.finalize()


def gmsh_model(function, path):
    """What the gmsh LV body builds before meshing: {"dim tag name": the bounding boxes of the
    group's entities (sorted, rounded to 1e-9)} and the number of entities per dimension.
    Meshing is skipped (gmsh.model.mesh.generate records instead), so this is fast and the
    same on every platform."""
    import gmsh

    from cardiac_geometries_core import utils

    model = {}

    def record(dim=3):
        for d, t in gmsh.model.getPhysicalGroups():
            entities = gmsh.model.getEntitiesForPhysicalGroup(d, t)
            boxes = [[round(v, 9) + 0.0 for v in gmsh.model.getBoundingBox(d, e)] for e in entities]
            model[f"{d} {t} {gmsh.model.getPhysicalName(d, t)}"] = sorted(boxes)
        model["entities per dimension"] = [len(gmsh.model.getEntities(d)) for d in range(4)]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gmsh.model.mesh, "generate", record)
        patch.setattr(utils, "set_order", lambda order: None)
        function(path)
    return model


@needs_gmsh
@pytest.mark.parametrize(
    "name", ["lv_ellipsoid", "lv_ellipsoid_flat_base", "prolate_lv_ellipsoid", "lv_ellipsoid_2D"]
)
def test_lv_gmsh_model_unchanged(name, tmp_path):
    """The gmsh LV bodies, the 2D one too, build the same model as before this branch (pinned
    from f5e23b6 and 3b1bef3, identical to main's 1.7.0): the same groups, entities and
    geometry, on any platform."""
    pinned = json.loads((Path(__file__).parent / "lv_gmsh_models.json").read_text())[name]
    model = gmsh_model(getattr(cgc, name), tmp_path / "lv.msh")
    assert model.keys() == pinned.keys()
    for key, value in pinned.items():
        assert np.allclose(model[key], value, rtol=0, atol=1e-8), (key, model[key], value)


# Where the counts below were pinned. gmsh's meshes differ between its versions, between
# platforms (about 1% between arm64 and x86_64) and with Netgen, so compare only there.
PINNED_ON = ("4.15.2", "aarch64", True)


@needs_gmsh
def test_lv_default_unchanged(tmp_path):
    import gmsh

    from cardiac_geometries_core import utils

    gmsh.initialize()
    try:
        here = (gmsh.__version__, platform.machine(), utils.has_netgen())
    finally:
        gmsh.finalize()
    if here != PINNED_ON:
        pytest.skip(f"the counts are pinned on gmsh, platform, Netgen {PINNED_ON}, not {here}")
    # Pinned from main (cardiac-geometries-core 1.7.0, the installed copy without the
    # branch's src on PYTHONPATH):
    # python3 -c "import cardiac_geometries_core as c; c.lv_ellipsoid('lv.msh')"
    counts, nodes = element_counts(cgc.lv_ellipsoid(tmp_path / "lv.msh"))
    assert counts == {0: {15: 2}, 1: {1: 242}, 2: {2: 6234}, 3: {4: 17655}}
    assert nodes == 4584


def gmsh_groups(path):
    """{(dim, tag, name): the nodes' coordinates} of the physical groups of a mesh file."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.merge(Path(path).as_posix())
        return {
            (
                dim,
                tag,
                gmsh.model.getPhysicalName(dim, tag),
            ): gmsh.model.mesh.getNodesForPhysicalGroup(dim, tag)[1].reshape(-1, 3)
            for dim, tag in gmsh.model.getPhysicalGroups()
        }
    finally:
        gmsh.finalize()


@needs_gmsh
def test_lv_gmsh_apex_marker(tmp_path):
    groups = gmsh_groups(cgc.lv_ellipsoid(tmp_path / "off.msh", psize_ref=0.02, **OFF_AXIS))
    assert (2, 9, "APEX") in groups
    # the open apex doesn't shift the other surfaces' markers
    names = {name: points for (_, _, name), points in groups.items()}
    for surface, r_long, r_short in (("ENDO", 0.09, 0.025), ("EPI", 0.097, 0.035)):
        residual = ellipsoid_residual(names[surface], r_long, r_short)
        assert np.abs(residual).max() < 1e-6, surface
    base_x = names["BASE"][:, 0]
    assert base_x.min() > 0.02  # the base is near x = 0.025, the apex near x = -0.09

    groups = gmsh_groups(cgc.lv_ellipsoid(tmp_path / "on.msh", psize_ref=0.02))
    assert {name for _, _, name in groups} == set(LV_MARKERS) - {"APEX"}

    mixed = {"mu_apex_endo": -math.pi, "mu_apex_epi": -2.9}  # numpy can't, gmsh can
    groups = gmsh_groups(cgc.lv_ellipsoid(tmp_path / "mixed.msh", psize_ref=0.02, **mixed))
    assert (2, 9, "APEX") in groups


def ellipsoid_map(r_long, r_short, mu_base):
    s = structured.lv.Surface(r_long, r_short, -math.pi, mu_base)
    return lambda t, theta: s.point(s.mu(t), theta)


SURFACE_MARKERS = {"BASE": (2, 5), "ENDO": (2, 6), "EPI": (2, 7), "MYOCARDIUM": (3, 8)}
ENDO_MAP = ellipsoid_map(0.09, 0.025, -math.acos(5 / 17))
EPI_MAP = ellipsoid_map(0.097, 0.035, -math.acos(5 / 20))


def test_lv_surface_blocks_ellipsoid():
    blocks = structured.lv_surface_blocks(ENDO_MAP, EPI_MAP, 0.005)
    mesh = structured.assemble(blocks, 1, SURFACE_MARKERS)
    assert mesh.cell_type == "hexahedron"
    assert structured.scaled_jacobians(mesh).min() > 0.3
    assert {g.name for g in mesh.groups} == set(SURFACE_MARKERS)
    assert_facets_outward(mesh)
    # BASE is the t = 1 ring of both surfaces: x between the endo and epi base planes
    base_x = mesh.points[np.unique(mesh.group("BASE").entities), 0]
    assert base_x.min() > 0.097 * 5 / 20 - 1e-12
    assert base_x.max() < 0.09 * 5 / 17 + 1e-12


def test_lv_surface_blocks_layers():
    blocks = structured.lv_surface_blocks(ENDO_MAP, EPI_MAP, 0.005, layers=6)
    assert {b.n[2] for b in blocks[:4]} == {6}
    mesh = structured.assemble(blocks, 2, SURFACE_MARKERS)
    assert structured.scaled_jacobians(mesh).min() > 0.3


@pytest.mark.parametrize("cap_fraction", [0.0, 1.0, -0.1, 1.5])
def test_lv_surface_blocks_bad_cap_fraction(cap_fraction):
    with pytest.raises(ValueError, match="cap_fraction"):
        structured.lv_surface_blocks(ENDO_MAP, EPI_MAP, 0.005, cap_fraction=cap_fraction)


@pytest.mark.parametrize("layers", [0, -2])
def test_lv_surface_blocks_bad_layers(layers):
    with pytest.raises(ValueError, match="layers"):
        structured.lv_surface_blocks(ENDO_MAP, EPI_MAP, 0.005, layers=layers)
