"""The BiV layout: ellipsoid helpers, edge tracing, biv_surface_blocks and biv_ellipsoid."""

import time

import numpy as np
import pytest
from scipy.spatial import cKDTree
from _helpers import assert_facets_outward

from cardiac_geometries_core import structured
from cardiac_geometries_core.structured import biv
from cardiac_geometries_core.structured.quality import check_conforming, scaled_jacobians

LV_EPI = ((0.0, 0.0, 0.0), (2.2, 2.2, 4.5))
RV_IN = ((1.0, 0.0, 0.0), (2.8, 1.9, 3.9))
RV_OUT = ((1.0, 0.0, 0.0), (3.2, 2.3, 4.3))


def test_ellipsoid_ray_exit():
    ray = biv.ellipsoid_ray((1.0, 0.0, 0.0), (2.0, 1.0, 1.0))
    d = ray(np.array([[1.0, 0, 0], [5.0, 0, 0]]), np.array([[1.0, 0, 0], [0, 0, 1.0]]))
    assert d[0] == pytest.approx(2.0)
    assert np.isnan(d[1])


def test_ellipsoid_map_base_and_apex():
    m = biv.ellipsoid_map(*LV_EPI, base_z=1.0)
    th = np.linspace(0, 2 * np.pi, 9)
    assert np.allclose(m(np.ones_like(th), th)[:, 2], 1.0)
    assert np.allclose(m(np.zeros(1), np.zeros(1)), [[0, 0, -4.5]])


@pytest.mark.parametrize("rv, t_min", [(RV_IN, 0.28), (RV_OUT, 0.17)], ids=["cavity", "wall"])
def test_trace_edge_on_ellipsoids(rv, t_min):
    epi = biv.ellipsoid_map(*LV_EPI, base_z=1.0)
    edge = biv.trace_edge(epi, biv.ellipsoid_level(*rv), theta0=0.0)
    s = np.linspace(0, 1, 201)
    tt = edge(s)
    assert np.allclose(tt[[0, -1], 0], 1.0)  # ends on the base
    assert tt[0, 1] > 0 > tt[-1, 1]  # larger theta first
    assert np.abs(biv.ellipsoid_level(*rv)(epi(tt[:, 0], tt[:, 1]))).max() < 1e-6
    assert tt[:, 0].min() == pytest.approx(t_min, abs=0.02)  # the spike's values


def test_trace_edge_enclosing_apex_raises():
    epi = biv.ellipsoid_map(*LV_EPI, base_z=1.0)
    with pytest.raises(ValueError, match="encloses the apex"):
        biv.trace_edge(epi, biv.ellipsoid_level((1.0, 0, 0), (2.5, 3.0, 5.0)), theta0=0.0)


ROLE_MARKERS = {
    "LV_ENDO": (2, 1),
    "SEPTUM": (2, 2),
    "RV_FREEWALL": (2, 3),
    "LV_EPI": (2, 4),
    "RV_EPI": (2, 5),
    "BASE": (2, 6),
    "MYOCARDIUM": (3, 1),
}


def default_inputs(**over):
    """The inputs of biv_surface_blocks for biv_ellipsoid's geometry (its defaults, or ``over``)."""
    p = dict(base=1.0, lv=(2.2, 2.2, 4.5), lvt=0.5, rv=(3.2, 2.3, 4.3), rvt=0.4, off=1.0) | over

    def sub(r, w):
        return tuple(x - w for x in r)

    lv_epi = biv.ellipsoid_map((0, 0, 0), p["lv"], p["base"])
    lv_endo = biv.ellipsoid_map((0, 0, 0), sub(p["lv"], p["lvt"]), p["base"])
    c = (p["off"], 0, 0)
    return dict(
        lv_endo=lv_endo,
        lv_epi=lv_epi,
        rv_endo=biv.ellipsoid_ray(c, sub(p["rv"], p["rvt"])),
        rv_epi=biv.ellipsoid_ray(c, p["rv"]),
        cavity_edge=biv.trace_edge(lv_epi, biv.ellipsoid_level(c, sub(p["rv"], p["rvt"])), 0.0),
        wall_edge=biv.trace_edge(lv_epi, biv.ellipsoid_level(c, p["rv"]), 0.0),
        base_normal=(0, 0, 1),
    )


def build(size=0.4, **kwargs):
    over = kwargs.pop("over", {})
    blocks = structured.biv_surface_blocks(**default_inputs(**over), size=size, **kwargs)
    return structured.assemble(blocks, 1, ROLE_MARKERS)


def test_biv_surface_blocks_default():
    mesh = build()
    assert {g.name for g in mesh.groups} == set(ROLE_MARKERS)
    assert scaled_jacobians(mesh).min() >= 0.3
    assert_facets_outward(mesh)
    base = mesh.points[np.unique(mesh.group("BASE").entities)]
    assert np.abs(base[:, 2] - 1.0).max() < 1e-9


def test_biv_surface_blocks_layers():
    a = build(lv_layers=2, rv_layers=2)
    b = build(lv_layers=4, rv_layers=4)
    assert len(b.cells) > 1.8 * len(a.cells)


def test_odd_rv_layers_raises():
    with pytest.raises(ValueError, match="rv_layers must be even"):
        structured.biv_surface_blocks(**default_inputs(), size=0.4, rv_layers=3)


def test_cavity_outside_wall_raises():
    kw = default_inputs()
    kw["cavity_edge"], kw["wall_edge"] = kw["wall_edge"], kw["cavity_edge"]
    with pytest.raises(ValueError, match="inside the wall edge"):
        structured.biv_surface_blocks(**kw, size=0.4)


def test_band_too_thin_raises():
    with pytest.raises(ValueError, match="too thin"):
        structured.biv_surface_blocks(**default_inputs(rvt=0.01), size=0.4)


def test_names_map_roles():
    names = {
        "LV_ENDO": "LV",
        "SEPTUM": "RV",
        "RV_FREEWALL": "RV",
        "LV_EPI": "EPI",
        "RV_EPI": "EPI",
        "BASE": "BASE",
    }
    blocks = structured.biv_surface_blocks(**default_inputs(), size=0.4, names=names)
    assert {n for b in blocks for n in b.faces.values()} == {"LV", "RV", "EPI", "BASE"}


DEFAULT_RV = (3.2, 2.3, 4.3)
SWEEP = [
    {},
    {"rvt": 0.3},  # the CLI's RV wall
    *[
        {key: value}
        for key, value in [
            ("off", 1.2),
            ("rvt", 0.32),
            ("rvt", 0.48),
            ("lvt", 0.4),
            ("lvt", 0.6),
            ("base", 0.0),
            ("base", 2.0),
        ]
    ],
    *[
        {"rv": tuple(x * f if i == j else x for i, x in enumerate(DEFAULT_RV))}
        for j in range(3)
        for f in (0.8, 1.2)
        if (j, f) not in ((0, 1.2), (1, 1.2), (2, 1.2))
    ],
]
# Shapes of the sweep outside the layout's topology: they raise, and are not meshed
WRAPS = "the RV's outer wall wraps around the LV: the LV epicardium is left in two pieces"
BEHIND = "the RV's outer wall also covers the LV behind it: the wall edge has a second piece"
TOPOLOGY_LIMITS = [
    pytest.param(
        {"off": 0.8},
        id="off-x0.8",
        marks=pytest.mark.xfail(raises=ValueError, strict=True, reason=BEHIND),
    ),
    pytest.param(
        {"rv": (3.84, 2.3, 4.3)},
        id="rv-x-x1.2",
        marks=pytest.mark.xfail(raises=ValueError, strict=True, reason=BEHIND),
    ),
    pytest.param(
        {"lv": (2.2, 1.9, 4.5)},
        id="lv-y-1.9",
        marks=pytest.mark.xfail(raises=ValueError, strict=True, reason=WRAPS),
    ),
    pytest.param(
        {"rv": (3.2, 2.76, 4.3)},
        id="rv-y-x1.2",
        marks=pytest.mark.xfail(raises=ValueError, strict=True, reason=WRAPS),
    ),
    pytest.param(
        {"rv": (3.2, 2.3, 5.16)},
        id="rv-z-x1.2",
        marks=pytest.mark.xfail(
            raises=ValueError, strict=True, reason="the RV's outer wall reaches under the LV apex"
        ),
    ),
]


@pytest.mark.parametrize("over", SWEEP + TOPOLOGY_LIMITS, ids=str)
def test_biv_surface_blocks_sweep(over):
    assert scaled_jacobians(build(over=over)).min() >= 0.2


BIV_DEFAULTS = dict(
    base_cut_z=1.0,
    rv_wall_thickness=0.4,
    lv_wall_thickness=0.5,
    rv_offset_x=1.0,
    lv_radius=(2.2, 2.2, 4.5),
    rv_radius=(3.2, 2.3, 4.3),
)


def biv_levels(p=BIV_DEFAULTS):
    """The levels of the four ellipsoids of biv_ellipsoid."""
    lv, rv = np.array(p["lv_radius"]), np.array(p["rv_radius"])
    c = (p["rv_offset_x"], 0, 0)
    return dict(
        lv_out=biv.ellipsoid_level((0, 0, 0), lv),
        lv_in=biv.ellipsoid_level((0, 0, 0), lv - p["lv_wall_thickness"]),
        rv_out=biv.ellipsoid_level(c, rv),
        rv_in=biv.ellipsoid_level(c, rv - p["rv_wall_thickness"]),
    )


def myocardium_volume(p=BIV_DEFAULTS, n=1_000_000):
    """A fixed-seed Monte Carlo estimate of the volume of the gmsh model's solid: inside the LV
    or RV outer ellipsoid, outside the LV inner one and the RV cavity, below the base."""
    lv, rv = np.array(p["lv_radius"]), np.array(p["rv_radius"])
    lo = np.array([-lv[0], -max(lv[1], rv[1]), -max(lv[2], rv[2])])
    hi = np.array([p["rv_offset_x"] + rv[0], max(lv[1], rv[1]), p["base_cut_z"]])
    x = np.random.default_rng(0).uniform(lo, hi, (n, 3))
    f = {k: level(x) for k, level in biv_levels(p).items()}
    cavity = (f["rv_in"] < 0) & (f["lv_out"] > 0)
    inside = ((f["lv_out"] < 0) | (f["rv_out"] < 0)) & (f["lv_in"] > 0) & ~cavity
    return inside.mean() * np.prod(hi - lo)


def hex_volume(mesh):
    """The volume of a first-order hexahedral mesh, each cell split into 5 tetrahedra."""
    p, c = mesh.points, mesh.cells
    volume = 0.0
    for tet in ([0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]):
        a, b, cc, d = (p[c[:, i]] for i in tet)
        volume += np.abs(np.einsum("ij,ij->i", np.cross(b - a, cc - a), d - a)).sum() / 6
    return volume


def test_biv_ellipsoid_hex_default():
    start = time.perf_counter()
    mesh = structured.biv_ellipsoid(cell_type="hexahedron")
    assert time.perf_counter() - start < 10  # "a few seconds"
    assert [(g.name, g.dim, g.tag) for g in mesh.groups] == [
        ("EPI", 2, 1),
        ("BASE", 2, 2),
        ("LV", 2, 3),
        ("RV", 2, 4),
        ("Myocardium", 3, 1),
    ]
    assert scaled_jacobians(mesh).min() >= 0.3
    assert hex_volume(mesh) == pytest.approx(myocardium_volume(), rel=0.01)


def test_biv_ellipsoid_surface_nodes_on_ellipsoids():
    mesh = structured.biv_ellipsoid(cell_type="hexahedron")
    levels = biv_levels()

    def assert_on(group, *surfaces):
        x = mesh.points[np.unique(mesh.group(group).entities)]
        distance = np.min([np.abs(levels[s](x)) for s in surfaces], axis=0)
        on_base = np.abs(x[:, 2] - BIV_DEFAULTS["base_cut_z"]) < 1e-9
        assert np.all((distance < 1e-6) | on_base), group

    assert_on("LV", "lv_in")
    assert_on("RV", "rv_in", "lv_out")
    assert_on("EPI", "lv_out", "rv_out")
    # the outer wall is outside both outer ellipsoids: none of it is buried inside the other one
    epi = mesh.points[np.unique(mesh.group("EPI").entities)]
    assert np.all(np.minimum(levels["lv_out"](epi), levels["rv_out"](epi)) > -1e-6)
    base = mesh.points[np.unique(mesh.group("BASE").entities)]
    assert np.abs(base[:, 2] - 1.0).max() < 1e-9


def test_biv_ellipsoid_order_2():
    mesh = structured.biv_ellipsoid(cell_type="hexahedron", order=2)
    check_conforming(mesh)
    assert scaled_jacobians(mesh).min() > 0


def test_biv_ellipsoid_tetrahedra():
    mesh = structured.biv_ellipsoid(cell_type="tetrahedron")
    assert mesh.cell_type == "tetrahedron"
    check_conforming(mesh)


def test_biv_ellipsoid_rv_under_apex_raises():
    with pytest.raises(ValueError, match="under the LV apex"):
        structured.biv_ellipsoid(cell_type="hexahedron", rv_radius_z=6.0)


def test_biv_ellipsoid_bad_thickness_raises():
    with pytest.raises(ValueError, match="rv_wall_thickness"):
        structured.biv_ellipsoid(cell_type="hexahedron", rv_wall_thickness=2.5)


def test_biv_ellipsoid_rv_wrapping_around_raises():
    with pytest.raises(ValueError, match="rv_radius_y"):
        structured.biv_ellipsoid(cell_type="hexahedron", rv_radius_y=2.76)


@pytest.mark.parametrize(
    "over, match",
    [
        ({"rv_offset_x": 0.8}, "rv_offset_x"),  # the RV pokes out behind the LV too
        ({"lv_radius_x": 1.9}, "lv_radius_x"),
        ({"lv_radius_y": 1.92}, "rv_radius_y"),  # close to wrapping around: the layout folds
    ],
)
def test_biv_ellipsoid_rv_misfit_names_parameters(over, match):
    with pytest.raises(ValueError, match=match):
        structured.biv_ellipsoid(cell_type="hexahedron", **over)


# biv_ellipsoid's default hexahedral nodes, taken before base_turn was added (core 2.2.0)
DEFAULT_SHAPE = (2598, 3)
DEFAULT_SUM = -221.05329854699994
DEFAULT_ABS_SUM = 10646.466661455


def test_biv_ellipsoid_nodes_unchanged():
    mesh = structured.biv_ellipsoid(cell_type="hexahedron")
    p = np.round(mesh.points, 9)
    assert p.shape == DEFAULT_SHAPE
    assert float(p.sum()) == pytest.approx(DEFAULT_SUM, abs=1e-6)
    assert float(np.abs(p).sum()) == pytest.approx(DEFAULT_ABS_SUM, abs=1e-6)


def test_base_turn_default_is_quarter():
    a = build()
    b = build(base_turn=0.25)
    assert np.array_equal(a.points, b.points)


def test_base_turn_changes_the_free_wall():
    a, b = build(), build(base_turn=0.5)
    assert a.points.shape == b.points.shape
    assert not np.allclose(a.points, b.points)
    assert scaled_jacobians(b).min() >= 0.2


def ellipsoid_nearest(centre, radii):
    """Nearest points on an ellipsoid, from a dense parametric sample (accurate to ~0.01)."""
    u, v = np.meshgrid(np.linspace(0, np.pi, 400), np.linspace(0, 2 * np.pi, 800), indexing="ij")
    sample = np.stack(
        [np.sin(u) * np.cos(v) * radii[0], np.sin(u) * np.sin(v) * radii[1], np.cos(u) * radii[2]],
        axis=-1,
    ).reshape(-1, 3) + np.asarray(centre, dtype=float)
    tree = cKDTree(sample)

    def nearest(points):
        points = np.asarray(points, dtype=float)
        _, k = tree.query(points.reshape(-1, 3))
        return sample[k].reshape(points.shape)

    return nearest


def test_bend_requires_nearest():
    with pytest.raises(ValueError, match="rv_epi_nearest"):
        build(bend_distance=0.3)


def test_bend_changes_rays_near_the_cavity_edge_only():
    inputs = default_inputs()
    nearest = ellipsoid_nearest((1.0, 0, 0), (3.2, 2.3, 4.3))
    a = build()
    b = build(rv_epi_nearest=nearest, bend_distance=0.3)
    assert scaled_jacobians(b).min() >= 0.2
    moved = np.linalg.norm(a.points - b.points, axis=1) > 1e-9
    assert moved.any()
    # LV nodes never move; RV nodes far from the cavity edge do not move
    edge = biv._on(inputs["lv_epi"])(biv._on_edge(inputs["cavity_edge"])(np.linspace(0, 1, 2001)))
    far = cKDTree(edge).query(a.points)[0] > 0.3 + 1.0  # beyond bend_distance plus the RV wall
    assert not moved[far].any()


def test_junction_miss_raises():
    inputs = default_inputs()
    rv_epi, wall = inputs["rv_epi"], inputs["wall_edge"]
    wall_xyz = biv._on(inputs["lv_epi"])(biv._on_edge(wall)(np.linspace(0, 1, 2001)))
    tree = cKDTree(wall_xyz)

    def missing_at_the_wall_edge(origins, directions):
        lam = rv_epi(origins, directions)
        near = tree.query(np.asarray(origins).reshape(-1, 3))[0].reshape(lam.shape) < 1e-9
        return np.where(near, np.nan, lam)

    inputs["rv_epi"] = missing_at_the_wall_edge
    blocks = structured.biv_surface_blocks(**inputs, size=0.4)
    with pytest.raises(ValueError, match="misses the RV epicardium"):
        structured.assemble(blocks, 1, ROLE_MARKERS)
