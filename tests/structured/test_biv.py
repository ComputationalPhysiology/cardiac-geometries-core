"""The BiV layout: ellipsoid helpers, edge tracing, biv_surface_blocks and biv_ellipsoid."""

import numpy as np
import pytest
from _helpers import assert_facets_outward

from cardiac_geometries_core import structured
from cardiac_geometries_core.structured import biv
from cardiac_geometries_core.structured.quality import scaled_jacobians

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
            ("off", 0.8),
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
        if (j, f) not in ((1, 1.2), (2, 1.2))
    ],
]
# Shapes of the sweep outside the layout's topology: they raise, and are not meshed
WRAPS = "the RV's outer wall wraps around the LV: the LV epicardium is left in two pieces"
TOPOLOGY_LIMITS = [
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
