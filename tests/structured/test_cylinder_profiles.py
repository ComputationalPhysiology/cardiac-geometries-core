"""The cylinders whose profiles have flat sides: racetrack, D-shaped and cut (with fillets)."""

import importlib.util
import math

import numpy as np
import pytest
from _helpers import assert_facets_outward, facet_keys, gmsh_group_measures
from test_cylinder import CYLINDER_MARKERS

import cardiac_geometries_core as cgc
from cardiac_geometries_core import structured
from cardiac_geometries_core.structured import profiles
from cardiac_geometries_core.structured.cylinder import HEXAHEDRON_FLOOR
from cardiac_geometries_core.structured.quality import (
    boundary_facets,
    check_conforming,
    jacobian_determinants,
    scaled_jacobians,
)

needs_gmsh = pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="needs gmsh")

# The gmsh functions' defaults: (inner radius, outer radius, inner flat, outer flat, size)
DEFAULTS = {
    "cylinder_racetrack": (13.0, 20.0, 10.0, 17.0, 10.0),
    "cylinder_D_shaped": (10.0, 20.0, 5.0, 15.0, 10.0),
    "cylinder_cut": (13.0, 20.0, 10.0, 17.0, 2.0),
}


def _flats(name, ratio):
    ri, ro, *_ = DEFAULTS[name]
    return {"inner_flat_face_distance": ratio * ri, "outer_flat_face_distance": ratio * ro}


CLOSED = {"floor_thickness": 3.0, "roof_thickness": 3.0}
# id -> (function name, keyword arguments)
SHAPES = {
    "racetrack": ("cylinder_racetrack", {}),
    "racetrack-flat-0.98": ("cylinder_racetrack", _flats("cylinder_racetrack", 0.98)),
    "D": ("cylinder_D_shaped", {}),
    "D-closed": ("cylinder_D_shaped", CLOSED),
    "D-floor": ("cylinder_D_shaped", {"floor_thickness": 3.0}),
    "D-flat-0.98": ("cylinder_D_shaped", _flats("cylinder_D_shaped", 0.98)),
    "D-solid": ("cylinder_D_shaped", {"floor_thickness": 20.0, "roof_thickness": 20.0}),
    "cut": ("cylinder_cut", {}),
    "cut-closed": ("cylinder_cut", CLOSED),
    "cut-flat-0.98": ("cylinder_cut", _flats("cylinder_cut", 0.98)),
    "cut-fillet-1": ("cylinder_cut", {"fillet_radius": 1.0}),
    "cut-D": ("cylinder_cut", {"mode": "d_shaped"}),
    "cut-D-closed": ("cylinder_cut", {"mode": "d_shaped", **CLOSED}),
    "cut-D-fillet-1": ("cylinder_cut", {"mode": "d_shaped", "fillet_radius": 1.0}),
}

# The plan's target is 0.3 for both. The hexahedra reach it (measured: 0.358 and up). The
# tetrahedra measure as low as the cells' aspect ratio allows (a 1:1:2 box splits into
# tetrahedra of 0.26): every flat and curved part gets at least one cell, so short ones
# give thin cells. Measured: 0.102 (D-shaped with a floor) to 0.38, so 0.1 (R4).
TETRAHEDRON_SJ = 0.1


def geometry(name, kwargs):
    """The shape with the defaults filled in: the inner and outer side (radius, flat
    distance, fillet radius or None), the cut sides (+x, -x), height, floor and roof."""
    ri, ro, di, do, _ = DEFAULTS[name]
    ri, ro = kwargs.get("inner_radius", ri), kwargs.get("outer_radius", ro)
    di = kwargs.get("inner_flat_face_distance", di)
    do = kwargs.get("outer_flat_face_distance", do)
    mode = {"cylinder_racetrack": "racetrack", "cylinder_D_shaped": "d_shaped"}.get(
        name, kwargs.get("mode", "racetrack")
    )
    cuts = (True, mode == "racetrack")
    fi = fo = None
    if name == "cylinder_cut":  # gmsh's rule: the smallest gap, at most 0.99 of each gap
        fillet = kwargs.get("fillet_radius") or min(ri - di, ro - do)
        fi, fo = min(fillet, 0.99 * (ri - di)), min(fillet, 0.99 * (ro - do))
    height = kwargs.get("height", 40.0)
    floor = kwargs.get("floor_thickness", 0.0)
    roof = kwargs.get("roof_thickness", 0.0)
    return (ri, di, fi), (ro, do, fo), cuts, height, floor, roof


def fillet_centre(radius, flat, fillet):
    """The centre of the fillet in the first quadrant (tangent to x = flat and the circle)."""
    xc = flat - fillet
    return xc, math.sqrt((radius - fillet) ** 2 - xc**2)


def circles(side, cuts):
    """The circles the curved parts of a side lie on: (centre, radius)."""
    radius, flat, fillet = side
    result = [((0.0, 0.0), radius)]
    if fillet is not None:
        xc, yc = fillet_centre(radius, flat, fillet)
        for sx, cut in zip((1, -1), cuts):
            if cut:
                result += [((sx * xc, yc), fillet), ((sx * xc, -yc), fillet)]
    return result


def area(side, cuts):
    """The exact area inside a profile: the disc, minus a circular segment per cut side,
    minus the corner between the flat, the circle and each fillet (Green's theorem)."""
    radius, flat, fillet = side
    h = math.sqrt(radius**2 - flat**2)
    alpha = math.atan2(h, flat)
    segment = radius**2 * math.acos(flat / radius) - flat * h
    corner = 0.0
    if fillet is not None:
        xc, yc = fillet_centre(radius, flat, fillet)
        theta = math.atan2(yc, xc)
        # Loop: up the flat from (flat, yc) to (flat, h), along the circle from alpha to
        # theta, back along the fillet from theta to 0 around (xc, yc).
        line = flat * (h - yc)
        arc = radius**2 * (theta - alpha)
        back = fillet * (-yc - (xc * math.sin(theta) - yc * math.cos(theta))) - fillet**2 * theta
        corner = 0.5 * (line + arc + back)
    return math.pi * radius**2 - sum(cuts) * (segment + 2 * corner)


def check_flat(nodes, side, cuts, name):
    """FLAT nodes lie on x = +flat or x = -flat (where cut), within the flat's ends."""
    radius, flat, fillet = side
    on = np.zeros(len(nodes), dtype=bool)
    for sx, cut in zip((1, -1), cuts):
        if cut:
            on |= np.abs(sx * nodes[:, 0] - flat) < 1e-12 * radius
    assert on.all(), name
    end = math.sqrt(radius**2 - flat**2) if fillet is None else fillet_centre(*side)[1]
    assert np.abs(nodes[:, 1]).max() <= end * (1 + 1e-12), name


def check_curved(nodes, side, cuts, name):
    """CURVED nodes lie on the circle or a fillet circle, and not beyond a flat."""
    radius = side[0]
    residual = np.full(len(nodes), np.inf)
    for (cx, cy), r in circles(side, cuts):
        distance = np.hypot(nodes[:, 0] - cx, nodes[:, 1] - cy)
        residual = np.minimum(residual, np.abs(distance - r))
    assert residual.max() < 1e-12 * radius, (name, residual.max())
    for sx, cut in zip((1, -1), cuts):
        if cut:
            assert (sx * nodes[:, 0]).max() <= side[1] * (1 + 1e-12), name


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("shape", SHAPES)
def test_profile_cylinder_numpy(shape, cell_type, order):
    name, kwargs = SHAPES[shape]
    mesh = getattr(structured, name)(cell_type=cell_type, order=order, **kwargs)
    assert mesh.cell_type == cell_type and mesh.order == order
    check_conforming(mesh)
    minimum = 0.3 if cell_type == "hexahedron" else TETRAHEDRON_SJ
    assert scaled_jacobians(mesh).min() > minimum

    inner, outer, cuts, height, floor, roof = geometry(name, kwargs)
    solid = floor + roof >= height
    markers = {g.name: (g.dim, g.tag) for g in mesh.groups}
    assert markers.items() <= CYLINDER_MARKERS.items()
    assert "INSIDE" not in markers and "OUTSIDE" not in markers
    expected = {"OUTSIDE_CURVED", "OUTSIDE_FLAT", "TOP", "BOTTOM", "VOLUME"}
    if not solid:
        expected |= {"INSIDE_CURVED", "INSIDE_FLAT"}
        if floor > 0:
            expected.add("INSIDE_BOTTOM")
        if roof > 0:
            expected.add("INSIDE_TOP")
    assert set(markers) == expected

    union = set()
    for g in mesh.groups:
        if g.dim != 2:
            continue
        keys = facet_keys(mesh, g.entities)
        assert not keys & union  # each facet carries one tag
        union |= keys
        nodes = mesh.points[np.unique(g.entities)]
        side = inner if g.name.startswith("INSIDE_") else outer
        if g.name.endswith("_FLAT"):
            check_flat(nodes, side, cuts, g.name)
        elif g.name.endswith("_CURVED"):
            check_curved(nodes, side, cuts, g.name)
        else:
            z = {"TOP": height, "BOTTOM": 0.0, "INSIDE_TOP": height - roof, "INSIDE_BOTTOM": floor}
            assert np.abs(nodes[:, 2] - z[g.name]).max() < 1e-12 * height, g.name
        if g.name in ("INSIDE_FLAT", "INSIDE_CURVED"):  # the cavity's wall
            assert nodes[:, 2].min() == pytest.approx(floor)
            assert nodes[:, 2].max() == pytest.approx(height - roof)
    assert union == facet_keys(mesh, boundary_facets(mesh))
    assert_facets_outward(mesh)

    if order == 2:  # the curved cells don't fold inside, and their volume is the shape's
        cavity = 0.0 if solid else area(inner, cuts) * (height - floor - roof)
        exact = area(outer, cuts) * height - cavity
        det, weights = jacobian_determinants(mesh)
        assert det.min() > 0
        assert (det * weights).sum() == pytest.approx(exact, rel=2e-3)


# The first size of the gmsh comparison, relative to the default.
FIRST_SIZE = {
    **{shape: 2.0 for shape, (name, _) in SHAPES.items() if name == "cylinder_cut"},
    "D-closed": 0.5,
    "D-floor": 0.5,
}


@needs_gmsh
@pytest.mark.parametrize("shape", SHAPES)
def test_profile_cylinder_matches_gmsh(shape, tmp_path):
    name, kwargs = SHAPES[shape]
    function = getattr(cgc, name)
    # cylinder_cut's default size (2) halved would take gmsh minutes, so it compares at
    # twice its default and at the default. The D-shaped cylinder's cavity floor and roof
    # start at half the default: at the default, gmsh's coarse inner D is 9.4% short of the
    # exact area (229.1 against 252.7; numpy's 248.6 is 1.6% short).
    default = DEFAULTS[name][4] * FIRST_SIZE.get(shape, 1.0)
    gaps = []
    for size in (default, default / 2):
        numpy_groups = gmsh_group_measures(
            function(mesh_name=tmp_path / "numpy.msh", char_length=size, **kwargs)
        )
        gmsh_groups = gmsh_group_measures(
            function(
                mesh_name=tmp_path / "gmsh.msh",
                char_length=size,
                mesh_backend="gmsh",
                verbose=False,
                **kwargs,
            )
        )
        assert numpy_groups.keys() == gmsh_groups.keys()
        assert {(d, t, n) for d, t, n in numpy_groups} <= {
            (d, t, n) for n, (d, t) in CYLINDER_MARKERS.items()
        }
        gaps.append({key: abs(value / gmsh_groups[key] - 1) for key, value in numpy_groups.items()})
    # As test_cylinder_matches_gmsh: 3% at the first size, and halving the size shrinks
    # every gap to below 1%.
    for key, gap in gaps[0].items():
        assert gap < 0.03, (key, gap)
        assert gaps[1][key] < max(gap, 1e-3), (key, gap, gaps[1][key])
        assert gaps[1][key] < 0.01, (key, gaps[1][key])


@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("shape", SHAPES)
def test_profile_cylinder_coarse(shape, cell_type):
    name, kwargs = SHAPES[shape]
    mesh = getattr(structured, name)(char_length=100, cell_type=cell_type, **kwargs)
    check_conforming(mesh)
    assert len(mesh.cells) > 0
    assert scaled_jacobians(mesh).min() > 0


# Flats far apart in angle (the inner and outer flats' junctions with their circles differ
# by up to 28 degrees, the inner one up to 70 degrees from the x-axis), from the random
# sweep in the Task 7 report: they keep the quality floor.
NEAR_LIMITS = [
    ("cylinder_racetrack", {"inner_flat_face_distance": 5.22, "outer_flat_face_distance": 8.07}),
    ("cylinder_racetrack", {"inner_flat_face_distance": 5.2, "outer_flat_face_distance": 15.58}),
    ("cylinder_racetrack", {"inner_flat_face_distance": 4.45, "outer_flat_face_distance": 10.25}),
    ("cylinder_D_shaped", {"inner_flat_face_distance": 4.06, "outer_flat_face_distance": 15.56}),
    ("cylinder_D_shaped", {"inner_flat_face_distance": 3.55, "outer_flat_face_distance": 7.22}),
    ("cylinder_D_shaped",
     {"inner_flat_face_distance": 3.46, "outer_flat_face_distance": 14.0, **CLOSED}),
    ("cylinder_D_shaped",
     {"inner_flat_face_distance": 4.54, "outer_flat_face_distance": 16.31, **CLOSED}),
    ("cylinder_cut", {"inner_flat_face_distance": 8.07, "outer_flat_face_distance": 17.66}),
    ("cylinder_cut",
     {"inner_flat_face_distance": 7.85, "outer_flat_face_distance": 14.24, **CLOSED}),
    ("cylinder_cut",
     {"inner_flat_face_distance": 7.33, "outer_flat_face_distance": 15.87, **CLOSED}),
]  # fmt: skip


@pytest.mark.parametrize("name, kwargs", NEAR_LIMITS)
def test_profile_cylinder_near_limits(name, kwargs):
    """Shapes far from the guard keep a quality floor: hexahedra 0.1, tetrahedra 0.05."""
    function = getattr(structured, name)
    hexahedra = function(cell_type="hexahedron", **kwargs)
    tetrahedra = function(cell_type="tetrahedron", **kwargs)
    check_conforming(tetrahedra)
    assert scaled_jacobians(hexahedra).min() >= 0.1
    assert scaled_jacobians(tetrahedra).min() >= 0.05


# Shapes a reviewer found sensible: they must mesh, within the floor.
SENSIBLE = [
    *[
        ("cylinder_cut", {"mode": "d_shaped", "inner_radius": 10, "outer_radius": 20,
                          "inner_flat_face_distance": 5, "outer_flat_face_distance": 15,
                          "fillet_radius": fillet})
        for fillet in (None, 3, 5, 7, 9)
    ],
    ("cylinder_racetrack", {"inner_flat_face_distance": 10, "outer_flat_face_distance": 15}),
    ("cylinder_racetrack", {"inner_flat_face_distance": 12, "outer_flat_face_distance": 18}),
    # Solid: the inner flat is never used.
    ("cylinder_D_shaped", {"floor_thickness": 20, "roof_thickness": 20,
                           "inner_flat_face_distance": 2}),
]  # fmt: skip


@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("name, kwargs", SENSIBLE)
def test_profile_cylinder_sensible_shapes(name, kwargs, cell_type):
    mesh = getattr(structured, name)(cell_type=cell_type, **kwargs)
    check_conforming(mesh)
    assert scaled_jacobians(mesh).min() >= (0.1 if cell_type == "hexahedron" else 0.05)


# Shapes whose wall cells fold or flatten near the flats' ends (the inner and outer flats
# at very different angular positions).
DIFFICULT = [
    ("cylinder_racetrack", {"inner_flat_face_distance": 0.65, "outer_flat_face_distance": 18}),
    ("cylinder_racetrack", {"inner_flat_face_distance": 0.65, "outer_flat_face_distance": 19.6}),
    ("cylinder_racetrack", {"inner_flat_face_distance": 3.9, "outer_flat_face_distance": 18}),
    ("cylinder_racetrack", {"inner_flat_face_distance": 3.9, "outer_flat_face_distance": 19.6}),
    ("cylinder_racetrack", {"inner_flat_face_distance": 6, "outer_flat_face_distance": 19}),
    ("cylinder_D_shaped", {"inner_flat_face_distance": 3, "outer_flat_face_distance": 17}),
    ("cylinder_cut", {"inner_flat_face_distance": 3.9, "outer_flat_face_distance": 18,
                      "fillet_radius": 2}),
    ("cylinder_cut", {"inner_flat_face_distance": 11.7, "outer_flat_face_distance": 12}),
]  # fmt: skip


@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("name, kwargs", DIFFICULT)
def test_profile_cylinder_guard(name, kwargs, cell_type):
    """Each difficult shape either meshes with hexahedra within HEXAHEDRON_FLOOR (the guard
    looks at the hexahedra for either cell type), or raises an error that names the profile
    parameters with their values, says what helps, and points at gmsh."""
    function = getattr(structured, name)
    try:
        mesh = function(cell_type=cell_type, **kwargs)
    except ValueError as error:
        message = str(error)
        for key in ("inner_flat_face_distance", "outer_flat_face_distance"):
            assert f"{key}={kwargs[key]}" in message
        if name == "cylinder_cut":
            assert "fillet_radius" in message
        assert "similar angular positions" in message and "char_length" in message
        assert 'mesh_backend="gmsh" can mesh this shape' in message
    else:
        check_conforming(mesh)
        assert scaled_jacobians(mesh).min() > 0
        hexahedra = function(cell_type="hexahedron", **kwargs)
        assert scaled_jacobians(hexahedra).min() >= HEXAHEDRON_FLOOR


def test_profile_cylinder_worst_accepted_tetrahedra():
    """The guard checks the hexahedra; tetrahedra split from thin cells can score low. The
    lowest tetrahedron quality among 811 accepted shapes of a random sample at the default
    sizes (Task 7 report): a D-shaped cylinder with a tiny inner flat. Pinned so it can't
    silently get worse (measured 0.00134; hexahedra 0.189)."""
    kwargs = {"inner_flat_face_distance": 0.2315, "outer_flat_face_distance": 15.51}
    tetrahedra = structured.cylinder_D_shaped(**kwargs)
    assert scaled_jacobians(tetrahedra).min() >= 0.0013
    hexahedra = structured.cylinder_D_shaped(cell_type="hexahedron", **kwargs)
    assert scaled_jacobians(hexahedra).min() >= HEXAHEDRON_FLOOR


def test_profile_cylinder_guard_keeps_the_fold_error():
    with pytest.raises(ValueError, match="fold") as error:
        structured.cylinder_racetrack(inner_flat_face_distance=0.65, outer_flat_face_distance=18)
    assert "inverted or degenerate" in str(error.value.__cause__)


def test_profile_cylinder_fillet_error_names_side_and_default():
    with pytest.raises(ValueError, match="inner fillet") as error:
        structured.cylinder_cut(inner_flat_face_distance=3.0)
    assert "the default fillet_radius = 3" in str(error.value)


@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
def test_profile_cylinder_thin_floor(cell_type):
    mesh = structured.cylinder_D_shaped(floor_thickness=0.04, cell_type=cell_type)
    check_conforming(mesh)
    assert scaled_jacobians(mesh).min() > 0
    assert mesh.group("INSIDE_BOTTOM").entities.size > 0


@pytest.mark.parametrize(
    "name, kwargs, parameter",
    [
        ("cylinder_racetrack", {"inner_flat_face_distance": 13.0}, "inner_flat_face_distance"),
        ("cylinder_racetrack", {"inner_flat_face_distance": 0.0}, "inner_flat_face_distance"),
        ("cylinder_racetrack", {"outer_flat_face_distance": 21.0}, "outer_flat_face_distance"),
        ("cylinder_racetrack", {"inner_radius": 21.0}, "inner_radius"),
        ("cylinder_racetrack", {"inner_flat_face_distance": 12.0, "outer_flat_face_distance": 11.0},
         "outer_flat_face_distance"),
        ("cylinder_racetrack", {"char_length": 0.0}, "char_length"),
        ("cylinder_D_shaped", {"floor_thickness": 30.0, "roof_thickness": 20.0}, "thickness"),
        ("cylinder_D_shaped", {"roof_thickness": 1e-8}, "roof_thickness"),
        ("cylinder_cut", {"mode": "oval"}, "mode"),
        ("cylinder_cut", {"fillet_radius": 0.0}, "fillet_radius"),
        # The fillet would reach past the y-axis.
        ("cylinder_cut", {"inner_flat_face_distance": 3.0}, "fillet_radius"),
        ("cylinder_cut", {"fillet_radius": 20.0, "inner_radius": 9.0,
                          "inner_flat_face_distance": 8.5, "outer_flat_face_distance": 9.0},
         "outer fillet"),
    ],
)  # fmt: skip
def test_profile_cylinder_bad_dimensions(name, kwargs, parameter):
    with pytest.raises(ValueError, match=parameter):
        getattr(structured, name)(**kwargs)


def test_profiles_segments():
    r = profiles.racetrack(13.0, 10.0)
    assert [s.label for s in r.segments].count("FLAT") == 2
    d = profiles.d_shaped(13.0, 10.0)
    assert [s.label for s in d.segments].count("FLAT") == 1
    c = profiles.cut(13.0, 10.0, "racetrack", 2.0)
    assert {s.label for s in c.segments} == {"CURVED", "FLAT"}
    for profile in (r, d, c):  # closed, counter-clockwise and continuous
        ends = [(s.point(np.array(0.0)), s.point(np.array(1.0))) for s in profile.segments]
        for (_, end), (start, _) in zip(ends, ends[1:] + ends[:1]):
            assert np.allclose(end, start, atol=1e-12)
        samples = np.concatenate([s.point(np.linspace(0, 1, 50)) for s in profile.segments])
        x, y = samples.T
        assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0


def test_profiles_need_matching_segments():
    from cardiac_geometries_core.structured.cylinder import cylinder_blocks

    with pytest.raises(ValueError, match="segment"):
        cylinder_blocks(
            profiles.d_shaped(10.0, 8.0), profiles.racetrack(20.0, 17.0), 40.0, 0.0, 0.0, 10.0
        )


def test_fillets_join_their_arcs():
    """A fillet and its neighbouring arc make one curved segment, continuous, at equal
    steps of arc length; a cut profile has the segments of the profile without fillets."""
    plain, filleted = profiles.racetrack(13.0, 10.0), profiles.cut(13.0, 10.0, "racetrack", 2.0)
    assert [s.label for s in filleted.segments] == [s.label for s in plain.segments]
    assert filleted.quarters == plain.quarters
    joined = filleted.segments[2]  # the fillet, then the arc, above the +x flat
    points = joined.point(np.linspace(0.0, 1.0, 2001))
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert steps.sum() == pytest.approx(joined.length, rel=1e-6)
    assert steps.max() == pytest.approx(steps.min(), rel=1e-3)


def test_profile_cylinders_write_numpy_by_default(tmp_path):
    for name in ("cylinder_racetrack", "cylinder_D_shaped", "cylinder_cut"):
        path = getattr(cgc, name)(mesh_name=tmp_path / f"{name}.msh", cell_type="hexahedron")
        lines = path.read_text().split("$Elements\n")[1].split("$EndElements")[0].splitlines()[1:]
        assert {int(line.split()[1]) for line in lines} == {3, 5}
        with pytest.raises(ValueError, match="numpy"):
            getattr(cgc, name)(
                mesh_name=tmp_path / "x.msh", cell_type="hexahedron", mesh_backend="gmsh"
            )


@pytest.mark.parametrize("cell_type", ["triangle", "quadrilateral", "prism"])
def test_profile_cylinders_reject_other_cell_types(cell_type):
    with pytest.raises(ValueError, match="cell_type"):
        structured.cylinder_racetrack(cell_type=cell_type)
