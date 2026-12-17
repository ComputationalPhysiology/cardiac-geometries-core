"""The cylinders: O-grid discs and annuli of a profile, stacked in z.

The wall (the annulus from the inner to the outer profile) spans the whole height. A floor
or a roof adds an O-grid disc of the inner profile below or above the cavity, conforming
with the wall along the inner profile. Without a cavity the cylinder is an O-grid disc of
the outer profile, extruded.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from .blocks import Block, cells_along
from .build import build_mesh
from .mesh import Mesh
from .ogrid import (
    SideMarker,
    annulus_blocks,
    annulus_depth,
    check_corresponding,
    ogrid_blocks,
    ring_depth,
    segment_counts,
)
from .profiles import (
    CUT_MODES,
    Profile,
    circle,
    cut,
    d_shaped,
    ellipse,
    junction_angle,
    racetrack,
)

MARKERS = {
    "INSIDE": (2, 1),
    "OUTSIDE": (2, 2),
    "TOP": (2, 3),
    "BOTTOM": (2, 4),
    "VOLUME": (3, 5),
    "INSIDE_TOP": (2, 6),
    "INSIDE_BOTTOM": (2, 7),
    "INSIDE_CURVED": (2, 8),
    "INSIDE_FLAT": (2, 9),
    "OUTSIDE_CURVED": (2, 10),
    "OUTSIDE_FLAT": (2, 11),
}
#: The thinnest floor, roof or cavity, relative to the height (0 is allowed).
THINNEST_LAYER = 1e-6
# The markers of the faces below (s0) and above (s1) the floor's and the roof's discs.
CAPS = {"floor": {"s0": "BOTTOM", "s1": "INSIDE_BOTTOM"}, "roof": {"s0": "INSIDE_TOP", "s1": "TOP"}}


def _check_positive(**values: float) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive, got {name}={value}")


def _check_heights(height: float, floor_thickness: float, roof_thickness: float) -> None:
    _check_positive(height=height)
    for name, value in (("floor_thickness", floor_thickness), ("roof_thickness", roof_thickness)):
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be non-negative, got {name}={value}")
    if floor_thickness + roof_thickness > height:
        raise ValueError(
            "Floor and roof thickness combined must be less than the total cylinder height, "
            f"got floor_thickness={floor_thickness}, roof_thickness={roof_thickness}, "
            f"height={height}"
        )
    # Thinner layers would merge their nodes (blocks.MERGE_TOLERANCE) into degenerate cells.
    thinnest = THINNEST_LAYER * height
    cavity = height - floor_thickness - roof_thickness
    for name, value in (
        ("floor_thickness", floor_thickness),
        ("roof_thickness", roof_thickness),
        ("height - floor_thickness - roof_thickness (the cavity)", cavity),
    ):
        if 0 < value < thinnest:
            raise ValueError(
                f"{name} = {value} is too thin to mesh: make it 0 or at least "
                f"{THINNEST_LAYER:g} * height = {thinnest:g}"
            )


def _lift(z0: float, z1: float):
    def lift(x: np.ndarray, y: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.stack([x, y, z0 + (z1 - z0) * np.asarray(s, dtype=np.float64)], axis=-1)

    return lift


def _cell_size(profile: Profile, counts: Sequence[int], size: float) -> float:
    """The size of the cells across the profile's rings and along z: the mean cell length
    along ``profile``, at most ``size``. Short segments get at least one cell, which makes
    the cells along the profile shorter than ``size``; matching them keeps the cells (and
    the tetrahedra they split into) from getting thin."""
    return min(size, sum(s.length for s in profile.segments) / sum(counts))


def cylinder_blocks(
    inner: Optional[Profile],
    outer: Profile,
    height: float,
    floor_thickness: float,
    roof_thickness: float,
    size: float,
) -> List[Block]:
    """The blocks of the cylinder from z = 0 to ``height`` between the profiles ``inner``
    and ``outer`` (``inner`` None: solid), with cells of about ``size``.

    The profiles need corresponding segments (the same labels and quarters, see
    :func:`~.ogrid.check_corresponding`). Profiles with flats mark their sides
    ``INSIDE_CURVED``/``INSIDE_FLAT`` and ``OUTSIDE_CURVED``/``OUTSIDE_FLAT`` by segment
    label; the others ``INSIDE`` and ``OUTSIDE``.
    """
    flats = any(s.label == "FLAT" for s in outer.segments)
    inside: SideMarker = {"CURVED": "INSIDE_CURVED", "FLAT": "INSIDE_FLAT"} if flats else "INSIDE"
    outside: SideMarker = (
        {"CURVED": "OUTSIDE_CURVED", "FLAT": "OUTSIDE_FLAT"} if flats else "OUTSIDE"
    )
    cavity = height - floor_thickness - roof_thickness
    if inner is None or cavity <= 0:
        counts = segment_counts([outer], size)
        cell = _cell_size(outer, counts, size)
        disc = {"s0": "BOTTOM", "s1": "TOP", "outer": outside}
        n_radial = cells_along(ring_depth(outer), cell)
        return ogrid_blocks(
            outer, counts, n_radial, _lift(0.0, height), disc, n_s=cells_along(height, cell)
        )

    check_corresponding(inner, outer)
    counts = segment_counts([inner, outer], size)
    cell = _cell_size(outer, counts, size)
    n_wall = cells_along(annulus_depth(inner, outer), cell)
    n_disc = cells_along(ring_depth(inner), cell)
    layers = [
        (0.0, floor_thickness, "floor"),
        (floor_thickness, height - roof_thickness, "cavity"),
        (height - roof_thickness, height, "roof"),
    ]
    blocks: List[Block] = []
    for z0, z1, kind in layers:
        if z1 <= z0:
            continue
        lift, n_s = _lift(z0, z1), cells_along(z1 - z0, cell)
        wall: Dict[str, SideMarker] = {"outer": outside}
        if z0 == 0.0:
            wall["s0"] = "BOTTOM"
        if z1 == height:
            wall["s1"] = "TOP"
        if kind == "cavity":
            wall["inner"] = inside
        else:  # the floor or roof: a disc of the inner profile inside the wall
            blocks += ogrid_blocks(inner, counts, n_disc, lift, CAPS[kind], n_s=n_s)
        blocks += annulus_blocks(inner, outer, counts, n_wall, lift, wall, n_s=n_s)
    return blocks


def cylinder(
    inner_radius: float = 10.0,
    outer_radius: float = 15.0,
    height: float = 40.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    char_length: float = 5.0,
    cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh:
    """The thick circular cylinder along z, from z = 0 to ``height``, with the cavity
    ``r < inner_radius`` for ``floor_thickness < z < height - roof_thickness``.

    ``inner_radius`` 0, or no cavity height, gives a solid cylinder. Cells are about
    ``char_length`` in size. ``cell_type`` is "tetrahedron" or "hexahedron".
    """
    _check_positive(outer_radius=outer_radius, char_length=char_length)
    if not (math.isfinite(inner_radius) and 0 <= inner_radius < outer_radius):
        raise ValueError(
            "inner_radius must be at least 0 and less than outer_radius, got "
            f"inner_radius={inner_radius}, outer_radius={outer_radius}"
        )
    _check_heights(height, floor_thickness, roof_thickness)
    inner = circle(inner_radius) if inner_radius > 0 else None
    blocks = cylinder_blocks(
        inner, circle(outer_radius), height, floor_thickness, roof_thickness, char_length
    )
    return build_mesh(blocks, cell_type, order, MARKERS)


def cylinder_elliptical(
    inner_radius_x: float = 10.0,
    outer_radius_x: float = 20.0,
    inner_radius_y: Optional[float] = None,
    outer_radius_y: Optional[float] = None,
    height: float = 40.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    char_length: float = 10.0,
    cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh:
    """The thick elliptical cylinder: as :func:`cylinder`, with the inner and outer
    ellipses' semi-axes along x and y (a ``_y`` radius None means the ``_x`` one).

    Both inner radii 0 give a solid cylinder.
    """
    if inner_radius_y is None:
        inner_radius_y = inner_radius_x
    if outer_radius_y is None:
        outer_radius_y = outer_radius_x
    _check_positive(
        outer_radius_x=outer_radius_x, outer_radius_y=outer_radius_y, char_length=char_length
    )
    radii = {"inner_radius_x": inner_radius_x, "inner_radius_y": inner_radius_y}
    for (name, value), bound in zip(radii.items(), (outer_radius_x, outer_radius_y)):
        if not (math.isfinite(value) and 0 <= value < bound):
            axis = name[-1]
            raise ValueError(
                f"{name} must be at least 0 and less than outer_radius_{axis}, got "
                f"{name}={value}, outer_radius_{axis}={bound}"
            )
    if (inner_radius_x == 0) != (inner_radius_y == 0):
        raise ValueError(
            "inner_radius_x and inner_radius_y must both be positive (a cavity) or both 0 "
            f"(solid), got inner_radius_x={inner_radius_x}, inner_radius_y={inner_radius_y}"
        )
    _check_heights(height, floor_thickness, roof_thickness)
    inner = ellipse(inner_radius_x, inner_radius_y) if inner_radius_x > 0 else None
    outer = ellipse(outer_radius_x, outer_radius_y)
    blocks = cylinder_blocks(inner, outer, height, floor_thickness, roof_thickness, char_length)
    return build_mesh(blocks, cell_type, order, MARKERS)


def _check_cut_sides(
    inner_radius: float,
    outer_radius: float,
    inner_flat_face_distance: float,
    outer_flat_face_distance: float,
) -> None:
    """The radii and flat distances of a cylinder with flat sides: 0 < flat < radius on
    each side, and the inner side strictly inside the outer one."""
    _check_positive(outer_radius=outer_radius)
    if not (math.isfinite(inner_radius) and 0 < inner_radius < outer_radius):
        raise ValueError(
            "inner_radius must be positive and less than outer_radius, got "
            f"inner_radius={inner_radius}, outer_radius={outer_radius}"
        )
    for side, radius, flat in (
        ("inner", inner_radius, inner_flat_face_distance),
        ("outer", outer_radius, outer_flat_face_distance),
    ):
        if not (math.isfinite(flat) and 0 < flat < radius):
            raise ValueError(
                f"{side}_flat_face_distance must be positive and less than {side}_radius, got "
                f"{side}_flat_face_distance={flat}, {side}_radius={radius}"
            )
    if not inner_flat_face_distance < outer_flat_face_distance:
        raise ValueError(
            "outer_flat_face_distance must be greater than inner_flat_face_distance, got "
            f"inner_flat_face_distance={inner_flat_face_distance}, "
            f"outer_flat_face_distance={outer_flat_face_distance}"
        )


#: The flat sides the numpy mesher accepts, as junction angles (where a flat meets its
#: circle or fillet, see :func:`~.profiles.junction_angle`), from a sweep of the flat
#: distances of all three generators at their default sizes, open and closed: accepted
#: shapes give a smallest scaled Jacobian of at least 0.1 (hexahedra) and 0.05
#: (tetrahedra). Beyond them the wall's cells at the flats' ends get sharp or fold.
LARGEST_INNER_JUNCTION = math.radians(70.0)
JUNCTION_MISMATCH = (0.0, math.radians(28.0))


def _check_junctions(
    inner_flat_face_distance: float,
    outer_flat_face_distance: float,
    inner_angle: float,
    outer_angle: float,
) -> None:
    """Reject flats the O-grid can't mesh well (see :data:`JUNCTION_MISMATCH`)."""
    values = (
        f"inner_flat_face_distance={inner_flat_face_distance}, "
        f"outer_flat_face_distance={outer_flat_face_distance}"
    )
    gmsh = 'mesher="gmsh" can mesh this shape'
    if inner_angle > LARGEST_INNER_JUNCTION:
        raise ValueError(
            f"inner_flat_face_distance is too small for the numpy mesher ({values}): the "
            f"inner flat meets its circle at {math.degrees(inner_angle):.1f} degrees, more "
            f"than {math.degrees(LARGEST_INNER_JUNCTION):g}; {gmsh}"
        )
    low, high = JUNCTION_MISMATCH
    mismatch = inner_angle - outer_angle
    if not low <= mismatch <= high:
        raise ValueError(
            "inner_flat_face_distance and outer_flat_face_distance don't match for the numpy "
            f"mesher ({values}): the flats meet their circles at "
            f"{math.degrees(inner_angle):.1f} (inner) and {math.degrees(outer_angle):.1f} "
            f"(outer) degrees, a difference of {math.degrees(mismatch):.1f}; it must be "
            f"{math.degrees(low):g} to {math.degrees(high):g}; {gmsh}"
        )


def _cut_cylinder(
    inner: Profile,
    outer: Profile,
    height: float,
    floor_thickness: float,
    roof_thickness: float,
    char_length: float,
    cell_type: str,
    order: int,
) -> Mesh:
    blocks = cylinder_blocks(inner, outer, height, floor_thickness, roof_thickness, char_length)
    return build_mesh(blocks, cell_type, order, MARKERS)


def cylinder_racetrack(
    inner_radius: float = 13.0,
    outer_radius: float = 20.0,
    height: float = 40.0,
    inner_flat_face_distance: float = 10.0,
    outer_flat_face_distance: float = 17.0,
    char_length: float = 10.0,
    cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh:
    """The open thick cylinder along z, from z = 0 to ``height``, whose inner and outer
    circles are cut at x = +/- their flat-face distances.

    The sides are marked ``INSIDE_CURVED``/``INSIDE_FLAT`` and
    ``OUTSIDE_CURVED``/``OUTSIDE_FLAT``. ``cell_type`` is "tetrahedron" or "hexahedron".
    """
    _check_cut_sides(inner_radius, outer_radius, inner_flat_face_distance, outer_flat_face_distance)
    _check_positive(char_length=char_length)
    _check_heights(height, 0.0, 0.0)
    _check_junctions(
        inner_flat_face_distance,
        outer_flat_face_distance,
        junction_angle(inner_radius, inner_flat_face_distance, None),
        junction_angle(outer_radius, outer_flat_face_distance, None),
    )
    return _cut_cylinder(
        racetrack(inner_radius, inner_flat_face_distance),
        racetrack(outer_radius, outer_flat_face_distance),
        height,
        0.0,
        0.0,
        char_length,
        cell_type,
        order,
    )


def cylinder_D_shaped(
    inner_radius: float = 10.0,
    outer_radius: float = 20.0,
    height: float = 40.0,
    inner_flat_face_distance: float = 5.0,
    outer_flat_face_distance: float = 15.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    char_length: float = 10.0,
    cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh:
    """As :func:`cylinder_racetrack`, cut at +x only, with the floor and roof of
    :func:`cylinder` (no cavity height gives a solid cylinder)."""
    _check_cut_sides(inner_radius, outer_radius, inner_flat_face_distance, outer_flat_face_distance)
    _check_positive(char_length=char_length)
    _check_heights(height, floor_thickness, roof_thickness)
    _check_junctions(
        inner_flat_face_distance,
        outer_flat_face_distance,
        junction_angle(inner_radius, inner_flat_face_distance, None),
        junction_angle(outer_radius, outer_flat_face_distance, None),
    )
    return _cut_cylinder(
        d_shaped(inner_radius, inner_flat_face_distance),
        d_shaped(outer_radius, outer_flat_face_distance),
        height,
        floor_thickness,
        roof_thickness,
        char_length,
        cell_type,
        order,
    )


def cylinder_cut(
    mode: str = "racetrack",
    inner_radius: float = 13.0,
    outer_radius: float = 20.0,
    height: float = 40.0,
    inner_flat_face_distance: float = 10.0,
    outer_flat_face_distance: float = 17.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    fillet_radius: Optional[float] = None,
    char_length: float = 2.0,
    cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh:
    """The racetrack (``mode`` "racetrack") or D-shaped ("d_shaped") cylinder with its
    corners rounded by fillets, which are marked CURVED.

    As in the gmsh version, ``fillet_radius`` None means the smaller of the two gaps
    radius - flat distance, and each side's fillet is at most 0.99 of its own gap.
    """
    if mode not in CUT_MODES:
        raise ValueError(f"mode must be one of {sorted(CUT_MODES)}, got mode={mode!r}")
    _check_cut_sides(inner_radius, outer_radius, inner_flat_face_distance, outer_flat_face_distance)
    _check_positive(char_length=char_length)
    _check_heights(height, floor_thickness, roof_thickness)
    gaps = (inner_radius - inner_flat_face_distance, outer_radius - outer_flat_face_distance)
    given = fillet_radius
    if fillet_radius is None:
        fillet_radius = min(gaps)
    if not (math.isfinite(fillet_radius) and fillet_radius > 0):
        raise ValueError(f"fillet_radius must be positive, got fillet_radius={fillet_radius}")
    inner_fillet, outer_fillet = (min(fillet_radius, 0.99 * gap) for gap in gaps)
    for side, fillet, flat in (
        ("inner", inner_fillet, inner_flat_face_distance),
        ("outer", outer_fillet, outer_flat_face_distance),
    ):
        if not fillet < flat:
            source = (
                f"fillet_radius={given}"
                if given is not None
                else f"fillet_radius=None, which means the smaller gap {fillet_radius:g}"
            )
            raise ValueError(
                f"The {side} fillet ({fillet:g}) must be less than {side}_flat_face_distance "
                f"({flat:g}) for the numpy mesher, or it reaches past the y-axis ({source}); "
                'pass a smaller fillet_radius, or use mesher="gmsh"'
            )
    inner = cut(inner_radius, inner_flat_face_distance, mode, inner_fillet)
    outer = cut(outer_radius, outer_flat_face_distance, mode, outer_fillet)
    _check_junctions(
        inner_flat_face_distance,
        outer_flat_face_distance,
        junction_angle(inner_radius, inner_flat_face_distance, inner_fillet),
        junction_angle(outer_radius, outer_flat_face_distance, outer_fillet),
    )
    return _cut_cylinder(
        inner,
        outer,
        height,
        floor_thickness,
        roof_thickness,
        char_length,
        cell_type,
        order,
    )
