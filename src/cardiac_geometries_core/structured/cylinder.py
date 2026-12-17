"""The cylinders: O-grid discs and annuli of a profile, stacked in z.

The wall (the annulus from the inner to the outer profile) spans the whole height. A floor
or a roof adds an O-grid disc of the inner profile below or above the cavity, conforming
with the wall along the inner profile. Without a cavity the cylinder is an O-grid disc of
the outer profile, extruded.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from .blocks import Block, cells_along
from .build import build_mesh
from .mesh import Mesh
from .ogrid import SideMarker, annulus_blocks, annulus_depth, ogrid_blocks, ring_depth
from .profiles import Profile, circle, ellipse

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
    :func:`~.ogrid.annulus_blocks`) with one segment per quarter. The labels don't pick
    the markers: the sides are ``INSIDE`` and ``OUTSIDE`` whatever the labels.
    """
    n_quarter = cells_along(max(s.length for s in outer.segments), size)
    cavity = height - floor_thickness - roof_thickness
    if inner is None or cavity <= 0:
        disc = {"s0": "BOTTOM", "s1": "TOP", "outer": "OUTSIDE"}
        n_radial = cells_along(ring_depth(outer), size)
        return ogrid_blocks(
            outer, n_quarter, n_radial, _lift(0.0, height), disc, n_s=cells_along(height, size)
        )

    n_wall = cells_along(annulus_depth(inner, outer), size)
    n_disc = cells_along(ring_depth(inner), size)
    layers = [
        (0.0, floor_thickness, "floor"),
        (floor_thickness, height - roof_thickness, "cavity"),
        (height - roof_thickness, height, "roof"),
    ]
    blocks: List[Block] = []
    for z0, z1, kind in layers:
        if z1 <= z0:
            continue
        lift, n_s = _lift(z0, z1), cells_along(z1 - z0, size)
        wall: Dict[str, SideMarker] = {"outer": "OUTSIDE"}
        if z0 == 0.0:
            wall["s0"] = "BOTTOM"
        if z1 == height:
            wall["s1"] = "TOP"
        if kind == "cavity":
            wall["inner"] = "INSIDE"
        else:  # the floor or roof: a disc of the inner profile inside the wall
            blocks += ogrid_blocks(inner, n_quarter, n_disc, lift, CAPS[kind], n_s=n_s)
        blocks += annulus_blocks(inner, outer, n_quarter, n_wall, lift, wall, n_s=n_s)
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
