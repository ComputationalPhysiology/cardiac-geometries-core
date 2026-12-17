"""Closed 2D profiles in the xy-plane, as sequences of segments, cut into 4 quarters.

An O-grid (:mod:`.ogrid`) spans each quarter with ring blocks, one per segment. Profiles
whose segments correspond one to one (the same kinds, labels and quarters) give
conforming O-grids and annuli between them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Segment:
    """A piece of a profile: ``point(t)`` for ``t`` in [0, 1] runs counter-clockwise.

    ``kind`` is "arc" or "line"; ``label`` ("CURVED" or "FLAT") picks the marker of the
    facets on it, so each facet lies entirely on one kind of surface.
    """

    kind: str
    label: str
    point: Callable[[np.ndarray], np.ndarray]  # t of any shape -> (*t.shape, 2)
    length: float


@dataclass(frozen=True)
class Profile:
    """A closed counter-clockwise curve around the origin.

    ``quarters`` is the number of consecutive segments in each of the 4 quarters, the
    first quarter starting at the first segment. The quarter breakpoints (the first point
    of each quarter) are the corners of the O-grid's centre square, scaled by 0.5.
    """

    segments: Tuple[Segment, ...]
    quarters: Tuple[int, int, int, int] = (1, 1, 1, 1)

    def __post_init__(self) -> None:
        if len(self.quarters) != 4 or min(self.quarters) < 1:
            raise ValueError(f"A profile needs 4 non-empty quarters, got {self.quarters}")
        if sum(self.quarters) != len(self.segments):
            raise ValueError(
                f"The quarters {self.quarters} don't add up to the {len(self.segments)} segments"
            )

    def quarter_segments(self) -> Tuple[Tuple[int, ...], ...]:
        """The indices of the segments of each quarter."""
        bounds = np.concatenate([[0], np.cumsum(self.quarters)])
        return tuple(tuple(range(bounds[q], bounds[q + 1])) for q in range(4))

    def quarter_points(self) -> np.ndarray:
        """The first point of each quarter, shape (4, 2)."""
        return np.array([self.segments[s[0]].point(np.array(0.0)) for s in self.quarter_segments()])


def _ellipse_arc(rx: float, ry: float, start: float) -> Segment:
    """The quarter of the ellipse from parametric angle ``start`` to ``start + pi / 2``,
    at equal steps of the parametric angle."""

    def point(t: np.ndarray) -> np.ndarray:
        angle = start + 0.5 * np.pi * np.asarray(t, dtype=np.float64)
        return np.stack([rx * np.cos(angle), ry * np.sin(angle)], axis=-1)

    samples = point(np.linspace(0.0, 1.0, 257))
    length = float(np.linalg.norm(np.diff(samples, axis=0), axis=1).sum())
    return Segment(kind="arc", label="CURVED", point=point, length=length)


def ellipse(rx: float, ry: float) -> Profile:
    """The ellipse with semi-axes ``rx`` and ``ry`` as 4 quarter arcs, each centred on an
    axis (the first on +x), so the O-grid's centre square is axis-aligned."""
    if not (rx > 0 and ry > 0):
        raise ValueError(f"An ellipse needs positive radii, got rx={rx}, ry={ry}")
    return Profile(segments=tuple(_ellipse_arc(rx, ry, (q - 0.5) * 0.5 * np.pi) for q in range(4)))


def circle(r: float) -> Profile:
    """The circle of radius ``r``: an :func:`ellipse` with equal radii."""
    if not r > 0:
        raise ValueError(f"A circle needs a positive radius, got r={r}")
    return ellipse(r, r)


def _arc(cx: float, cy: float, r: float, start: float, end: float) -> Segment:
    """The arc of the circle around (cx, cy) with radius ``r`` from angle ``start`` to
    ``end`` (counter-clockwise when ``end > start``), at equal angle steps."""

    def point(t: np.ndarray) -> np.ndarray:
        angle = start + (end - start) * np.asarray(t, dtype=np.float64)
        return np.stack([cx + r * np.cos(angle), cy + r * np.sin(angle)], axis=-1)

    return Segment(kind="arc", label="CURVED", point=point, length=abs(end - start) * r)


def _line(a: Tuple[float, float], b: Tuple[float, float]) -> Segment:
    """The straight line from ``a`` to ``b``."""
    pa, pb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)

    def point(t: np.ndarray) -> np.ndarray:
        tt = np.asarray(t, dtype=np.float64)[..., None]
        return (1 - tt) * pa + tt * pb

    return Segment(kind="line", label="FLAT", point=point, length=float(np.linalg.norm(pb - pa)))


def _joined(first: Segment, second: Segment) -> Segment:
    """``first`` then ``second`` as one segment, at equal steps of arc length."""
    length = first.length + second.length
    split = first.length / length

    def point(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        a = first.point(np.clip(t / split, 0.0, 1.0))
        b = second.point(np.clip((t - split) / (1.0 - split), 0.0, 1.0))
        return np.where((t <= split)[..., None], a, b)

    return Segment(kind=first.kind, label=first.label, point=point, length=length)


#: A cut side's quarter ends this fraction of the way from the circle's junction angle to
#: the y-axis. Larger values give the arcs beside the flat more room; smaller values give
#: the O-grid's centre square corners nearer 45 degrees (measured best: 0.3).
BREAKPOINT_FRACTION = 0.3


def junction_angle(radius: float, flat_distance: float, fillet_radius: Optional[float]) -> float:
    """The polar angle (radians) where the circle of ``radius`` meets the flat at
    x = ``flat_distance`` (above the x-axis), or, with a fillet, the fillet's circle."""
    if fillet_radius is None:
        return math.atan2(math.sqrt(radius**2 - flat_distance**2), flat_distance)
    xc = flat_distance - fillet_radius
    return math.atan2(math.sqrt((radius - fillet_radius) ** 2 - xc**2), xc)


#: The cut sides (+x, -x) of each mode.
CUT_MODES = {"racetrack": (True, True), "d_shaped": (True, False)}


def cut(radius: float, flat_distance: float, mode: str, fillet_radius: Optional[float]) -> Profile:
    """The circle of ``radius`` cut by the line x = ``flat_distance`` (``mode``
    "d_shaped") or by x = +/- ``flat_distance`` ("racetrack"), with the corners rounded
    by fillets of ``fillet_radius`` (None: sharp corners).

    Every flat is a segment of its own, so each flat/curved junction is a grid node; a
    fillet joins its neighbouring arc into one curved segment (a segment of its own would
    force a column of thin cells through the wall).
    A cut side is one quarter, from the angle -beta to beta (mirrored at -x), where beta is
    :data:`BREAKPOINT_FRACTION` of the way from the circle's junction to the y-axis; an uncut side's
    quarter spans -45 to 45 degrees. The arcs between are the top and bottom quarters.
    So the segment sequence depends on ``mode`` and on whether there are fillets only.
    """
    if mode not in CUT_MODES:
        raise ValueError(f"mode must be one of {sorted(CUT_MODES)}, got mode={mode!r}")
    if not (math.isfinite(radius) and radius > 0):
        raise ValueError(f"A cut profile needs a positive radius, got radius={radius}")
    if not (math.isfinite(flat_distance) and 0 < flat_distance < radius):
        raise ValueError(
            "The flat distance must be positive and less than the radius, got "
            f"flat_distance={flat_distance}, radius={radius}"
        )
    if fillet_radius is None:
        y_end = math.sqrt(radius**2 - flat_distance**2)
    else:
        xc = flat_distance - fillet_radius
        if not (math.isfinite(fillet_radius) and fillet_radius > 0 and xc > 0):
            raise ValueError(
                "fillet_radius must be positive and less than the flat distance, got "
                f"fillet_radius={fillet_radius}, flat_distance={flat_distance}"
            )
        if not fillet_radius < radius - flat_distance:
            raise ValueError(
                "fillet_radius must be less than radius - flat distance, got "
                f"fillet_radius={fillet_radius}, radius={radius}, flat_distance={flat_distance}"
            )
        y_end = math.sqrt((radius - fillet_radius) ** 2 - xc**2)  # the fillet's centre
    theta = junction_angle(radius, flat_distance, fillet_radius)
    beta = theta + BREAKPOINT_FRACTION * (0.5 * math.pi - theta)

    def side(cut_here: bool) -> List[Segment]:
        """The quarter around +x, from angle -beta (or -45 degrees) to beta (45)."""
        if not cut_here:
            return [_arc(0.0, 0.0, radius, -0.25 * math.pi, 0.25 * math.pi)]
        d = flat_distance
        lower = _arc(0.0, 0.0, radius, -beta, -theta)
        upper = _arc(0.0, 0.0, radius, theta, beta)
        if fillet_radius is not None:  # each fillet joins its arc: one curved segment
            xc = d - fillet_radius
            lower = _joined(lower, _arc(xc, -y_end, fillet_radius, -theta, 0.0))
            upper = _joined(_arc(xc, y_end, fillet_radius, 0.0, theta), upper)
        return [lower, _line((d, -y_end), (d, y_end)), upper]

    def rotated(segment: Segment) -> Segment:
        """The segment turned by 180 degrees."""
        return Segment(segment.kind, segment.label, lambda t: -segment.point(t), segment.length)

    pos, neg = CUT_MODES[mode]
    right = side(pos)
    left = [rotated(s) for s in side(neg)]
    b_right = beta if pos else 0.25 * math.pi
    b_left = beta if neg else 0.25 * math.pi
    top = _arc(0.0, 0.0, radius, b_right, math.pi - b_left)
    bottom = _arc(0.0, 0.0, radius, math.pi + b_left, 2 * math.pi - b_right)
    segments = (*right, top, *left, bottom)
    return Profile(segments=segments, quarters=(len(right), 1, len(left), 1))


def racetrack(radius: float, flat_distance: float) -> Profile:
    """The circle of ``radius`` cut by the lines x = +/- ``flat_distance``."""
    return cut(radius, flat_distance, "racetrack", None)


def d_shaped(radius: float, flat_distance: float) -> Profile:
    """The circle of ``radius`` cut by the line x = ``flat_distance``."""
    return cut(radius, flat_distance, "d_shaped", None)
