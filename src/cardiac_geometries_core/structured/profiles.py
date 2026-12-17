"""Closed 2D profiles in the xy-plane, as sequences of segments, cut into 4 quarters.

An O-grid (:mod:`.ogrid`) spans each quarter with ring blocks, one per segment. Profiles
whose segments correspond one to one (the same kinds, labels and quarters) give
conforming O-grids and annuli between them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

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
