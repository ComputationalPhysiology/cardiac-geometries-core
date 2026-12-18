"""The O-grid: blocks of the disc bounded by a profile, and of the annulus between two.

The disc is a centre square, with corners at 0.5 times the profile's quarter points, and a
ring of blocks, one per profile segment, from the square's edges out to the profile. Both
are 2D maps lifted into 3D by ``map3d(x, y, s)``, with a third parameter ``s`` in [0, 1]
(the height of a cylinder layer, the depth through an LV wall).

Block parameters: in a ring or annulus block, ``u`` runs along the segment (its ``t``),
``v`` outwards and ``w`` is ``s``. Two discs or annuli conform along a profile when they
use the same profile there and the same cell counts along its segments.
"""

from __future__ import annotations

from typing import Callable, List, Mapping, Sequence, Tuple, Union

import numpy as np

from .blocks import Block, cells_along
from .profiles import Profile

#: map3d(x, y, s) -> points (..., 3), for arrays of one shape.
Lift = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
#: The marker of a profile side: one name, or a name per segment label ("CURVED", "FLAT").
SideMarker = Union[str, Mapping[str, str]]
#: Cells along each segment: one count per quarter (profiles with one segment per
#: quarter), or one count per segment.
Counts = Union[int, Sequence[int]]

#: The centre square's corners are this times the profile's quarter points.
CENTRE_SCALE = 0.5


def segment_cells(profile: Profile, n_quarter: Counts) -> Tuple[int, ...]:
    """The number of cells along each segment of ``profile``.

    An int is the count per quarter, for profiles with one segment per quarter; a sequence
    gives one count per segment. Opposite quarters need the same total (the centre square
    is a structured grid).
    """
    if isinstance(n_quarter, (int, np.integer)):
        if profile.quarters != (1, 1, 1, 1):
            raise ValueError(
                f"A profile with quarters of {profile.quarters} segments needs a cell count "
                "per segment, not one per quarter"
            )
        counts: Tuple[int, ...] = (int(n_quarter),) * 4
    else:
        counts = tuple(int(n) for n in n_quarter)
        if len(counts) != len(profile.segments):
            raise ValueError(
                f"Need one cell count per segment ({len(profile.segments)}), got {counts}"
            )
    if min(counts) < 1:
        raise ValueError(f"Every segment needs at least one cell, got {counts}")
    totals = [sum(counts[i] for i in seg) for seg in profile.quarter_segments()]
    if totals[0] != totals[2] or totals[1] != totals[3]:
        raise ValueError(f"Opposite quarters need the same number of cells, got {totals}")
    return counts


def segment_counts(profiles: Sequence[Profile], size: float) -> Tuple[int, ...]:
    """Cells of about ``size`` along each segment of corresponding ``profiles`` (the same
    quarters), for the longest of each segment's versions.

    Where opposite quarters' totals differ, the smaller one gets the missing cells, one at
    a time on its segment with the longest cells, so the centre square stays a grid.
    """
    lengths = np.max([[s.length for s in p.segments] for p in profiles], axis=0)
    counts = [cells_along(float(length), size) for length in lengths]
    quarters = profiles[0].quarter_segments()
    for a, b in ((0, 2), (1, 3)):
        while True:
            totals = [sum(counts[i] for i in quarters[q]) for q in (a, b)]
            if totals[0] == totals[1]:
                break
            short = quarters[a] if totals[0] < totals[1] else quarters[b]
            longest = max(short, key=lambda i: lengths[i] / counts[i])
            counts[longest] += 1
    return tuple(counts)


def _side(marker: SideMarker, label: str) -> str:
    return marker if isinstance(marker, str) else marker[label]


def _square_edge(corners: np.ndarray, q: int, t: np.ndarray) -> np.ndarray:
    """The point at ``t`` along the centre square's edge from corner ``q`` to ``q + 1``."""
    t = np.asarray(t, dtype=np.float64)[..., None]
    return (1 - t) * corners[q] + t * corners[(q + 1) % 4]


def ring_depth(profile: Profile, centre_scale: float = CENTRE_SCALE) -> float:
    """The largest distance from the centre square's edge to the profile, along a ring
    block's radial lines: the length the radial cells of the ring span."""
    corners = centre_scale * profile.quarter_points()
    t = np.linspace(0.0, 1.0, 33)
    depth = 0.0
    for q, segments in enumerate(profile.quarter_segments()):
        for k, s in enumerate(segments):
            edge_t = (k + t) / len(segments)  # sampling only; the cells follow the counts
            gap = profile.segments[s].point(t) - _square_edge(corners, q, edge_t)
            depth = max(depth, float(np.linalg.norm(gap, axis=-1).max()))
    return depth


def annulus_depth(inner: Profile, outer: Profile) -> float:
    """The largest distance between corresponding points of ``inner`` and ``outer``: the
    length the radial cells of an annulus span."""
    t = np.linspace(0.0, 1.0, 33)
    return max(
        float(np.linalg.norm(b.point(t) - a.point(t), axis=-1).max())
        for a, b in zip(inner.segments, outer.segments)
    )


def _faces(**sides: object) -> dict:
    return {face: name for face, name in sides.items() if name is not None}


def ogrid_blocks(
    outer: Profile,
    n_quarter: Counts,
    n_radial: int,
    map3d: Lift,
    faces: Mapping[str, SideMarker],
    n_s: int = 1,
    centre_scale: float = CENTRE_SCALE,
) -> List[Block]:
    """The centre square and the ring blocks of the disc bounded by ``outer``.

    Args:
        outer: The disc's boundary.
        n_quarter: Cells along the profile, see :func:`segment_cells`.
        n_radial: Cells from the centre square out to the profile.
        map3d: Lifts a disc point ``(x, y)`` and the third parameter ``s`` into 3D.
        faces: The markers of the disc's boundary: ``"s0"`` and ``"s1"`` (the faces
            ``s = 0`` and ``s = 1``) and ``"outer"`` (the rim; a name, or a name per segment
            label). Leave a key out where the disc meets another block.
        n_s: Cells along ``s``.
        centre_scale: The centre square's corners are this times the profile's quarter
            points (pass the same value to :func:`ring_depth`).
    """
    counts = segment_cells(outer, n_quarter)
    corners = centre_scale * outer.quarter_points()
    quarters = outer.quarter_segments()
    s0, s1 = faces.get("s0"), faces.get("s1")

    def square(u, v, w):
        uu, vv = u[..., None], v[..., None]
        xy = (
            (1 - uu) * (1 - vv) * corners[0]
            + uu * (1 - vv) * corners[1]
            + uu * vv * corners[2]
            + (1 - uu) * vv * corners[3]
        )
        return map3d(xy[..., 0], xy[..., 1], w)

    n_u = sum(counts[i] for i in quarters[0])
    n_v = sum(counts[i] for i in quarters[1])
    blocks = [Block(square, (n_u, n_v, n_s), _faces(w0=s0, w1=s1))]

    for q, segments in enumerate(quarters):
        total = sum(counts[i] for i in segments)
        before = 0
        for i in segments:
            segment = outer.segments[i]

            def ring(u, v, w, q=q, start=before, n=counts[i], total=total, segment=segment):
                edge = _square_edge(corners, q, (start + u * n) / total)
                vv = v[..., None]
                xy = (1 - vv) * edge + vv * segment.point(u)
                return map3d(xy[..., 0], xy[..., 1], w)

            rim = faces.get("outer")
            v1 = None if rim is None else _side(rim, segment.label)
            blocks.append(Block(ring, (counts[i], n_radial, n_s), _faces(v1=v1, w0=s0, w1=s1)))
            before += counts[i]
    return blocks


def check_corresponding(inner: Profile, outer: Profile) -> None:
    """Raise ValueError unless the profiles have the same quarters and segment labels."""
    if inner.quarters != outer.quarters or [s.label for s in inner.segments] != [
        s.label for s in outer.segments
    ]:
        raise ValueError(
            "The inner and outer profiles need corresponding segments, got the labels "
            f"{[s.label for s in inner.segments]} and {[s.label for s in outer.segments]}"
        )


def annulus_blocks(
    inner: Profile,
    outer: Profile,
    n_quarter: Counts,
    n_radial: int,
    map3d: Lift,
    faces: Mapping[str, SideMarker],
    n_s: int = 1,
) -> List[Block]:
    """The blocks between ``inner`` and ``outer``, one per segment, blending linearly
    between the two profiles at the same segment parameter.

    ``inner`` and ``outer`` need corresponding segments. ``faces`` has the keys ``"s0"``,
    ``"s1"``, ``"inner"`` and ``"outer"`` (see :func:`ogrid_blocks`); along ``inner`` the
    annulus conforms with an :func:`ogrid_blocks` disc of ``inner`` with the same counts.
    """
    check_corresponding(inner, outer)
    counts = segment_cells(outer, n_quarter)
    s0, s1 = faces.get("s0"), faces.get("s1")
    blocks = []
    for i, (a, b) in enumerate(zip(inner.segments, outer.segments)):

        def wall(u, v, w, a=a, b=b):
            vv = v[..., None]
            xy = (1 - vv) * a.point(u) + vv * b.point(u)
            return map3d(xy[..., 0], xy[..., 1], w)

        sides = {key: faces.get(key) for key in ("inner", "outer")}
        v0 = None if sides["inner"] is None else _side(sides["inner"], a.label)
        v1 = None if sides["outer"] is None else _side(sides["outer"], b.label)
        blocks.append(Block(wall, (counts[i], n_radial, n_s), _faces(v0=v0, v1=v1, w0=s0, w1=s1)))
    return blocks
