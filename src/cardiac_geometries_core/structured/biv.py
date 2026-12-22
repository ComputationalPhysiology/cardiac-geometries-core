"""The BiV layout: a hexahedral biventricle between four surfaces.

The layout works in the LV's surface coordinates ``(t, theta)`` (``t`` from the apex, 0, to the
base, 1), as :func:`~.lv.lv_surface_blocks`. On the LV epicardium two U-shaped curves start and
end on the base: the *cavity edge*, where the RV cavity meets the septum, and the *wall edge*,
where the RV's outer wall meets the LV epicardium. This module traces such curves
(:func:`trace_edge`) and casts rays to the RV surfaces (:func:`ellipsoid_ray`).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from .blocks import Block, cells_along
from .build import build_mesh
from .lv import SurfaceMap
from .mesh import Mesh

#: ``(origins (..., 3), directions (..., 3)) -> distance (...)``: the ``lam`` of the first
#: crossing of the surface at or past the origin, ``origin + lam * direction``, in units of the
#: direction's length (about 0 for an origin on the surface); NaN for a ray that misses.
RaySurface = Callable[[np.ndarray, np.ndarray], np.ndarray]
#: ``level(points (..., 3)) -> (...)``: negative inside a surface, zero on it.
Level = Callable[[np.ndarray], np.ndarray]


class EdgeCurve:
    """A curve on an LV surface: ``sigma (...) -> (t, theta)`` stacked, shape ``(..., 2)``.

    ``sigma`` runs from 0 to 1 by normalised arc length (in 3D, on the surface it was traced
    on), from the end with the larger ``theta`` to the other. ``length`` is that arc length and
    ``ends`` the ``theta`` of the two ends (both on the base, ``t = 1``).
    """

    def __init__(
        self,
        evaluate: Callable[[np.ndarray], np.ndarray],
        length: float,
        ends: Tuple[float, float],
    ):
        self._evaluate = evaluate
        self.length = length
        self.ends = ends

    def __call__(self, sigma) -> np.ndarray:
        return self._evaluate(np.asarray(sigma, dtype=np.float64))


def ellipsoid_level(centre: Sequence[float], radii: Sequence[float]) -> Level:
    """The level function ``sum(((p - centre) / radii)**2) - 1`` of an ellipsoid."""
    c = np.asarray(centre, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)

    def level(points: np.ndarray) -> np.ndarray:
        q = (np.asarray(points, dtype=np.float64) - c) / r
        return (q * q).sum(axis=-1) - 1.0

    return level


def ellipsoid_ray(centre: Sequence[float], radii: Sequence[float]) -> RaySurface:
    """Where rays leave an ellipsoid, in closed form (see :data:`RaySurface`)."""
    c = np.asarray(centre, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)

    def ray(origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
        q = (np.asarray(origins, dtype=np.float64) - c) / r
        d = np.asarray(directions, dtype=np.float64) / r
        a = (d * d).sum(axis=-1)
        b = 2 * (q * d).sum(axis=-1)
        cc = (q * q).sum(axis=-1) - 1.0
        disc = b * b - 4 * a * cc
        with np.errstate(invalid="ignore"):
            return np.where(disc >= 0, (-b + np.sqrt(np.maximum(disc, 0.0))) / (2 * a), np.nan)

    return ray


def ellipsoid_map(centre: Sequence[float], radii: Sequence[float], base_z: float) -> SurfaceMap:
    """An ellipsoid truncated at ``z = base_z`` as a map ``(t, theta) -> points``.

    ``(cx + rx sin(mu) cos(theta), cy + ry sin(mu) sin(theta), cz - rz cos(mu))`` with
    ``mu = t * arccos(-(base_z - cz) / rz)``: ``t = 0`` is the apex (lowest point) and ``t = 1``
    lies on ``z = base_z``.

    Raises:
        ValueError: if ``base_z`` does not cut the ellipsoid.
    """
    cx, cy, cz = (float(v) for v in centre)
    rx, ry, rz = (float(v) for v in radii)
    if not -rz < base_z - cz < rz:
        raise ValueError(
            f"base_z={base_z} does not cut the ellipsoid (z in ({cz - rz}, {cz + rz}))"
        )
    mu_base = math.acos(-(base_z - cz) / rz)

    def surface(t: np.ndarray, theta: np.ndarray) -> np.ndarray:
        mu = mu_base * np.asarray(t, dtype=np.float64)
        theta = np.asarray(theta, dtype=np.float64)
        s = np.sin(mu)
        return np.stack(
            [cx + rx * s * np.cos(theta), cy + ry * s * np.sin(theta), cz - rz * np.cos(mu)],
            axis=-1,
        )

    return surface


#: Step of the contour following that traces an edge, in disc units (the base rim has radius 1).
TRACE_STEP = 4e-3
#: Give up tracing an edge after this many steps.
MAX_TRACE_STEPS = 20000


def trace_edge(surface: SurfaceMap, level: Level, theta0: float) -> EdgeCurve:
    """The curve on ``surface`` where ``level`` changes sign, around the meridian ``theta0``.

    The *inside* (``level < 0``) is the region around ``theta0`` at the base. It must reach the
    base on both sides of ``theta0`` and leave out the apex; its edge is followed from one end
    on the base to the other, in disc coordinates ``(X, Y) = t (cos theta, sin theta)``.

    Raises:
        ValueError: if the inside does not cross the base, encloses the apex, or its edge does
            not come back to the base at its other end or crosses itself.
    """

    def from_disc(p):  # disc coordinates rotated so that theta0 lies along +X
        t = np.hypot(p[..., 0], p[..., 1])
        return t, np.arctan2(p[..., 1], p[..., 0]) + theta0

    def g(p):  # the level on the surface at disc points p (..., 2)
        t, theta = from_disc(p)
        return level(surface(t, theta))

    def grad(p):
        h = 1e-7
        ex, ey = np.array([h, 0.0]), np.array([0.0, h])
        return np.stack([g(p + ex) - g(p - ex), g(p + ey) - g(p - ey)], axis=-1) / (2 * h)

    def correct(p, steps=2):  # Newton along the gradient, back onto the curve
        for _ in range(steps):
            n = grad(p)
            p = p - (g(p) / (n * n).sum(axis=-1))[..., None] * n
        return p

    def rim(phi):
        return np.stack([np.cos(phi), np.sin(phi)], axis=-1)

    # the ends: the inside arc of the base rim around theta0
    phis = np.linspace(0.0, math.pi, 4001)
    if not (g(rim(np.array(0.0))) < 0):
        raise ValueError(f"The region at theta0={theta0} does not cross the base (t = 1)")
    ends = []
    for sign in (1.0, -1.0):
        outside = np.flatnonzero(g(rim(sign * phis)) >= 0)
        if outside.size == 0:
            raise ValueError("The region does not cross the base: the whole base rim is inside")
        k = outside[0]
        ends.append(sign * brentq(lambda a: g(rim(np.array(sign * a))), phis[k - 1], phis[k]))
    phi_hi, phi_lo = ends  # phi_hi > 0 > phi_lo
    if g(np.zeros(2)) < 0:
        raise ValueError("The region encloses the apex")

    # follow the edge from the phi_hi end into the disc until it leaves through the base again
    p = rim(np.array(phi_hi))
    n = grad(p)
    direction = np.array([-n[1], n[0]])
    if direction @ p > 0:  # into the disc
        direction = -direction
    points = [p]
    for _ in range(MAX_TRACE_STEPS):
        n = grad(p)
        tangent = np.array([-n[1], n[0]]) / np.linalg.norm(n)
        if tangent @ direction < 0:
            tangent = -tangent
        q = correct(p + TRACE_STEP * tangent)
        if q @ q >= 1.0:
            break
        points.append(q)
        direction, p = tangent, q
    else:
        raise ValueError(f"The edge does not come back to the base within {MAX_TRACE_STEPS} steps")
    phi_exit = math.atan2(q[1], q[0])
    if abs(phi_exit - phi_lo) > 10 * TRACE_STEP:
        raise ValueError(
            f"The edge comes back to the base at theta={phi_exit + theta0:.3f}, not at its other "
            f"end theta={phi_lo + theta0:.3f}: the region crosses the base more than twice"
        )
    disc = np.array(points + [rim(np.array(phi_lo))])
    # two arms of the edge meeting (at a saddle of the level) means the inside wraps around
    pairs = cKDTree(disc).query_pairs(r=1.5 * TRACE_STEP, output_type="ndarray")
    if np.any(np.abs(pairs[:, 0] - pairs[:, 1]) > 3):
        raise ValueError(
            "The edge crosses itself: the inside wraps around the surface and leaves the outside "
            "in more than one piece"
        )

    xyz = surface(*from_disc(disc))
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
    length = float(arc[-1])
    sig = arc / length

    def evaluate(sigma: np.ndarray) -> np.ndarray:
        p = np.stack([np.interp(sigma, sig, disc[:, 0]), np.interp(sigma, sig, disc[:, 1])], -1)
        t, theta = from_disc(correct(p, steps=3))  # off the chords, onto the curve
        # the ends lie on the base exactly
        t = np.where((sigma <= 0) | (sigma >= 1), 1.0, np.minimum(t, 1.0))
        theta = np.where(sigma <= 0, phi_hi + theta0, np.where(sigma >= 1, phi_lo + theta0, theta))
        return np.stack([t, theta], axis=-1)

    return EdgeCurve(evaluate, length, (phi_hi + theta0, phi_lo + theta0))


#: The face roles of :func:`biv_surface_blocks`.
ROLES = ("LV_ENDO", "SEPTUM", "RV_FREEWALL", "LV_EPI", "RV_EPI", "BASE")
#: Where the junction's cross-section is split on the band: this fraction of the way from the
#: cavity edge to the wall edge (measured in the 2026-12-21 spike: 0.3 lifts the junction's worst
#: scaled Jacobian from 0.15 at the midpoint to 0.34).
JUNCTION_SPLIT = 0.3
#: The band must be at least this fraction of ``size`` wide everywhere.
MIN_BAND_WIDTH = 0.1

Curve2 = Callable[[np.ndarray], np.ndarray]  # s (...) -> disc points (..., 2)
Map2 = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (u, v) -> disc points (..., 2)


def _xy(t, theta) -> np.ndarray:
    return np.stack([t * np.cos(theta), t * np.sin(theta)], axis=-1)


def _t_theta(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return np.hypot(p[..., 0], p[..., 1]), np.arctan2(p[..., 1], p[..., 0])


def _on(surface: SurfaceMap) -> Callable[[np.ndarray], np.ndarray]:
    """``surface`` at disc points ``(X, Y) = t (cos theta, sin theta)``."""
    return lambda p: surface(*_t_theta(p))


def _line(p, q) -> Curve2:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return lambda s: p + np.asarray(s, dtype=np.float64)[..., None] * (q - p)


def _rim(theta0: float, theta1: float) -> Curve2:
    return lambda s: _xy(1.0, theta0 + np.asarray(s, dtype=np.float64) * (theta1 - theta0))


def _piece(curve: Curve2, s0: float, s1: float) -> Curve2:
    return lambda s: curve(s0 + np.asarray(s, dtype=np.float64) * (s1 - s0))


def _on_edge(edge: EdgeCurve) -> Curve2:
    return lambda s: _xy(*np.moveaxis(edge(s), -1, 0))


def _coons(bottom: Curve2, top: Curve2, left: Curve2, right: Curve2) -> Map2:
    """The Coons patch of four edges: bottom (v = 0) and top run in u, left (u = 0) and right
    in v."""
    p00, p10, p01, p11 = bottom(0.0), bottom(1.0), top(0.0), top(1.0)

    def patch(u, v):
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        uu, vv = u[..., None], v[..., None]
        return (
            (1 - vv) * bottom(u)
            + vv * top(u)
            + (1 - uu) * left(v)
            + uu * right(v)
            - (
                (1 - uu) * (1 - vv) * p00
                + uu * (1 - vv) * p10
                + (1 - uu) * vv * p01
                + uu * vv * p11
            )
        )

    return patch


def _polyline_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _mean_value_weights(x: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Floater's mean value coordinates of the point ``x`` in a closed ``polygon`` (n, 2)."""
    d = polygon - x
    r = np.linalg.norm(d, axis=1)
    nxt = np.roll(d, -1, axis=0)
    cross = d[:, 0] * nxt[:, 1] - d[:, 1] * nxt[:, 0]
    dot = (d * nxt).sum(axis=1)
    half_tan = np.tan(0.5 * np.arctan2(cross, dot))
    w = (np.roll(half_tan, 1) + half_tan) / r
    return w / w.sum()


class _Chart:
    """A chart of the LV epicardium that keeps its proportions in a region.

    ``kind="strip"`` (a region away from the apex, around the meridian ``theta_c``): arc length
    around, ``(theta - theta_c) * rho(t)``, against arc length along the meridian from the base,
    ``s(t)``. ``kind="cap"`` (a region holding the apex): the azimuthal equal-area chart about
    the apex, radius ``sqrt(area of the cap up to t / pi)``.
    """

    def __init__(self, surface: SurfaceMap, kind: str, theta_c: float = 0.0):
        self.kind, self.theta_c = kind, theta_c
        self.t = np.linspace(0.0, 1.0, 513)
        thetas = np.linspace(0.0, 2 * math.pi, 65)[:-1]
        tt, th = np.meshgrid(self.t, thetas, indexing="ij")
        pts = surface(tt, th)
        h = 1e-6
        d_theta = (surface(tt, th + h) - surface(tt, th - h)) / (2 * h)
        rho = np.linalg.norm(d_theta, axis=-1).mean(axis=1)  # |dp/dtheta|, mean over theta
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=-1).mean(axis=1)  # meridian elements
        if kind == "strip":
            self.rho = rho
            self.s = np.concatenate([np.cumsum(ds[::-1])[::-1], [0.0]])  # from the base
        else:
            area = np.concatenate([[0.0], np.cumsum(2 * math.pi * 0.5 * (rho[1:] + rho[:-1]) * ds)])
            self.r = np.sqrt(area / math.pi)

    def to_chart(self, p: np.ndarray) -> np.ndarray:
        t, theta = _t_theta(p)
        if self.kind == "strip":
            dtheta = (theta - self.theta_c + math.pi) % (2 * math.pi) - math.pi
            return np.stack(
                [dtheta * np.interp(t, self.t, self.rho), np.interp(t, self.t, self.s)], -1
            )
        return _xy(np.interp(t, self.t, self.r), theta)

    def from_chart(self, q: np.ndarray) -> np.ndarray:
        if self.kind == "strip":
            t = np.interp(q[..., 1], self.s[::-1], self.t[::-1])
            return _xy(t, self.theta_c + q[..., 0] / np.interp(t, self.t, self.rho))
        rr, theta = _t_theta(q)
        return _xy(np.interp(rr, self.r, self.t), theta)


#: The canonical half disc: the straight side on [-1, 1] x {0}, the curved side the upper unit
#: semicircle; its half O-grid has its interior corners at (-0.5, 0.5) and (0.5, 0.5), its
#: boundary corners at a quarter and three quarters along each side.
_CANONICAL_INTERIOR = np.array([[-0.5, 0.5], [0.5, 0.5]])


def _half_ogrid_corners(straight: Curve2, curved: Curve2, chart: _Chart) -> np.ndarray:
    """The interior corners of a half O-grid, by mean value interpolation of the canonical half
    disc onto the region, in ``chart``. Both sides run from the same end to the same end."""
    k = 128
    a = np.linspace(0.0, 1.0, k + 1)
    canonical = np.concatenate(
        [np.stack([2 * a[:-1] - 1, np.zeros(k)], -1), _xy(1.0, math.pi * a[:-1])]
    )  # straight side from (-1, 0) to (1, 0), then the arc from (1, 0) back to (-1, 0)
    boundary = chart.to_chart(np.concatenate([straight(a[:-1]), curved(1 - a[:-1])]))
    inside = np.array([_mean_value_weights(x, canonical) @ boundary for x in _CANONICAL_INTERIOR])
    return chart.from_chart(inside)


def _half_ogrid(
    straight: Curve2,
    curved: Curve2,
    a1: float,
    c1: float,
    interior: np.ndarray,
    n_curved_end: int,
    n_straight_end: int,
    n_middle: int,
) -> Dict[str, Tuple[Map2, Tuple[int, int], Dict[str, str]]]:
    """The 4 blocks of a half O-grid: name -> (map, (nu, nv), side -> "straight" / "curved").

    ``a1`` and ``c1`` are where the boundary corners sit along the straight and curved sides
    (and ``1 - a1``, ``1 - c1``); the curved pieces are the ring blocks' bottoms (v = 0)."""
    i1, i2 = interior
    s1, s2 = straight(a1), straight(1 - a1)
    c_1, c_2 = curved(c1), curved(1 - c1)
    return {
        "ring_0": (
            _coons(_piece(curved, 0, c1), _line(s1, i1), _piece(straight, 0, a1), _line(c_1, i1)),
            (n_curved_end, n_straight_end),
            {"v0": "curved", "u0": "straight"},
        ),
        "ring_mid": (
            _coons(_piece(curved, c1, 1 - c1), _line(i1, i2), _line(c_1, i1), _line(c_2, i2)),
            (n_middle, n_straight_end),
            {"v0": "curved"},
        ),
        "ring_1": (
            _coons(
                _piece(curved, 1 - c1, 1),
                _line(i2, s2),
                _line(c_2, i2),
                _piece(straight, 1, 1 - a1),
            ),
            (n_curved_end, n_straight_end),
            {"v0": "curved", "u1": "straight"},
        ),
        "centre": (
            _coons(_piece(straight, a1, 1 - a1), _line(i1, i2), _line(s1, i1), _line(s2, i2)),
            (n_middle, n_curved_end),
            {"v0": "straight"},
        ),
    }


def _point_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd test of ``points`` (m, 2) against a closed ``polygon`` (n, 2)."""
    x, y = points[:, 0:1], points[:, 1:2]
    a, b = polygon, np.roll(polygon, -1, axis=0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return np.count_nonzero(crosses & (x < x_at), axis=1) % 2 == 1


def biv_surface_blocks(
    lv_endo: SurfaceMap,
    lv_epi: SurfaceMap,
    rv_endo: RaySurface,
    rv_epi: RaySurface,
    cavity_edge: EdgeCurve,
    wall_edge: EdgeCurve,
    base_normal: Sequence[float],
    size: float,
    *,
    lv_layers: Optional[int] = None,
    rv_layers: Optional[int] = None,
    names: Optional[Mapping[str, str]] = None,
    base_turn: float = 0.25,
    rv_epi_nearest: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    bend_distance: float = 0.0,
) -> List[Block]:
    """The blocks of a biventricle with a flat base, between four surfaces.

    ``lv_endo`` and ``lv_epi`` are maps ``(t, theta) -> points`` as in
    :func:`~.lv.lv_surface_blocks` (``t = 1`` on the base plane). ``rv_endo`` and ``rv_epi`` are
    the RV's inner and outer surfaces as ray casts (:data:`RaySurface`). ``cavity_edge`` (where
    the RV cavity meets the septum) and ``wall_edge`` (where the RV's outer wall meets the LV
    epicardium) are U-shaped curves on ``lv_epi`` with both ends on the base, the cavity edge
    inside the wall edge (:func:`trace_edge` gives them for implicit surfaces).
    ``base_normal`` is the base plane's unit normal, out of the mesh.

    The layout (19 blocks): the LV wall, a blend from ``lv_endo`` to ``lv_epi`` over the septum
    (inside the cavity edge; a half O-grid), the band (between the edges) and the rest (a half
    O-grid holding the LV apex); the RV free wall, rays from the septum between ``rv_endo`` and
    ``rv_epi``; and the junction wedge over the band, its triangular cross-section split into
    three quadrilaterals.

    Faces are named by role (:data:`ROLES`), or by ``names`` (role -> name). Cells are about
    ``size``; ``lv_layers`` and ``rv_layers`` (even: the junction meets the free wall at its
    mid-depth) set the cells through the walls, by default from their median thickness at the
    base. ``rv_layers`` also sets the cells across the band.

    The free-wall rays follow the LV epicardium's normal and turn into the base plane over the
    top ``base_turn`` of the height (base to the LV epicardium's apex), so that the base is flat.
    With ``bend_distance > 0``, a ray starting closer than ``bend_distance`` to the cavity edge
    turns toward the nearest point of the RV epicardium (``rv_epi_nearest``: points (..., 3) ->
    nearest points (..., 3)), fully so on the edge (a smoothstep in the distance). This is for an
    RV wall that leaves the septum along the LV epicardium's normal, where the normal rays would
    run inside the wall instead of across it.

    Raises:
        ValueError: on bad arguments, an edge not ending on the base, a cavity edge not inside
            the wall edge, a band that is too thin, or a free-wall ray that misses the RV
            epicardium or meets it before the RV endocardium.
    """
    if not size > 0:
        raise ValueError(f"The cell size must be positive, got size={size}")
    if not 0 < base_turn <= 1:
        raise ValueError(f"base_turn must be in (0, 1], got {base_turn}")
    if not bend_distance >= 0:
        raise ValueError(f"bend_distance must be non-negative, got {bend_distance}")
    if bend_distance > 0 and rv_epi_nearest is None:
        raise ValueError("bend_distance > 0 needs rv_epi_nearest")
    if rv_layers is not None and (rv_layers < 2 or rv_layers % 2):
        raise ValueError(f"rv_layers must be even (and at least 2), got {rv_layers}")
    if lv_layers is not None and lv_layers < 1:
        raise ValueError(f"lv_layers must be at least 1, got {lv_layers}")
    names = {role: role for role in ROLES} | dict(names or {})
    unknown = set(names) - set(ROLES)
    if unknown:
        raise ValueError(f"Unknown roles in names: {sorted(unknown)}; the roles are {ROLES}")
    b = np.asarray(base_normal, dtype=np.float64)
    b = b / np.linalg.norm(b)

    for label, edge in (("cavity_edge", cavity_edge), ("wall_edge", wall_edge)):
        t_ends = edge(np.array([0.0, 1.0]))[:, 0]
        if np.any(np.abs(t_ends - 1.0) > 1e-9):
            raise ValueError(f"{label} must start and end on the base (t = 1), got t = {t_ends}")
    ch, cl = cavity_edge.ends
    wh, wl = wall_edge.ends
    theta0 = 0.5 * (ch + cl)

    def rel(theta):  # theta relative to theta0, in (-pi, pi]
        return (theta - theta0 + math.pi) % (2 * math.pi) - math.pi

    sig = np.linspace(0.0, 1.0, 401)
    wall_poly = np.concatenate(
        [_on_edge(wall_edge)(sig), _rim(wl, wh + 2 * math.pi * (wh < wl))(sig[1:-1])]
    )
    if not (rel(wh) > rel(ch) > rel(cl) > rel(wl)) or not np.all(
        _point_in_polygon(_on_edge(cavity_edge)(sig[1:-1]), wall_poly)
    ):
        raise ValueError("the cavity edge must lie inside the wall edge")

    epi_xy, endo_xy = _on(lv_epi), _on(lv_endo)
    band_width = np.linalg.norm(
        epi_xy(_on_edge(wall_edge)(sig)) - epi_xy(_on_edge(cavity_edge)(sig)), axis=-1
    )
    if band_width.min() < MIN_BAND_WIDTH * size:
        raise ValueError(
            f"the band between the cavity edge and the wall edge is too thin: "
            f"{band_width.min():.3g} wide at its narrowest, below {MIN_BAND_WIDTH} * size"
        )

    # ray directions: the LV epicardium's normal, turned into the base plane near the base
    rim_pts = lv_epi(np.ones(64), np.linspace(0.0, 2 * math.pi, 65)[:-1])
    base_level = float((rim_pts @ b).mean())
    height = base_level - float(lv_epi(np.zeros(1), np.zeros(1))[0] @ b)
    blend_height = base_turn * height

    nearest_epi = rv_epi_nearest  # bound here for the closure (and for mypy)
    if bend_distance > 0:
        edge_tree = cKDTree(epi_xy(_on_edge(cavity_edge)(np.linspace(0.0, 1.0, 2001))))

    def bend(s: np.ndarray, n: np.ndarray) -> np.ndarray:
        # turn the normals near the cavity edge toward the nearest point of the RV epicardium
        s2, n2 = s.reshape(-1, 3), n.reshape(-1, 3)
        x = np.clip(1.0 - edge_tree.query(s2)[0] / bend_distance, 0.0, 1.0)
        a = x * x * (3.0 - 2.0 * x)
        out = n2.copy()
        near = a > 0
        if np.any(near) and nearest_epi is not None:
            g = np.asarray(nearest_epi(s2[near]), dtype=np.float64) - s2[near]
            g = g / np.linalg.norm(g, axis=-1, keepdims=True)
            d = (1.0 - a[near, None]) * n2[near] + a[near, None] * g
            out[near] = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return out.reshape(n.shape)

    def ray_direction(p: np.ndarray) -> np.ndarray:
        h = 1e-6
        ex, ey = np.array([h, 0.0]), np.array([0.0, h])
        n = np.cross(epi_xy(p + ex) - epi_xy(p - ex), epi_xy(p + ey) - epi_xy(p - ey))
        outward = epi_xy(p) - endo_xy(p)
        n = n * np.sign((n * outward).sum(axis=-1, keepdims=True))
        n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        if bend_distance > 0:
            n = bend(epi_xy(p), n)
        depth = base_level - epi_xy(p) @ b
        keep = np.clip(depth / blend_height, 0.0, 1.0)[..., None]
        d = n - (1 - keep) * (n @ b)[..., None] * b
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def free_wall(p: np.ndarray, w, on_cavity_edge=False) -> np.ndarray:
        s = epi_xy(p)
        d = ray_direction(p)
        l1 = rv_epi(s, d)
        l0 = np.zeros_like(l1) if on_cavity_edge is True else rv_endo(s, d)
        if on_cavity_edge is not True and on_cavity_edge is not False:
            l0 = np.where(on_cavity_edge, 0.0, l0)
        if np.any(~np.isfinite(l1)) or np.any(~np.isfinite(l0)):
            raise ValueError("a free-wall ray misses the RV epicardium or the RV endocardium")
        if np.any(l1 < l0):
            raise ValueError("a free-wall ray meets the RV epicardium before the RV endocardium")
        w = np.asarray(w, dtype=np.float64)
        return s + ((1 - w) * l0 + w * l1)[..., None] * d

    # cell counts
    n_edge = cells_along(wall_edge.length, size, minimum=8)
    k = max(1, round(0.25 * n_edge))  # the half O-grids' corners on the edges sit at k / N

    def rim_length(theta0_, theta1_):
        th = np.linspace(theta0_, theta1_, 65)
        return _polyline_length(lv_epi(np.ones_like(th), th))

    if lv_layers is None:
        th = np.linspace(0.0, 2 * math.pi, 65)[:-1]
        thickness = np.median(
            np.linalg.norm(lv_epi(np.ones(64), th) - lv_endo(np.ones(64), th), axis=-1)
        )
        lv_layers = cells_along(float(thickness), size)
    if rv_layers is None:
        th = np.linspace(ch, cl, 18)[1:-1]
        p = _xy(np.ones_like(th), th)
        s = epi_xy(p)
        d = ray_direction(p)
        depth = float(np.median(rv_epi(s, d) - rv_endo(s, d)))
        rv_layers = max(2, cells_along(depth, size, even=True))
    half = rv_layers // 2

    # the septum (lobe): straight side the rim from ch to cl, curved side the cavity edge
    lobe_straight, lobe_curved = _rim(ch, cl), _on_edge(cavity_edge)
    lobe = _half_ogrid(
        lobe_straight,
        lobe_curved,
        0.25,
        k / n_edge,
        _half_ogrid_corners(lobe_straight, lobe_curved, _Chart(lv_epi, "strip", theta0)),
        k,
        cells_along(rim_length(ch, ch + 0.25 * (cl - ch)), size),
        n_edge - 2 * k,
    )
    # the rest: straight side the wall edge, curved side the rim from wh around to wl
    wl_far = wl + 2 * math.pi * (wl < wh)
    rest_straight, rest_curved = _on_edge(wall_edge), _rim(wh, wl_far)
    rest = _half_ogrid(
        rest_straight,
        rest_curved,
        k / n_edge,
        0.25,
        _half_ogrid_corners(rest_straight, rest_curved, _Chart(lv_epi, "cap")),
        cells_along(rim_length(wh, wh + 0.25 * (wl_far - wh)), size),
        k,
        n_edge - 2 * k,
    )

    # the LV epicardium outside the wall edge must be outside the RV epicardium: a node inside
    # it (reached by a ray both forwards and backwards) means a second piece of the wall edge
    for map2, n, _ in rest.values():
        grid = np.meshgrid(*(np.linspace(0.0, 1.0, k + 1)[1:-1] for k in n), indexing="ij")
        p = map2(*grid).reshape(-1, 2)
        if len(p) == 0:
            continue
        s, d = epi_xy(p), ray_direction(p)
        forward, backward = rv_epi(s, d), rv_epi(s, -d)
        if np.any((forward > 1e-6 * size) & (backward > 1e-6 * size)):
            raise ValueError(
                "the RV epicardium also covers the LV epicardium outside the wall edge: the wall "
                "edge has a second piece (e.g. the RV's outer wall also pokes out behind the LV)"
            )

    def band_r(v):  # rv_layers cells across the band, half on each side of JUNCTION_SPLIT
        v = np.asarray(v, dtype=np.float64)
        r1 = JUNCTION_SPLIT
        return np.where(v <= 0.5, 2 * v * r1, r1 + (2 * v - 1) * (1 - r1))

    def band_at(sigma, r) -> np.ndarray:
        a, c = cavity_edge(sigma), wall_edge(sigma)
        r = np.asarray(r, dtype=np.float64)
        # the short way round from the cavity edge's theta to the wall edge's
        dtheta = (c[..., 1] - a[..., 1] + math.pi) % (2 * math.pi) - math.pi
        return _xy((1 - r) * a[..., 0] + r * c[..., 0], a[..., 1] + r * dtheta)

    def face(role):
        return names[role]

    blocks: List[Block] = []

    def lv_wall(map2: Map2, n: Tuple[int, int], faces: Dict[str, str]) -> None:
        def wall(u, v, w, map2=map2):
            p = map2(u, v)
            ww = np.asarray(w, dtype=np.float64)[..., None]
            return (1 - ww) * endo_xy(p) + ww * epi_xy(p)

        blocks.append(Block(wall, (n[0], n[1], lv_layers), {"w0": face("LV_ENDO"), **faces}))

    for map2, n, sides in lobe.values():
        rim_faces = {side: face("BASE") for side, kind in sides.items() if kind == "straight"}
        lv_wall(map2, n, {**rim_faces, "w1": face("SEPTUM")})
        on_edge = sides.get("v0") == "curved"  # the ring blocks' bottoms lie on the cavity edge

        def fw(u, v, w, map2=map2, on_edge=on_edge):
            mask = (np.asarray(v) == 0) if on_edge else False
            return free_wall(map2(u, v), w, on_cavity_edge=mask)

        blocks.append(
            Block(
                fw,
                (n[0], n[1], rv_layers),
                {**rim_faces, "w0": face("RV_FREEWALL"), "w1": face("RV_EPI")},
            )
        )
    for map2, n, sides in rest.values():
        rim_faces = {side: face("BASE") for side, kind in sides.items() if kind == "curved"}
        lv_wall(map2, n, {**rim_faces, "w1": face("LV_EPI")})
    lv_wall(
        lambda u, v: band_at(u, band_r(v)),
        (n_edge, rv_layers),
        {"u0": face("BASE"), "u1": face("BASE")},
    )

    def cross_section(sigma):
        """The junction's cross-section at ``sigma``: its edges and centre."""

        def on_band(r):
            return epi_xy(band_at(sigma, r))

        def on_ray(w):
            return free_wall(_on_edge(cavity_edge)(sigma), w, on_cavity_edge=True)

        wall_pt, top = on_band(1.0), on_ray(1.0)
        d = ray_direction(_on_edge(cavity_edge)(sigma))

        def on_rv_epi(s):  # from the wall edge to the free wall's top, on the RV epicardium
            s = np.asarray(s, dtype=np.float64)[..., None]
            x = wall_pt + s * (top - wall_pt)
            lam = rv_epi(x, d)
            lam = np.where(np.isfinite(lam), lam, 0.0)
            ends = [
                wall_pt + rv_epi(wall_pt, d)[..., None] * d,
                top + rv_epi(top, d)[..., None] * d,
            ]
            if not (np.all(np.isfinite(ends[0])) and np.all(np.isfinite(ends[1]))):
                raise ValueError(
                    "a free-wall ray misses the RV epicardium or the RV endocardium (at the "
                    "junction, from the wall edge or the free wall's top)"
                )
            snap = (1 - s) * (wall_pt - ends[0]) + s * (top - ends[1])
            return x + lam[..., None] * d + snap

        # the mean of the curved sides' midpoints: the centroid for a flat triangle, and it
        # follows the band where the LV epicardium bulges between the edges
        centre = (on_band(0.5) + on_ray(0.5) + on_rv_epi(0.5)) / 3
        return on_band, on_ray, on_rv_epi, centre

    r1 = JUNCTION_SPLIT

    def junction(kind):
        def wedge(u, a, bb):
            on_band, on_ray, on_rv_epi, c = cross_section(u)
            a = np.asarray(a, dtype=np.float64)
            bb = np.asarray(bb, dtype=np.float64)
            aa, bv = a[..., None], bb[..., None]
            if kind == 1:  # cavity edge, band split, centre, ray mid-depth
                p00, p10, p01, p11 = on_band(0.0), on_band(r1), on_ray(0.5), c
                bottom, left = on_band(a * r1), on_ray(bb / 2)
            elif kind == 2:  # band split, wall edge, centre, RV epicardium midpoint
                p00, p10, p01, p11 = on_band(r1), on_band(1.0), c, on_rv_epi(0.5)
                bottom, right = on_band(r1 + a * (1 - r1)), on_rv_epi(bb / 2)
            else:  # ray mid-depth, centre, ray top, RV epicardium midpoint
                p00, p10, p01, p11 = on_ray(0.5), c, on_ray(1.0), on_rv_epi(0.5)
                left, top = on_ray(0.5 + bb / 2), on_rv_epi(1 - a / 2)
            # the remaining edges are straight: top unless kind 3, bottom for kind 3,
            # left for kind 2, right unless kind 2
            if kind != 3:
                top = p01 + aa * (p11 - p01)
            else:
                bottom = p00 + aa * (p10 - p00)
            if kind == 2:
                left = p00 + bv * (p01 - p00)
            else:
                right = p10 + bv * (p11 - p10)
            return (
                (1 - bv) * bottom
                + bv * top
                + (1 - aa) * left
                + aa * right
                - (
                    (1 - aa) * (1 - bv) * p00
                    + aa * (1 - bv) * p10
                    + (1 - aa) * bv * p01
                    + aa * bv * p11
                )
            )

        return wedge

    epi_faces = {1: {}, 2: {"v1": face("RV_EPI")}, 3: {"w1": face("RV_EPI")}}
    for kind in (1, 2, 3):
        faces = {"u0": face("BASE"), "u1": face("BASE"), **epi_faces[kind]}
        blocks.append(Block(junction(kind), (n_edge, half, half), faces))
    return blocks


#: The groups of :func:`cardiac_geometries_core.biv_ellipsoid`, as its gmsh path makes them.
BIV_MARKERS = {"EPI": (2, 1), "BASE": (2, 2), "LV": (2, 3), "RV": (2, 4), "Myocardium": (3, 1)}
#: The roles of :func:`biv_surface_blocks` -> the groups of :data:`BIV_MARKERS`.
BIV_NAMES = {
    "LV_ENDO": "LV",
    "SEPTUM": "RV",
    "RV_FREEWALL": "RV",
    "LV_EPI": "EPI",
    "RV_EPI": "EPI",
    "BASE": "BASE",
}
#: The parameters that set where the RV ellipsoids meet the LV, named in layout errors.
_RV_PLACEMENT = "rv_offset_x, rv_radius_x, rv_radius_y, rv_radius_z, lv_radius_x, lv_radius_y"


def biv_ellipsoid(
    char_length: float = 0.4,
    base_cut_z: float = 1.0,
    rv_wall_thickness: float = 0.4,
    lv_wall_thickness: float = 0.5,
    rv_offset_x: float = 1.0,
    lv_radius_x: float = 2.2,
    lv_radius_y: float = 2.2,
    lv_radius_z: float = 4.5,
    rv_radius_x: float = 3.2,
    rv_radius_y: float = 2.3,
    rv_radius_z: float = 4.3,
    cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh:
    """The BiV ellipsoid of :func:`cardiac_geometries_core.biv_ellipsoid`, structured.

    The LV ellipsoids are centred at the origin and the RV ellipsoids at ``(rv_offset_x, 0, 0)``,
    the inner radii the outer ones less the wall thickness; the RV cavity is the RV inner
    ellipsoid outside the LV outer one, and the base is the plane ``z = base_cut_z``. The layout
    is :func:`biv_surface_blocks`, with cells of about ``char_length``. The groups are the gmsh
    path's (:data:`BIV_MARKERS`). ``cell_type`` is "tetrahedron" or "hexahedron".

    Raises:
        ValueError: on bad dimensions (naming the argument), or when the RV does not fit the
            layout: its outer wall reaching under the LV apex, its cavity not reaching the base,
            or its outer wall wrapping around the LV.
    """
    dims = dict(
        char_length=char_length,
        rv_wall_thickness=rv_wall_thickness,
        lv_wall_thickness=lv_wall_thickness,
        lv_radius_x=lv_radius_x,
        lv_radius_y=lv_radius_y,
        lv_radius_z=lv_radius_z,
        rv_radius_x=rv_radius_x,
        rv_radius_y=rv_radius_y,
        rv_radius_z=rv_radius_z,
    )
    for name, value in dims.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive, got {value}")
    lv_out = (lv_radius_x, lv_radius_y, lv_radius_z)
    rv_out = (rv_radius_x, rv_radius_y, rv_radius_z)
    for wall, thickness, radii, prefix in (
        ("lv_wall_thickness", lv_wall_thickness, lv_out, "lv"),
        ("rv_wall_thickness", rv_wall_thickness, rv_out, "rv"),
    ):
        if thickness >= min(radii):
            raise ValueError(
                f"{wall}={thickness} must be below every {prefix}_radius (smallest {min(radii)})"
            )
    lv_in = tuple(r - lv_wall_thickness for r in lv_out)
    rv_in = tuple(r - rv_wall_thickness for r in rv_out)
    for label, rz in (("lv_radius_z", lv_in[2]), ("rv_radius_z", rv_in[2])):
        if not -rz < base_cut_z < rz:
            raise ValueError(
                f"base_cut_z={base_cut_z} must cut the inner ellipsoids: inside (-{rz:g}, {rz:g}) "
                f"({label} less the wall thickness)"
            )
    rv_centre = (rv_offset_x, 0.0, 0.0)
    if ellipsoid_level(rv_centre, rv_out)(np.array([0.0, 0.0, -lv_radius_z])) < 0:
        raise ValueError(
            "The RV outer ellipsoid reaches under the LV apex: reduce rv_radius_z or move the RV "
            "(rv_offset_x)"
        )
    lv_epi = ellipsoid_map((0, 0, 0), lv_out, base_cut_z)
    lv_endo = ellipsoid_map((0, 0, 0), lv_in, base_cut_z)
    if not ellipsoid_level(rv_centre, rv_in)(lv_epi(np.ones(1), np.zeros(1)))[0] < 0:
        raise ValueError(
            "The RV cavity does not reach the base: it must cover the LV's outer wall at "
            "theta = 0 on the base (rv_offset_x, rv_radius_x)"
        )
    try:
        cavity_edge = trace_edge(lv_epi, ellipsoid_level(rv_centre, rv_in), 0.0)
        wall_edge = trace_edge(lv_epi, ellipsoid_level(rv_centre, rv_out), 0.0)
        blocks = biv_surface_blocks(
            lv_endo,
            lv_epi,
            ellipsoid_ray(rv_centre, rv_in),
            ellipsoid_ray(rv_centre, rv_out),
            cavity_edge,
            wall_edge,
            (0.0, 0.0, 1.0),
            char_length,
            names=BIV_NAMES,
        )
    except ValueError as e:
        raise ValueError(f"The RV does not fit the BiV layout ({_RV_PLACEMENT}): {e}") from e
    try:
        return build_mesh(blocks, cell_type, order, BIV_MARKERS)
    except ValueError as e:
        if "folds over" not in str(e):
            raise
        raise ValueError(
            f"The RV does not fit the BiV layout ({_RV_PLACEMENT}): the mesh folds, which happens "
            f"when the RV's outer wall nearly wraps around the LV: {e}"
        ) from e
