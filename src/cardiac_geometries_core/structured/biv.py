"""The BiV layout: a hexahedral biventricle between four surfaces.

The layout works in the LV's surface coordinates ``(t, theta)`` (``t`` from the apex, 0, to the
base, 1), as :func:`~.lv.lv_surface_blocks`. On the LV epicardium two U-shaped curves start and
end on the base: the *cavity edge*, where the RV cavity meets the septum, and the *wall edge*,
where the RV's outer wall meets the LV epicardium. This module traces such curves
(:func:`trace_edge`) and casts rays to the RV surfaces (:func:`ellipsoid_ray`).
"""

from __future__ import annotations

import math
from typing import Callable, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from .lv import SurfaceMap

#: ``(origins (..., 3), directions (..., 3)) -> distance (...)``: the largest ``lam`` with
#: ``origin + lam * direction`` on the surface (where the ray leaves it), in units of the
#: direction's length; NaN for a ray that misses.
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


#: Rays cast from the centre of the inside region to trace an edge.
N_RAYS = 2000
#: Samples along each ray to find (and count) its crossings.
N_SAMPLES = 200


def trace_edge(surface: SurfaceMap, level: Level, theta0: float) -> EdgeCurve:
    """The curve on ``surface`` where ``level`` changes sign, around the meridian ``theta0``.

    The *inside* (``level < 0``) is the region around ``theta0`` at the base. It must reach the
    base on both sides of ``theta0``, be star-shaped from a point on the ``theta0`` meridian
    (halfway between where the meridian crosses the curve and the base) and leave out the apex.

    Raises:
        ValueError: if the inside does not cross the base, encloses the apex, or is not
            star-shaped.
    """

    def to_disc(t, theta):  # rotated so that theta0 lies along +X
        return np.stack([t * np.cos(theta - theta0), t * np.sin(theta - theta0)], axis=-1)

    def from_disc(p):
        t = np.hypot(p[..., 0], p[..., 1])
        return t, np.arctan2(p[..., 1], p[..., 0]) + theta0

    def g(p):  # the level on the surface at disc points p (..., 2)
        t, theta = from_disc(p)
        return level(surface(t, theta))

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

    # the meridian theta0 from the base to the apex
    if g(np.zeros(2)) < 0:
        raise ValueError("The region encloses the apex")
    ts = np.linspace(1.0, 0.0, 2001)
    meridian = g(np.stack([ts, np.zeros_like(ts)], axis=-1))
    k = np.flatnonzero(meridian >= 0)[0]
    t_cross = brentq(lambda t: g(np.array([t, 0.0])), ts[k], ts[k - 1])
    centre = np.array([0.5 * (1.0 + t_cross), 0.0])

    # rays from the centre, from the phi_hi end around through the apex side to the phi_lo end
    a_hi = math.atan2(*(rim(np.array(phi_hi)) - centre)[::-1])
    a_lo = math.atan2(*(rim(np.array(phi_lo)) - centre)[::-1]) % (2 * math.pi)
    angles = np.linspace(a_hi, a_lo, N_RAYS + 2)[1:-1]
    directions = rim(angles)
    b = directions @ centre
    s_rim = -b + np.sqrt(b * b - (centre @ centre - 1.0))
    s = s_rim[:, None] * np.linspace(0.0, 1.0, N_SAMPLES)[None, :]
    values = g(centre + s[..., None] * directions[:, None, :])
    crossings = np.diff(np.signbit(values).astype(np.int8), axis=1)  # -1: inside -> outside
    n_cross = np.count_nonzero(crossings, axis=1)
    keep = n_cross == 1
    edge = 0.02 * N_RAYS  # rays grazing the base near the ends may miss the curve
    missing = np.flatnonzero(~keep)
    if np.any(n_cross > 1) or np.any((missing > edge) & (missing < N_RAYS - 1 - edge)):
        raise ValueError(
            "The region is not star-shaped from a point on the theta0 meridian: "
            "a ray from it crosses the edge twice or not at all"
        )
    points = []
    for i in np.flatnonzero(keep):
        j = int(np.flatnonzero(crossings[i])[0])
        d = directions[i]
        root = brentq(lambda x: g(centre + x * d), s[i, j], s[i, j + 1], xtol=1e-14)
        points.append(centre + root * d)
    disc = np.array([rim(np.array(phi_hi))] + points + [rim(np.array(phi_lo))])

    xyz = surface(*from_disc(disc))
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
    length = float(arc[-1])
    sig = arc / length

    def evaluate(sigma: np.ndarray) -> np.ndarray:
        p = np.stack([np.interp(sigma, sig, disc[:, 0]), np.interp(sigma, sig, disc[:, 1])], -1)
        # Newton along the ray from the centre: back onto the curve, off the chords
        d = p - centre
        r = np.linalg.norm(d, axis=-1, keepdims=True)
        d = d / r
        x = r[..., 0]
        h = 1e-7
        for _ in range(3):
            q = centre + x[..., None] * d
            f0 = g(q)
            df = (g(centre + (x + h)[..., None] * d) - g(centre + (x - h)[..., None] * d)) / (2 * h)
            x = x - f0 / df
        p = centre + x[..., None] * d
        t, theta = from_disc(p)
        # the ends lie on the base exactly
        t = np.where((sigma <= 0) | (sigma >= 1), 1.0, np.minimum(t, 1.0))
        theta = np.where(sigma <= 0, phi_hi + theta0, np.where(sigma >= 1, phi_lo + theta0, theta))
        return np.stack([t, theta], axis=-1)

    return EdgeCurve(evaluate, length, (phi_hi + theta0, phi_lo + theta0))
