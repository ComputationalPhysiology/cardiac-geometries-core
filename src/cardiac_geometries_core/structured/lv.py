"""The LV ellipsoid: a wall of blocks between two ellipsoids, with an O-grid cap at the apex.

A point at angle ``mu`` and azimuth ``theta`` on an ellipsoid with radii ``r_long`` (along x)
and ``r_short`` is ``(r_long cos mu, r_short sin mu cos theta, r_short sin mu sin theta)``.
Each surface (endocardium, epicardium) runs from its apex angle to its base angle; a node at
transmural depth ``d`` in [0, 1] is the linear blend of the endocardial and epicardial points
at the same normalised angle and the same ``theta``.

- **Apex on the axis** (``sin(mu_apex) == 0``): the wall runs from a cap angle ``mu_cap`` to
  the base, in 4 quarters of ``theta``. The cap is the O-grid of the unit disc, a disc point
  at radius ``rho`` and angle ``theta`` lying at ``mu = mu_apex + rho (mu_cap - mu_apex)``,
  extruded through the wall. The disc centre is the apex node.
- **Apex off the axis**: no cap. The wall runs from the apex angle to the base, and its open
  end is ``APEX``.

Resolution, with cells of about ``psize_ref`` (:func:`lv_blocks`): ``n_quarter`` (even, so
``theta = 0`` is a node) from a quarter of the epicardial base circle, ``n_mu`` from the
endocardial meridian from the cap to the base, and the cells through the wall from the wall's
thickness at the base, with cells no thicker than the wall's cells next to the apex are long
along the meridian (split into tetrahedra, flat cells are poor: 0.08 instead of 0.18 for the
flat-based LV's defaults).

The cap's size (:func:`cap_fraction`): its cells are the size of the wall's, in angle along
the meridian: the cells along a quarter arc at disc radius ``CAP_RADIUS`` (0.5, the centre
square's corners) span the angle of a wall cell, and the ring blocks get as many cells across
as fit that angle. Measured over the LV shapes, this gives the best worst tetrahedra (0.104;
hexahedra 0.44) of the radii 0.4 to 0.85; a cap with one ring cell (the ring as deep as one
wall cell) gave tetrahedra of 0.007, flattened between the wall's surfaces.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from .blocks import Block, cells_along
from .build import build_mesh
from .mesh import Mesh
from .ogrid import ogrid_blocks, ring_depth
from .profiles import circle

MARKERS = {
    "ENDOPT": (0, 1),
    "EPIPT": (0, 2),
    "EPIRING": (1, 3),
    "ENDORING": (1, 4),
    "BASE": (2, 5),
    "ENDO": (2, 6),
    "EPI": (2, 7),
    "MYOCARDIUM": (3, 8),
    "APEX": (2, 9),
}
RIDGES = {"ENDORING": ("ENDO", "BASE"), "EPIRING": ("EPI", "BASE")}
#: An apex angle with ``|sin(mu_apex)|`` below this is on the axis.
ON_AXIS = 1e-12
#: The narrowest open apex: its radius at least this times the base's, on each surface. The
#: cells around a narrower rim are slivers, much shorter than those along the meridian (the
#: tetrahedra's worst scaled Jacobian is about the ratio: measured 0.04 to 0.05 at 0.05).
OPEN_APEX_FLOOR = 0.05


class Surface(NamedTuple):
    """One of the ellipsoids, from its apex angle to its base angle."""

    r_long: float
    r_short: float
    mu_apex: float
    mu_base: float

    def point(self, mu: np.ndarray, theta: np.ndarray) -> np.ndarray:
        mu, theta = np.broadcast_arrays(mu, theta)
        radial = self.r_short * np.sin(mu)
        return np.stack(
            [self.r_long * np.cos(mu), radial * np.cos(theta), radial * np.sin(theta)], axis=-1
        )

    def mu(self, t: np.ndarray) -> np.ndarray:
        """The angle a fraction ``t`` of the way from the apex to the base."""
        return self.mu_apex + np.asarray(t, dtype=np.float64) * (self.mu_base - self.mu_apex)

    def meridian(self, t0: float, t1: float = 1.0) -> float:
        """The length of the meridian between the fractions ``t0`` and ``t1`` of the way from
        the apex to the base."""
        points = self.point(self.mu(np.linspace(t0, t1, 1025)), np.zeros(1025))
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _blend(endo: Surface, epi: Surface, t: np.ndarray, theta: np.ndarray, d: np.ndarray):
    """The point at depth ``d`` between the surfaces, at fraction ``t`` and azimuth ``theta``."""
    dd = np.asarray(d, dtype=np.float64)[..., None]
    return (1 - dd) * endo.point(endo.mu(t), theta) + dd * epi.point(epi.mu(t), theta)


def _check(endo: Surface, epi: Surface, psize_ref: float) -> None:
    for name, value in (
        ("r_short_endo", endo.r_short),
        ("r_short_epi", epi.r_short),
        ("r_long_endo", endo.r_long),
        ("r_long_epi", epi.r_long),
        ("psize_ref", psize_ref),
    ):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive, got {name}={value}")
    for radius in ("r_short", "r_long"):
        if not getattr(endo, radius) < getattr(epi, radius):
            raise ValueError(
                f"{radius}_endo must be less than {radius}_epi, got {radius}_endo="
                f"{getattr(endo, radius)}, {radius}_epi={getattr(epi, radius)}"
            )
    sides = []
    for layer, surface in (("endo", endo), ("epi", epi)):
        for name in ("mu_apex", "mu_base"):
            if not math.isfinite(getattr(surface, name)):
                raise ValueError(f"{name}_{layer} must be finite, got {getattr(surface, name)}")
        side = np.sign(math.sin(surface.mu_base))
        if abs(math.sin(surface.mu_base)) < ON_AXIS:
            raise ValueError(f"mu_base_{layer} = {surface.mu_base} puts the base on the axis")
        # the meridian may touch the axis at the apex, not cross it before the base
        between = np.sin(surface.mu(np.linspace(1e-9, 1.0, 1025)))
        if not np.all(np.sign(between) == side):
            raise ValueError(
                f"The meridian from mu_apex_{layer} = {surface.mu_apex} to mu_base_{layer} = "
                f"{surface.mu_base} crosses the long axis"
            )
        sides.append(side)
    if sides[0] != sides[1]:
        raise ValueError(
            "The endocardium and epicardium lie on opposite sides of the axis: mu_base_endo = "
            f"{endo.mu_base} and mu_base_epi = {epi.mu_base} need sines of the same sign"
        )


#: The cap's disc cells along its quarter arcs at this disc radius are as long (in angle)
#: as the wall's cells along the meridian.
CAP_RADIUS = 0.5


def cap_fraction(n_mu: int, n_quarter: int) -> float:
    """The fraction ``f`` of the angle from the apex to the base that the cap covers, when
    the wall has ``n_mu`` cells along the rest and the cap ``n_quarter`` cells along each
    quarter of its rim: the cap's cells along a quarter arc at disc radius ``CAP_RADIUS``
    span the same angle as a wall cell, ``f * CAP_RADIUS * (pi / 2) / n_quarter =
    (1 - f) / n_mu``."""
    arc = CAP_RADIUS * 0.5 * math.pi / n_quarter
    return 1.0 / (1.0 + arc * n_mu)


def _check_open_apex(endo: Surface, epi: Surface) -> None:
    """Raise ValueError when an open apex is too narrow (see :data:`OPEN_APEX_FLOOR`)."""
    for layer, surface in (("endo", endo), ("epi", epi)):
        ratio = abs(math.sin(surface.mu_apex) / math.sin(surface.mu_base))
        if ratio < OPEN_APEX_FLOOR:
            raise ValueError(
                f"mu_apex_{layer} = {surface.mu_apex} leaves an open apex too narrow for the "
                f"numpy backend: its radius is {ratio:.2g} times the base's (at least "
                f"{OPEN_APEX_FLOOR:g}). Put the apex on the axis (sin(mu_apex) = 0), open it "
                'wider, or use mesh_backend="gmsh"'
            )


def base_thickness(endo: Surface, epi: Surface) -> float:
    """The wall thickness at the base (in the plane ``theta = 0``)."""
    zero = np.zeros(1)
    return float(
        np.linalg.norm(
            epi.point(np.array(epi.mu_base), zero) - endo.point(np.array(endo.mu_base), zero)
        )
    )


def apex_peaks(endo: Surface, epi: Surface) -> Dict[str, Tuple[float, float, float]]:
    """The ``ENDOPT`` and ``EPIPT`` points: the endocardial and epicardial apexes."""
    zero = np.zeros(1)
    peaks = {}
    for name, surface in (("ENDOPT", endo), ("EPIPT", epi)):
        x, y, z = (float(c) for c in surface.point(np.array(surface.mu_apex), zero)[0])
        peaks[name] = (x, y, z)
    return peaks


def lv_blocks(
    endo: Surface, epi: Surface, size: float
) -> Tuple[List[Block], Dict[str, Tuple[float, float, float]], bool]:
    """The blocks of the LV wall (and the cap, apex on the axis), the apex peaks, and whether
    the apex is open (off the axis)."""
    on_axis = [abs(math.sin(s.mu_apex)) < ON_AXIS for s in (endo, epi)]
    if on_axis[0] != on_axis[1]:
        raise NotImplementedError(
            "The numpy backend needs both apexes on the axis or both off it, got "
            f"mu_apex_endo = {endo.mu_apex} and mu_apex_epi = {epi.mu_apex}; "
            'mesh_backend="gmsh" handles a mixed apex'
        )
    closed = on_axis[0]
    if not closed:
        _check_open_apex(endo, epi)

    base_radius = epi.r_short * abs(math.sin(epi.mu_base))
    n_quarter = cells_along(0.5 * math.pi * base_radius, size, even=True)  # theta = 0 a node
    thickness = base_thickness(endo, epi)
    disc = circle(1.0)

    fraction = 0.0
    n_mu = cells_along(endo.meridian(0.0), size)
    if closed:  # n_mu shrinks as the cap grows: iterate to the fixed point (monotone)
        while True:
            fraction = cap_fraction(n_mu, n_quarter)
            n = cells_along(endo.meridian(fraction), size)
            if n == n_mu:
                break
            n_mu = n
    first = endo.meridian(fraction, fraction + (1 - fraction) / n_mu)
    n_d = cells_along(thickness, min(size, first))

    blocks = []
    for q in range(4):

        def wall(u, v, w, q=q):
            theta = (q - 0.5 + u) * 0.5 * math.pi  # as the unit disc's quarter arcs
            return _blend(endo, epi, fraction + (1 - fraction) * v, theta, w)

        faces = {"v1": "BASE", "w0": "ENDO", "w1": "EPI"}
        if not closed:
            faces["v0"] = "APEX"
        blocks.append(Block(wall, (n_quarter, n_mu, n_d), faces))

    if closed:

        def cap(x, y, s):
            return _blend(endo, epi, fraction * np.hypot(x, y), np.arctan2(y, x), s)

        faces = {"s0": "ENDO", "s1": "EPI"}
        n_radial = cells_along(ring_depth(disc) * fraction, (1 - fraction) / n_mu)
        blocks += ogrid_blocks(disc, n_quarter, n_radial, cap, faces, n_s=n_d)

    return blocks, apex_peaks(endo, epi), not closed


#: A surface of the LV wall: ``(t, theta) -> points`` of shape ``(..., 3)`` for broadcastable
#: ``t`` (0 at the apex, 1 at the base) and azimuth ``theta``.
SurfaceMap = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _polyline_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def lv_surface_blocks(
    endo: SurfaceMap,
    epi: SurfaceMap,
    size: float,
    *,
    cap_fraction: float = 0.3,
    layers: Optional[int] = None,
) -> List[Block]:
    """The blocks of an LV wall between two surfaces given as maps, with a closed apex.

    The layout of :func:`lv_blocks` (apex on the axis): 4 wall blocks over the quarters of
    ``theta`` from ``t = cap_fraction`` to the base, and the O-grid cap of the unit disc, a disc
    point at radius ``rho`` and angle ``theta`` lying at ``t = cap_fraction * rho``. A node at
    depth ``w`` in [0, 1] is the linear blend of ``endo`` and ``epi`` at the same ``(t, theta)``.
    The faces are named ``ENDO``, ``EPI`` and ``BASE`` (``t = 1``).

    Cells are about ``size``: ``size`` sets the cells along a quarter of the epicardial base
    rim and along the endocardial meridian (``theta = 0``) from the cap to the base; ``layers``
    (default: from the median wall thickness at the base) the cells through the wall.

    Unlike :func:`cap_fraction`, which is tuned to ellipsoid angles, ``cap_fraction`` here is a
    fixed fraction of ``t``.

    Raises:
        ValueError: if ``cap_fraction`` is not in (0, 1), ``layers`` is below 1 or ``size`` is
            not positive.
    """
    if not 0 < cap_fraction < 1:
        raise ValueError(f"cap_fraction must be in (0, 1), got {cap_fraction}")
    if layers is not None and layers < 1:
        raise ValueError(f"layers must be at least 1, got {layers}")
    if not size > 0:
        raise ValueError(f"The cell size must be positive, got size={size}")

    thetas = np.linspace(0.0, 2 * math.pi, 401)
    ones = np.ones_like(thetas)
    n_quarter = cells_along(0.25 * _polyline_length(epi(ones, thetas)), size, even=True)

    def meridian(t0: float, t1: float) -> float:
        t = np.linspace(t0, t1, 257)
        return _polyline_length(endo(t, np.zeros_like(t)))

    n_mu = cells_along(meridian(cap_fraction, 1.0), size)
    if layers is None:
        first = meridian(cap_fraction, cap_fraction + (1 - cap_fraction) / n_mu)
        rim = np.linspace(0.0, 2 * math.pi, 64, endpoint=False)
        thickness = float(
            np.median(np.linalg.norm(epi(np.ones(64), rim) - endo(np.ones(64), rim), axis=1))
        )
        layers = cells_along(thickness, min(size, first))

    def blend(t, theta, w):
        w = np.asarray(w, dtype=np.float64)[..., None]
        return (1 - w) * endo(t, theta) + w * epi(t, theta)

    blocks = []
    for q in range(4):

        def wall(u, v, w, q=q):
            theta = (q - 0.5 + u) * 0.5 * math.pi  # as the unit disc's quarter arcs
            return blend(cap_fraction + (1 - cap_fraction) * v, theta, w)

        blocks.append(
            Block(wall, (n_quarter, n_mu, layers), {"v1": "BASE", "w0": "ENDO", "w1": "EPI"})
        )

    def cap(x, y, s):
        return blend(cap_fraction * np.hypot(x, y), np.arctan2(y, x), s)

    disc = circle(1.0)
    n_radial = cells_along(ring_depth(disc) * cap_fraction, (1 - cap_fraction) / n_mu)
    blocks += ogrid_blocks(disc, n_quarter, n_radial, cap, {"s0": "ENDO", "s1": "EPI"}, n_s=layers)
    return blocks


def lv_ellipsoid(
    r_short_endo: float = 0.025,
    r_short_epi: float = 0.035,
    r_long_endo: float = 0.09,
    r_long_epi: float = 0.097,
    psize_ref: float = 0.005,
    mu_apex_endo: float = -math.pi,
    mu_base_endo: float = -math.acos(5 / 17),
    mu_apex_epi: float = -math.pi,
    mu_base_epi: float = -math.acos(5 / 20),
    cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh:
    """The LV ellipsoid of :func:`cardiac_geometries_core.lv_ellipsoid`, structured.

    Cells are about ``psize_ref`` in size: ``psize_ref`` sets the number of cells along a
    quarter of the epicardial base circle, along the endocardial meridian and across the
    wall at the base. ``cell_type`` is "tetrahedron" or "hexahedron".

    Raises:
        NotImplementedError: when one apex is on the axis and the other is not.
        ValueError: on bad dimensions (naming the argument), or when the mesh folds.
    """
    endo = Surface(r_long_endo, r_short_endo, mu_apex_endo, mu_base_endo)
    epi = Surface(r_long_epi, r_short_epi, mu_apex_epi, mu_base_epi)
    _check(endo, epi, psize_ref)
    blocks, peaks, open_apex = lv_blocks(endo, epi, psize_ref)
    markers = dict(MARKERS)
    if not open_apex:
        del markers["APEX"]
    return build_mesh(blocks, cell_type, order, markers, ridges=RIDGES, peaks=peaks)
