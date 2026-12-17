"""The 2D LV section: one block between two ellipse arcs, the half cross-section of the LV.

The section is the plane ``theta = 0`` of :mod:`.lv` (``z = 0``): the block's parameters are
the transmural depth ``u`` in [0, 1] (``ENDO`` at 0, ``EPI`` at 1) and the fraction ``v`` of
the angle from the apex to the base (``APEX`` at 0, ``BASE`` at 1), and a point is the linear
blend of the endocardial and epicardial points at the same ``v`` (as in 3D). There is no cap:
the apex is the block's edge, whether it is on the axis or not.

Resolution, with cells of about ``psize_ref``: the cells along the endocardial meridian from
its length, and across the wall from its thickness at the base, with cells no thicker than
the first along the meridian.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from .. import utils
from .blocks import Block, cells_along
from .build import build_mesh
from .lv import Surface, _blend, _check
from .mesh import Mesh

MARKERS = {
    "ENDOPT": (0, 1),
    "EPIPT": (0, 2),
    "APEX": (1, 3),
    "MYOCARDIUM": (2, 4),
    "ENDO": (1, 5),
    "EPI": (1, 6),
    "BASE": (1, 7),
    "ENDORING": (0, 8),
    "EPIRING": (0, 9),
}
RIDGES = {"ENDORING": ("ENDO", "BASE"), "EPIRING": ("EPI", "BASE")}


def lv2d_block(endo: Surface, epi: Surface, size: float) -> Tuple[Block, Dict[str, tuple]]:
    """The block of the section and the apex peaks."""
    zero = np.zeros(1)
    thickness = float(
        np.linalg.norm(
            epi.point(np.array(epi.mu_base), zero) - endo.point(np.array(endo.mu_base), zero)
        )
    )
    n_mu = cells_along(endo.meridian(0.0), size)
    n_d = cells_along(thickness, min(size, endo.meridian(0.0, 1.0 / n_mu)))

    def section(u, v):
        return _blend(endo, epi, v, np.zeros_like(u), u)

    block = Block(section, (n_d, n_mu), {"u0": "ENDO", "u1": "EPI", "v0": "APEX", "v1": "BASE"})
    peaks = {}
    for name, s in (("ENDOPT", endo), ("EPIPT", epi)):
        x, y, z = (float(c) for c in s.point(np.array(s.mu_apex), zero)[0])
        peaks[name] = (x, y, z)
    return block, peaks


def lv_ellipsoid_2D(
    r_short_endo: float = 7.0,
    r_short_epi: float = 10.0,
    r_long_endo: float = 17.0,
    r_long_epi: float = 20.0,
    psize_ref: float = 3.0,
    mu_apex_endo: float = -math.pi,
    mu_base_endo: float = -math.acos(5 / 17),
    mu_apex_epi: float = -math.pi,
    mu_base_epi: float = -math.acos(5 / 20),
    cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh:
    """The half cross-section of the LV of :func:`cardiac_geometries_core.lv_ellipsoid_2D`,
    structured.

    Cells are about ``psize_ref`` in size. ``cell_type`` is "triangle" or "quadrilateral"
    (or "tetrahedron" or "hexahedron", which mean the same here).

    Raises:
        ValueError: on bad dimensions (naming the argument), an unknown cell type or an
            order other than 1 or 2.
    """
    cell_type, _ = utils.resolve_mesher(cell_type, "numpy", "numpy", tdim=2, order=order)
    endo = Surface(r_long_endo, r_short_endo, mu_apex_endo, mu_base_endo)
    epi = Surface(r_long_epi, r_short_epi, mu_apex_epi, mu_base_epi)
    _check(endo, epi, psize_ref)
    block, peaks = lv2d_block(endo, epi, psize_ref)
    return build_mesh([block], cell_type, order, MARKERS, ridges=RIDGES, peaks=peaks)
