"""Gmsh-free structured meshes."""

from .biv import biv_ellipsoid, biv_surface_blocks
from .blocks import Block, assemble
from .cylinder import (
    cylinder,
    cylinder_cut,
    cylinder_D_shaped,
    cylinder_elliptical,
    cylinder_racetrack,
)
from .lv import lv_ellipsoid, lv_surface_blocks
from .lv2d import lv_ellipsoid_2D
from .mesh import CellType, Mesh, PhysicalGroup
from .msh import write_msh
from .quality import (
    check_conforming,
    check_facets_outward,
    corner_scaled_jacobians,
    jacobian_determinants,
    scaled_jacobians,
)
from .slab import slab

__all__ = [
    "Block",
    "CellType",
    "Mesh",
    "PhysicalGroup",
    "assemble",
    "biv_ellipsoid",
    "biv_surface_blocks",
    "check_conforming",
    "check_facets_outward",
    "corner_scaled_jacobians",
    "cylinder",
    "cylinder_D_shaped",
    "cylinder_cut",
    "cylinder_elliptical",
    "cylinder_racetrack",
    "jacobian_determinants",
    "lv_ellipsoid",
    "lv_surface_blocks",
    "lv_ellipsoid_2D",
    "scaled_jacobians",
    "slab",
    "write_msh",
]
