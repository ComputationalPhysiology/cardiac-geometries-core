"""Gmsh-free structured meshes."""

from .mesh import CellType, Mesh, PhysicalGroup
from .msh import write_msh
from .slab import slab

__all__ = ["CellType", "Mesh", "PhysicalGroup", "slab", "write_msh"]
