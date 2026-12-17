"""Gmsh-free structured meshes."""

from .mesh import CellType, Mesh, PhysicalGroup
from .msh import write_msh

__all__ = ["CellType", "Mesh", "PhysicalGroup", "write_msh"]
