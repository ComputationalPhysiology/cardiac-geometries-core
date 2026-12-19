# Geometry gallery

This gallery shows every geometry `cardiac-geometries-core` can make. Each generator has one row
of interactive views: drag to rotate, scroll to zoom. The views in a row are linked, so
rotating one rotates the others. Surfaces are coloured by their boundary marker, and the same
marker has the same colour across a row.

Each row compares the cell types and backends a generator supports:

| | `mesh_backend="gmsh"` | `mesh_backend="numpy"` |
|---|---|---|
| tetrahedra (triangles in 2D) | ✓ | ✓ |
| hexahedra (quadrilaterals in 2D) | not supported | ✓ |

The gmsh backend makes unstructured meshes and needs gmsh; the numpy backend makes structured
meshes without gmsh. The BiV ellipsoid only exists as gmsh tetrahedra.

The meshes here are deliberately coarse, so the pages stay light.

- [Slab](slab.py)
- [Cylinders](cylinders.py)
- [LV ellipsoids](lv_ellipsoid.py)
- [2D LV ellipsoid](lv_ellipsoid_2d.py)
- [BiV ellipsoid](biv_ellipsoid.py)
