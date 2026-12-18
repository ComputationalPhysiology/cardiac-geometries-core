# # LV ellipsoids
#
# Idealised left ventricles: a thick-walled, truncated ellipsoid. Every variant marks the
# inner wall ENDO, the outer wall EPI and the base BASE. The long axis is along x.
#
# Only `lv_ellipsoid` has a `geo` command; the other variants are Python only.

# + tags=["remove-cell"]
import cardiac_geometries_core as cgc
from gallery_helpers import CASES_3D, show_row

# -

# ## `lv_ellipsoid`
#
# The general LV ellipsoid, given by its short and long radii on the endocardium and the
# epicardium and the angles where the base and the apex lie. The defaults are in metres.
#
# ```python
# cardiac_geometries_core.lv_ellipsoid("lv.msh", psize_ref=0.01, cell_type="hexahedron")
# ```
#
# ```bash
# geo lv-ellipsoid lv.msh --psize-ref 0.01 --cell-type hex
# ```

# + tags=["remove-input"]
show_row(cgc.lv_ellipsoid, CASES_3D, psize_ref=0.01)

# -

# ## `lv_ellipsoid_flat_base`
#
# An LV ellipsoid cut by a flat base at `quota_base` on the long axis. The defaults are in
# millimetres.
#
# ```python
# cardiac_geometries_core.lv_ellipsoid_flat_base("lv-flat.msh", psize=3.0)
# ```
#
# Python only.

# + tags=["remove-input"]
show_row(cgc.lv_ellipsoid_flat_base, CASES_3D, psize=3.0)

# -

# ## `prolate_lv_ellipsoid`
#
# An LV ellipsoid given in prolate spheroidal coordinates: focal length `a` and the
# coordinates `nu_endo` and `nu_epi` of the two walls.
#
# ```python
# cardiac_geometries_core.prolate_lv_ellipsoid("lv-prolate.msh", psize_ref=1.0)
# ```
#
# Python only.

# + tags=["remove-input"]
show_row(cgc.prolate_lv_ellipsoid, CASES_3D, psize_ref=1.0)

# -

# ## `prolate_lv_ellipsoid_flat_base`
#
# A prolate spheroidal LV ellipsoid with a flat base at `quota_base`.
#
# ```python
# cardiac_geometries_core.prolate_lv_ellipsoid_flat_base("lv-prolate-flat.msh", psize=6.0)
# ```
#
# Python only.

# + tags=["remove-input"]
show_row(cgc.prolate_lv_ellipsoid_flat_base, CASES_3D, psize=6.0)

# -

# ## `create_benchmark_geometry_land15`
#
# The LV of the Land et al. (2015) cardiac mechanics benchmark: `lv_ellipsoid_flat_base`
# with its defaults, so the views match the row above.
#
# ```python
# cardiac_geometries_core.create_benchmark_geometry_land15("land15.msh")
# ```
#
# Python only.

# + tags=["remove-input"]
show_row(cgc.create_benchmark_geometry_land15, CASES_3D)
