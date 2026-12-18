# # 2D LV ellipsoid
#
# The half cross-section of the general LV ellipsoid, in the plane z = 0: an axisymmetric
# model of the left ventricle. The boundary lines are marked ENDO, EPI, BASE and APEX (the wall
# across the apex, on the symmetry axis). The defaults are in millimetres.

# + tags=["remove-cell"]
import cardiac_geometries_core as cgc
from gallery_helpers import CASES_2D, show_row

# -

# ## `lv_ellipsoid_2D`
#
# Use `cell_type="triangle"` or `cell_type="quadrilateral"` (`--cell-type tet` or `hex` on the
# command line).
#
# ```python
# cardiac_geometries_core.lv_ellipsoid_2D("lv2d.msh", psize_ref=1.0, cell_type="quadrilateral")
# ```
#
# ```bash
# geo lv-ellipsoid-2d lv2d.msh --psize-ref 1.0 --cell-type hex
# ```

# + tags=["remove-input"]
show_row(cgc.lv_ellipsoid_2D, CASES_2D, tdim=2, psize_ref=1.0)
