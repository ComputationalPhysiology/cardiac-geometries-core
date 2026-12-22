# # BiV ellipsoid
#
# An idealised biventricular geometry: two truncated ellipsoids, the left (LV) and right (RV)
# ventricle, joined at the septum and cut by a flat base. The cavity walls are marked LV and
# RV, the outer wall EPI and the base BASE. The long axis is along z and the defaults are in
# centimetres.
#
# With `cell_type="hexahedron"` (or `mesh_backend="numpy"`) the BiV is structured and needs no
# gmsh: the LV wall, the RV free wall and the wedge where they meet are blocks of hexahedra laid
# on the ellipsoids (see `cardiac_geometries_core.structured.biv_surface_blocks`). The numpy
# backend needs the RV to sit on one side of the LV: an RV that wraps around the LV or reaches
# under its apex raises.

# + tags=["remove-cell"]
import cardiac_geometries_core as cgc
from gallery_helpers import CASES_3D, show_row

# -

# ## `biv_ellipsoid`
#
# ```python
# cardiac_geometries_core.biv_ellipsoid("biv.msh", char_length=0.4)
# cardiac_geometries_core.biv_ellipsoid("biv-hex.msh", char_length=0.4, cell_type="hexahedron")
# ```
#
# ```bash
# geo biv-ellipsoid biv.msh --char-length 0.4
# geo biv-ellipsoid biv-hex.msh --char-length 0.4 --cell-type hex
# ```

# + tags=["remove-input"]
show_row(cgc.biv_ellipsoid, CASES_3D, char_length=0.4)
