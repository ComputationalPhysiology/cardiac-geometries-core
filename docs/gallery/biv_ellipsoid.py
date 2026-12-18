# # BiV ellipsoid
#
# An idealised biventricular geometry: two truncated ellipsoids, the left (LV) and right (RV)
# ventricle, joined at the septum and cut by a flat base. The cavity walls are marked LV and
# RV, the outer wall EPI and the base BASE. The long axis is along z and the defaults are in
# centimetres.
#
# The BiV is made with gmsh only, as tetrahedra: it has no `cell_type` or `mesh_backend` argument.

# + tags=["remove-cell"]
import cardiac_geometries_core as cgc
from gallery_helpers import show_row

# -

# ## `biv_ellipsoid`
#
# ```python
# cardiac_geometries_core.biv_ellipsoid("biv.msh", char_length=0.4)
# ```
#
# ```bash
# geo biv-ellipsoid biv.msh --char-length 0.4
# ```

# + tags=["remove-input"]
show_row(cgc.biv_ellipsoid, [("tetrahedron", "gmsh")], char_length=0.4)
