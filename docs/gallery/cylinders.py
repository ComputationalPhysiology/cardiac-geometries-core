# # Cylinders
#
# Thick cylindrical shells: simple test geometries, for example for an idealised ventricle
# or a vessel. The inner and outer walls are marked INSIDE and OUTSIDE, the ends BOTTOM and
# TOP. Shapes with flat faces split the walls into INSIDE_CURVED, INSIDE_FLAT, OUTSIDE_CURVED
# and OUTSIDE_FLAT. The cylinders are all open by default; `floor_thickness` and
# `roof_thickness` close them.

# + tags=["remove-cell"]
import cardiac_geometries_core as cgc
from gallery_helpers import CASES_3D, show_row

# -

# ## `cylinder`
#
# A circular shell.
#
# ```python
# cardiac_geometries_core.cylinder(
#     "cylinder.msh", inner_radius=10, outer_radius=15, height=40, char_length=5
# )
# ```
#
# ```bash
# geo cylinder cylinder.msh --ri 10 --ro 15 --height 40 --char-length 5 --cell-type hex
# ```

# + tags=["remove-input"]
show_row(cgc.cylinder, CASES_3D, inner_radius=10.0, outer_radius=15.0, height=40.0, char_length=5.0)

# -

# ## `cylinder_elliptical`
#
# A shell with an elliptical cross-section (circular when the y radii are left out).
#
# ```python
# cardiac_geometries_core.cylinder_elliptical(
#     "cylinder-elliptical.msh",
#     inner_radius_x=10, outer_radius_x=15, inner_radius_y=6, outer_radius_y=11,
#     height=40, char_length=5,
# )
# ```
#
# ```bash
# geo cylinder-elliptical cylinder-elliptical.msh --rix 10 --rox 15 --riy 6 --roy 11 \
#     --height 40 --char-length 5 --cell-type hex
# ```

# + tags=["remove-input"]
show_row(
    cgc.cylinder_elliptical,
    CASES_3D,
    inner_radius_x=10.0,
    outer_radius_x=15.0,
    inner_radius_y=6.0,
    outer_radius_y=11.0,
    height=40.0,
    char_length=5.0,
)

# -

# ## `cylinder_racetrack`
#
# A shell whose circular cross-section is cut by two parallel flat faces.
#
# ```python
# cardiac_geometries_core.cylinder_racetrack(
#     "cylinder-racetrack.msh", inner_radius=13, outer_radius=20, height=40,
#     inner_flat_face_distance=10, outer_flat_face_distance=17, char_length=10,
# )
# ```
#
# ```bash
# geo cylinder-racetrack cylinder-racetrack.msh --ri 13 --ro 20 --height 40 \
#     --inner-flat-face-distance 10 --outer-flat-face-distance 17 --char-length 10 --cell-type hex
# ```

# + tags=["remove-input"]
show_row(
    cgc.cylinder_racetrack,
    CASES_3D,
    inner_radius=13.0,
    outer_radius=20.0,
    height=40.0,
    inner_flat_face_distance=10.0,
    outer_flat_face_distance=17.0,
    char_length=10.0,
)

# -

# ## `cylinder_D_shaped`
#
# A shell whose circular cross-section is cut by one flat face, giving a D shape.
#
# ```python
# cardiac_geometries_core.cylinder_D_shaped(
#     "cylinder-d-shaped.msh", inner_radius=10, outer_radius=20, height=40,
#     inner_flat_face_distance=5, outer_flat_face_distance=15, char_length=10,
# )
# ```
#
# ```bash
# geo cylinder-d-shaped cylinder-d-shaped.msh --ri 10 --ro 20 --height 40 \
#     --inner-flat-face-distance 5 --outer-flat-face-distance 15 --char-length 10 --cell-type hex
# ```

# + tags=["remove-input"]
show_row(
    cgc.cylinder_D_shaped,
    CASES_3D,
    inner_radius=10.0,
    outer_radius=20.0,
    height=40.0,
    inner_flat_face_distance=5.0,
    outer_flat_face_distance=15.0,
    char_length=10.0,
)

# -

# ## `cylinder_cut`
#
# A racetrack (`mode="racetrack"`) or D-shaped (`mode="d_shaped"`) shell with filleted
# (rounded) corners where the flat faces meet the curved wall. Shown here in racetrack mode.
#
# ```python
# cardiac_geometries_core.cylinder_cut(
#     "cylinder-cut.msh", mode="racetrack", inner_radius=13, outer_radius=20, height=40,
#     inner_flat_face_distance=10, outer_flat_face_distance=17, char_length=6,
# )
# ```
#
# ```bash
# geo cylinder-cut cylinder-cut.msh --mode racetrack --ri 13 --ro 20 --height 40 \
#     --inner-flat-face-distance 10 --outer-flat-face-distance 17 --char-length 6 --cell-type hex
# ```

# + tags=["remove-input"]
show_row(
    cgc.cylinder_cut,
    CASES_3D,
    mode="racetrack",
    inner_radius=13.0,
    outer_radius=20.0,
    height=40.0,
    inner_flat_face_distance=10.0,
    outer_flat_face_distance=17.0,
    char_length=6.0,
)
