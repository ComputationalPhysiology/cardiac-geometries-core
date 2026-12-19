# The geometries

Every function takes `mesh_name` first, writes a gmsh `.msh` file and returns its path. There are no
units: each length is in whatever unit the user's solver uses, and the defaults suggest different
units for different functions (below). All take `order` (1 or higher; 1.6 and later).

| Function | Shape | Long axis, apex, base | Defaults look like | Mesh size |
|---|---|---|---|---|
| `lv_ellipsoid` | LV, truncated ellipsoid, base cut by angles | x; apex at -x, base towards +x | metres (`r_long_epi` 0.097) | `psize_ref` (half of it at the apex) |
| `lv_ellipsoid_flat_base` | LV, ellipsoid cut by a plane | x; apex at +x, base at x = `quota_base` | mm (`r_long_epi` 20) | `psize` / `ndiv` |
| `prolate_lv_ellipsoid` | `lv_ellipsoid` in prolate spheroidal coordinates | as `lv_ellipsoid` | dimensionless (`a` 2) | `psize_ref` |
| `prolate_lv_ellipsoid_flat_base` | `lv_ellipsoid_flat_base` in prolate spheroidal coordinates | as `lv_ellipsoid_flat_base` | mm (`a` 25) | `psize` / `ndiv` |
| `create_benchmark_geometry_land15` | `lv_ellipsoid_flat_base` with its defaults | as `lv_ellipsoid_flat_base` | mm | none (only `order`) |
| `lv_ellipsoid_2D` | half cross-section of `lv_ellipsoid`, triangles | x, in the plane z = 0, y ≤ 0 | mm | `psize_ref` |
| `biv_ellipsoid` | two fused ellipsoids, truncated | z; apex at -z, base at z = `base_cut_z` | cm | `char_length` |
| `slab` | box from the origin to (`lx`, `ly`, `lz`) | none | mm (20 × 7 × 3) | `dx` |
| `slab_in_bath` | the slab inside a larger box; deprecated in 2.0, to be removed (it warns) | none | no clear unit (1 × 0.01 × 0.5, `dx` 0.001) | `dx` |
| `cylinder` | thick circular cylinder | z, from 0 to `height` | mm | `char_length` |
| `cylinder_elliptical` | thick elliptical cylinder | z | mm | `char_length` |
| `cylinder_racetrack` | two flat sides | z | mm | `char_length` |
| `cylinder_D_shaped` | one flat side (at +x) | z | mm | `char_length` |
| `cylinder_cut` | racetrack or D-shaped, rounded corners | z | mm | `char_length` |

The sizes are gmsh's target element size at points of the geometry (`psize_ref`, `psize`) or
everywhere (`dx`, `char_length`, which set both gmsh's minimum and maximum size). Halving one gives
about 6–7 times the elements ([meshes.md](meshes.md)).

## Left ventricle

`lv_ellipsoid` revolves the region between two ellipses (endocardium and epicardium) about the
x axis. A point at angle `mu` lies at x = `r_long` cos(`mu`), at a distance
`r_short` sin(`mu`) from the axis:

- `r_short_endo`, `r_short_epi`: short radii (across the cavity), `r_long_endo`, `r_long_epi`:
  long radii (along x).
- `mu_apex_endo`, `mu_apex_epi`: -π puts the apex at x = -`r_long`.
- `mu_base_endo`, `mu_base_epi`: the base. The defaults, -acos(5/17) and -acos(5/20), put the base
  at x = +5 only for long radii 17 and 20; for other radii the base is a cone, not a plane
  ([gotchas.md](gotchas.md)). For a flat base at x = b use `mu_base = -acos(b / r_long)` for each
  surface, or `lv_ellipsoid_flat_base`.
- With the Python defaults the LV spans x from -0.097 to 0.0265 and has an outer radius 0.035.
- An apex angle off the axis (`sin(mu_apex)` not 0, for example `mu_apex_endo=-2.8`) leaves the
  wall open at the apex; that surface is marked `APEX` (2, 9). Before 2.0 such an LV shifted the
  surface markers (`EPI` held the open apex, `BASE` the epicardium, `ENDO` the base) and its
  surfaces were not the ellipsoids above.
- The LVs are unstructured gmsh tetrahedra by default. `mesh_backend="numpy"` (2.0 and later, no gmsh
  needed; `geo lv-ellipsoid --mesh-backend numpy`) makes a structured mesh: a wall of cells about
  `psize_ref` (or `psize / ndiv`) in size from the base to an O-grid cap on the apex, split into
  tetrahedra or kept as hexahedra with `cell_type="hexahedron"` (which picks numpy by itself).
  Its surface nodes lie on the ellipsoids exactly (`order=2` too), every marked facet points out
  of the volume, and its `ENDORING` and `EPIRING` are the base's edges. It needs both apexes on
  the axis or both off it (a `NotImplementedError` otherwise), and an open apex at least 0.05 of
  the base's radius (a `ValueError` otherwise); `mesh_backend="gmsh"` meshes both. Open apexes near
  that limit give thin cells at the rim: tetrahedra with a worst scaled Jacobian of about 0.04
  to 0.06 (hexahedra about 0.8).

`lv_ellipsoid_flat_base` takes the same radii and `quota_base`, the x of the base plane (default
-5), and puts the apex at +x: with its defaults the endocardial apex is at x = 17, the epicardial at
x = 20 and the base at x = -5. The element size is `psize / ndiv` (`psize` 3 with `ndiv` 2 gives the
same mesh as `psize` 1.5 with `ndiv` 1), so vary `psize` and leave `ndiv` at 1. `create_benchmark_geometry_land15`
is this function with its defaults (radii 7, 10, 17, 20 and a base at -5, in mm: the LV of the Land
et al. 2015 cardiac mechanics benchmark, mirrored so that the apex is at +x). That LV is smaller than an adult human one: for a realistic
size, ask the user for dimensions from their images or a source they trust rather than scaling
these.
<!-- verified: the defaults from inspect.signature; the benchmark's LV (endocardium 7 x 17 mm, epicardium 10 x 20 mm, base 5 mm from the centre) from the paper, not rerun -->

The prolate versions (`prolate_lv_ellipsoid`, `prolate_lv_ellipsoid_flat_base`) take a focal length `a` and two confocal coordinates, `nu_endo` and
`nu_epi`, and pass `r_short = a sinh(nu)` and `r_long = a cosh(nu)` on: `prolate_lv_ellipsoid`'s
defaults (`a` 2) give an LV about 2.7 long and 1.8 across.

`lv_ellipsoid_2D` makes the half cross-section in the plane z = 0 (y ≤ 0) with triangles, for a 2D
axisymmetric model; its markers are points and curves ([the table](#markers)). It is gmsh's
unstructured triangles by default. `mesh_backend="numpy"` (no gmsh needed; `geo lv-ellipsoid-2d --mesh-backend
numpy`) makes a structured mesh of cells of about `psize_ref`, split into triangles, or kept as
quadrilaterals with `cell_type="quadrilateral"` (hexahedron means the same, and the CLI's
`--cell-type hex`; this picks numpy by itself, and `mesh_backend="gmsh"` with it raises
`ValueError`). Its `order` is 1 or 2, and its surfaces and `ENDORING`/`EPIRING` points are exact.

## Both ventricles

`biv_ellipsoid` fuses an LV ellipsoid centred at the origin with an RV ellipsoid centred at
(`rv_offset_x`, 0, 0), hollows both, and cuts everything above z = `base_cut_z` (with a box of side
`box_size`, which must be larger than the heart):

- `lv_radius_x`, `lv_radius_y`, `lv_radius_z`, and the same for the RV: outer radii; the walls
  (`lv_wall_thickness`, `rv_wall_thickness`) are subtracted from each radius for the cavity.
- With the defaults (cm) the epicardial apex is at z = -4.5, the base at z = 1, and the BiV spans x
  from -2.2 to 4.2.
- Before 1.7, keep `rv_offset_x` at its default or larger: smaller offsets leave the LV
  endocardium unmarked or drop the `LV` marker altogether. With any version the element quality
  jumps with small changes of any argument ([gotchas.md](gotchas.md)). Check every BiV
  ([meshes.md](meshes.md)).
- The septum is the LV wall; the RV cavity is trimmed so it does not cut into it.

## Slabs

`slab` is the box from the origin to (`lx`, `ly`, `lz`); its defaults, 20 × 7 × 3, are the slab of
the Niederer et al. 2011 electrophysiology benchmark in mm. `X0` is the face at x = 0, `X1` the face
at x = `lx`, and so on for `Y0`, `Y1`, `Z0`, `Z1`. No region inside is marked: select a stimulus
region (the benchmark's 1.5 mm cube at the corner at the origin) by coordinates in the solver
([meshes.md](meshes.md) has a meshio example). By default (`mesh_backend="numpy"`, no gmsh needed) the slab is a
structured grid of `ceil(l / dx)` cells per direction, at least one, split into tetrahedra; pass
`cell_type="hexahedron"` to keep the hexahedra (`geo slab --cell-type hex`). `mesh_backend="gmsh"`
(`--mesh-backend gmsh`) makes the unstructured gmsh tetrahedra instead, a slab about `lz / dx` elements
thick having that many only on average, and allows orders above 2. `slab_in_bath` puts such a slab inside a
bath box that extends `bx`, `by`, `bz` beyond it on each side (defaults 0, 0, 0.1: bath only above
and below), with the volumes `Myocardium` and `Bath`. With a zero margin the bath has no side faces
of its own and part of its boundary is left unmarked ([gotchas.md](gotchas.md)).

## Cylinders

All stand on the plane z = 0 and reach z = `height`, a floor and a roof included (the cavity runs
from z = `floor_thickness` to `height` - `roof_thickness`); the walls lie between `inner_radius` and
`outer_radius` (or the `_x`/`_y` radii of `cylinder_elliptical`, whose `_y` radii default to the
`_x` ones):

- `cylinder_racetrack` cuts both sides at x = ± the flat-face distances
  (`inner_flat_face_distance`, `outer_flat_face_distance`, which must be less than the radii);
  `cylinder_D_shaped` cuts the +x side only.
- The wall at a flat side is `outer_flat_face_distance` - `inner_flat_face_distance` thick, which
  need not equal `outer_radius` - `inner_radius`: ask which the user means by "the wall".
- `cylinder_cut` makes either (`cylinder_cut(mode="racetrack")` or `cylinder_cut(mode="d_shaped")`;
  `geo cylinder-cut --mode d_shaped`) with rounded corners of radius `fillet_radius` on both the
  inner and the outer outline. By default it is the smallest gap between a flat face and its circle
  (radius minus flat-face distance); on each outline a larger value is reduced to just under that
  outline's gap without a warning.
- `floor_thickness` and `roof_thickness` (1.4 and later; 0 leaves the end open; not in
  `cylinder_racetrack`) close the cylinder with a solid floor and roof. They add the markers
  `INSIDE_BOTTOM` and `INSIDE_TOP` (before 2.0 they also moved the volume's tag in
  `cylinder_D_shaped` and `cylinder_cut`). The cavity's surfaces, for a pressure, are the `INSIDE`
  markers (`INSIDE_CURVED` and `INSIDE_FLAT` in the cylinders with flat sides; with
  `INSIDE_BOTTOM` and `INSIDE_TOP` where there is a floor or roof; before 2.0 plain `cylinder` put
  its inner floor and roof into `INSIDE`); an open end's rim is `TOP` or `BOTTOM`. An inner radius
  of 0, or a floor and roof that fill the height, give a solid cylinder without `INSIDE` markers.
- All five cylinders are structured by default (`mesh_backend="numpy"`, 2.0 and later, no gmsh
  needed): an O-grid (a centre square and a ring of blocks) in each cross-section, extruded along
  z, with cells of about `char_length`, split into tetrahedra or kept as hexahedra with
  `cell_type="hexahedron"` (`geo cylinder --cell-type hex`). `mesh_backend="gmsh"`
  (`--mesh-backend gmsh`) makes unstructured gmsh tetrahedra, also of orders above 2. Both write the
  same markers. In the numpy mesh each flat and each curved part (a fillet joins its arc) gets
  at least one cell along it, so a short flat (a flat-face distance close to the radius) makes
  thin cells through the whole wall and height.
- A quality guard in the numpy backend only (2.0; `mesh_backend="gmsh"` meshes these shapes). Inner
  and outer flats at very different angular positions (very different flat-face distance /
  radius ratios), or a flat close to the centre, fold or flatten the wall's cells at the flats'
  ends. `cylinder_racetrack`, `cylinder_D_shaped` and `cylinder_cut` then raise a `ValueError`
  naming `inner_flat_face_distance`, `outer_flat_face_distance` and, in `cylinder_cut`,
  `fillet_radius` with their values, and saying what helps: similar ratios, a smaller fillet, a
  smaller `char_length`. The guard checks the mapping, by the hexahedra's quality (worst scaled
  Jacobian at least 0.1), whichever `cell_type` is asked for. Tetrahedra split from thin or long
  cells (a tiny flat, a thin floor or roof layer, a coarse `char_length`) can still score low,
  arbitrarily low for very thin layers (the score scales with the layer's thickness): use a smaller `char_length`, and avoid floor and roof layers much thinner
  than it, for better tetrahedra. In `cylinder_cut` each fillet must also be smaller than its
  flat-face distance.

## Markers

Names and tags of the physical groups each function writes, by dimension (points; curves;
surfaces; volume). Read the tags from the file by name rather than hard-coding them: they differ
between functions and between variants.

| Function | Markers |
|---|---|
| `lv_ellipsoid` | `ENDOPT` 1, `EPIPT` 2; `EPIRING` 3, `ENDORING` 4; `BASE` 5, `ENDO` 6, `EPI` 7; `MYOCARDIUM` 8 |
| `lv_ellipsoid_flat_base` | `ENDOPT` 1, `EPIPT` 2; `EPIRING` 3, `ENDORING` 4; `BASE` 5, `ENDO` 6, `EPI` 7; `MYOCARDIUM` 8 |
| `prolate_lv_ellipsoid` | `ENDOPT` 1, `EPIPT` 2; `EPIRING` 3, `ENDORING` 4; `BASE` 5, `ENDO` 6, `EPI` 7; `MYOCARDIUM` 8 |
| `prolate_lv_ellipsoid_flat_base` | `ENDOPT` 1, `EPIPT` 2; `EPIRING` 3, `ENDORING` 4; `BASE` 5, `ENDO` 6, `EPI` 7; `MYOCARDIUM` 8 |
| `lv_ellipsoid` with the apex off the axis (`mu_apex_endo=-2.8`, `mu_apex_epi=-2.9`) | `ENDOPT` 1, `EPIPT` 2; `EPIRING` 3, `ENDORING` 4; `BASE` 5, `ENDO` 6, `EPI` 7, `APEX` 9; `MYOCARDIUM` 8 |
| `create_benchmark_geometry_land15` | `ENDOPT` 1, `EPIPT` 2; `EPIRING` 3, `ENDORING` 4; `BASE` 5, `ENDO` 6, `EPI` 7; `MYOCARDIUM` 8 |
| `lv_ellipsoid_2D` | `ENDOPT` 1, `EPIPT` 2, `ENDORING` 8, `EPIRING` 9; `APEX` 3, `ENDO` 5, `EPI` 6, `BASE` 7; `MYOCARDIUM` 4 (a surface) |
| `biv_ellipsoid` | `EPI` 1, `BASE` 2, `LV` 3, `RV` 4; `Myocardium` 1 |
| `slab` | `X0` 1, `X1` 2, `Y0` 3, `Y1` 4, `Z0` 5, `Z1` 6; `Myocardium` 7 |
| `slab_in_bath` (`bx`, `by` > 0) | `X0` 1, `X1` 2, `y0` 3, `Y1` 4, `Z0` 5, `Z1` 6, `BathX0` 7, `BathX1` 8, `BathY0` 9, `BathY1` 10, `BathZ0` 11, `BathZ1` 12; `Myocardium` 13, `Bath` 14 |
| `slab_in_bath` with no side margins (the defaults) | `X0` 1, `X1` 2, `y0` 3, `Y1` 4, `Z0` 5, `Z1` 6, `BathZ0` 11, `BathZ1` 12; `Myocardium` 13, `Bath` 14 |
| `cylinder` | `INSIDE` 1, `OUTSIDE` 2, `TOP` 3, `BOTTOM` 4; `VOLUME` 5 |
| `cylinder` with floor and roof | `INSIDE` 1, `OUTSIDE` 2, `TOP` 3, `BOTTOM` 4, `INSIDE_TOP` 6, `INSIDE_BOTTOM` 7; `VOLUME` 5 |
| `cylinder` with floor only | `INSIDE` 1, `OUTSIDE` 2, `TOP` 3, `BOTTOM` 4, `INSIDE_BOTTOM` 7; `VOLUME` 5 |
| `cylinder_elliptical` | `INSIDE` 1, `OUTSIDE` 2, `TOP` 3, `BOTTOM` 4; `VOLUME` 5 |
| `cylinder_elliptical` with floor and roof | `INSIDE` 1, `OUTSIDE` 2, `TOP` 3, `BOTTOM` 4, `INSIDE_TOP` 6, `INSIDE_BOTTOM` 7; `VOLUME` 5 |
| `cylinder_elliptical` with floor only | `INSIDE` 1, `OUTSIDE` 2, `TOP` 3, `BOTTOM` 4, `INSIDE_BOTTOM` 7; `VOLUME` 5 |
| `cylinder_racetrack` | `INSIDE_CURVED` 8, `INSIDE_FLAT` 9, `OUTSIDE_CURVED` 10, `OUTSIDE_FLAT` 11, `TOP` 3, `BOTTOM` 4; `VOLUME` 5 |
| `cylinder_D_shaped` | `INSIDE_CURVED` 8, `INSIDE_FLAT` 9, `OUTSIDE_CURVED` 10, `OUTSIDE_FLAT` 11, `TOP` 3, `BOTTOM` 4; `VOLUME` 5 |
| `cylinder_D_shaped` with floor and roof | `INSIDE_CURVED` 8, `INSIDE_FLAT` 9, `OUTSIDE_CURVED` 10, `OUTSIDE_FLAT` 11, `TOP` 3, `BOTTOM` 4, `INSIDE_TOP` 6, `INSIDE_BOTTOM` 7; `VOLUME` 5 |
| `cylinder_D_shaped` with floor only | `INSIDE_CURVED` 8, `INSIDE_FLAT` 9, `OUTSIDE_CURVED` 10, `OUTSIDE_FLAT` 11, `TOP` 3, `BOTTOM` 4, `INSIDE_BOTTOM` 7; `VOLUME` 5 |
| `cylinder_cut` | `INSIDE_CURVED` 8, `INSIDE_FLAT` 9, `OUTSIDE_CURVED` 10, `OUTSIDE_FLAT` 11, `TOP` 3, `BOTTOM` 4; `VOLUME` 5 |
| `cylinder_cut` with floor and roof | `INSIDE_CURVED` 8, `INSIDE_FLAT` 9, `OUTSIDE_CURVED` 10, `OUTSIDE_FLAT` 11, `TOP` 3, `BOTTOM` 4, `INSIDE_TOP` 6, `INSIDE_BOTTOM` 7; `VOLUME` 5 |
| `cylinder_cut` with floor only | `INSIDE_CURVED` 8, `INSIDE_FLAT` 9, `OUTSIDE_CURVED` 10, `OUTSIDE_FLAT` 11, `TOP` 3, `BOTTOM` 4, `INSIDE_BOTTOM` 7; `VOLUME` 5 |

- Every cylinder marker has a fixed tag (2.0 and later), the same in all five functions and both
  backends. Before 2.0 the cylinders other than `cylinder` numbered their markers in turn, and
  `cylinder_racetrack` split each curved and flat side into two numbered groups.
- The volume is `MYOCARDIUM`, `Myocardium` or `VOLUME`, depending on the function, and the BiV's
  volume shares tag 1 with its `EPI` surface (different dimensions, so readers keep them apart).
- In `slab_in_bath` the lower y face is `y0`, in lower case, unlike `slab`'s `Y0`.
- `ENDOPT` and `EPIPT` are the LV's apex points (with an open apex, its rim's points at theta = 0,
  in the plane z = 0).
  With `mesh_backend="gmsh"` `ENDORING` and `EPIRING` are **not** the base's edges: they hold meridian
  curves from apex to base ([gotchas.md](gotchas.md)); with `mesh_backend="numpy"` they are.
<!-- verified: test_agent_skill.py::test_skill_marker_table generates every function (and the variants) and compares names and tags; the fixed tags are structured.cylinder.MARKERS, shared by both backends (test_cylinder_profiles.py checks the gmsh files' groups against them) -->

## Defaults that differ between Python and `geo`

The `geo` commands are named after the functions (`geo lv-ellipsoid`, `geo cylinder-d-shaped`),
with one option per argument (`--r-short-endo`), except that the cylinders' radii are `--ri` and
`--ro` (`--rix`, `--riy`, `--rox`, `--roy` for the elliptical one). The flat-based and prolate LVs
and `create_benchmark_geometry_land15` have no command. These defaults differ:

| Function | Argument | Python | `geo` |
|---|---|---|---|
| `lv_ellipsoid` | `r_short_endo` | 0.025 | 7.0 |
| `lv_ellipsoid` | `r_short_epi` | 0.035 | 10.0 |
| `lv_ellipsoid` | `r_long_endo` | 0.09 | 17.0 |
| `lv_ellipsoid` | `r_long_epi` | 0.097 | 20.0 |
| `lv_ellipsoid` | `psize_ref` | 0.005 | 3.0 |
| `lv_ellipsoid_2D` | `psize_ref` | 3.0 | 1.0 |
| `slab` | `lz` | 3.0 | 1.0 |
| `slab_in_bath` | `dx` | 0.001 | 0.01 |
| `biv_ellipsoid` | `char_length` | 0.4 | 0.5 |
| `biv_ellipsoid` | `rv_wall_thickness` | 0.4 | 0.3 |
| `cylinder_cut` | `char_length` | 2.0 | 10.0 |
| `cylinder_elliptical` | `inner_radius_x` (`--rix`) | 10.0 | 13.0 |
| `cylinder_elliptical` | `inner_radius_y` (`--riy`) | None | 13.0 |
| `cylinder_elliptical` | `outer_radius_y` (`--roy`) | None | 20.0 |

In Python, `None` for a `_y` radius means the same as the `_x` radius. Also `verbose` (gmsh's messages) defaults to on in the Python cylinder functions and off in `geo`.
`lv_ellipsoid`'s `geo` defaults give a flat base at x = 5; its Python defaults do not.
<!-- verified: test_agent_skill.py::test_skill_defaults_table compares every row with inspect.signature and the click defaults, and fails on any differing default the table leaves out -->
