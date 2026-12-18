# Gotchas

Each entry: what happens, why, what to do instead. The comment under each says what was run
(cardiac-geometries-core 1.6.0, gmsh 4.15.2, Linux arm64, unless it says otherwise). Entries headed
"Before 1.7" describe bugs that 1.7.0 fixed: they matter only with an older installed version.

## `geo` and Python give different meshes for the same command

**What happens:** `geo lv-ellipsoid out.msh` makes an LV 25 long with a flat base;
`cgc.lv_ellipsoid("out.msh")` makes one 0.12 long with a slanted base. `geo slab` is 1 thick,
`slab()` 3.
**Why:** the defaults differ for 13 arguments between the functions and the `geo` commands
(the table in [geometries.md](geometries.md)), and imply different units.
**Do instead:** pass every dimension and the mesh size explicitly, in the user's unit, whichever
way you call it.
<!-- verified: test_agent_skill.py::test_skill_defaults_table; the bounding boxes from runs of both -->

## No units, and defaults in three different ones

**What happens:** a mesh in metres goes to a solver in mm (or the reverse), and the conductivities,
stiffnesses or stimulus sizes are off by 1000.
**Why:** the package has no units. `lv_ellipsoid`'s defaults look like metres, the flat-based LV,
the slab and the cylinders like mm, the BiV like cm.
**Do instead:** ask the user's unit and say it with the mesh. To rescale a whole mesh, scale every
length you pass, including the mesh size.
<!-- verified: the defaults from inspect.signature; the comments in biv_ellipsoid's signature say cm -->

## The long axis and the apex point different ways

**What happens:** boundary conditions or a fibre rule meant for the base end up at the apex, or an
LV comes out along x when the solver expects z.
**Why:** the LV ellipsoids lie along x, `lv_ellipsoid` with its apex at -x and
`lv_ellipsoid_flat_base` with its apex at +x; the BiV and the cylinders lie along z (BiV apex at
-z).
**Do instead:** check the bounding box and the `ENDOPT`/`EPIPT` points ([meshes.md](meshes.md)), and
rotate in the solver if needed; tell the user which way the axis points.
<!-- verified: survey.py: lv_ellipsoid ENDOPT (-17, 0, 0), BASE at x 5; lv_ellipsoid_flat_base ENDOPT (17, 0, 0), BASE at x -5; biv z from -4.5 to 1; cylinders z from 0 to 40 -->

## `lv_ellipsoid`'s base is a cone unless the angles match the radii

**What happens:** the base surface is not a plane: with the Python defaults it slants from x 0.0243
to 0.0265.
**Why:** the base is where each surface meets its angle `mu_base_endo` / `mu_base_epi`, at x =
`r_long` cos(`mu_base`). The default angles, -acos(5/17) and -acos(5/20), fit long radii 17 and 20.
**Do instead:** for a flat base at x = b pass `mu_base_endo = -acos(b / r_long_endo)` and
`mu_base_epi = -acos(b / r_long_epi)`, or use `lv_ellipsoid_flat_base`.
<!-- verified: checks.py: BASE x in [0.02425, 0.02647] (Python defaults), [5, 5] (7/10/17/20), [5, 5.5] (r_long_epi 22) -->

## Before 1.7: a geometry call ends your own gmsh session

**What happens:** with 1.6 and earlier, after calling a function inside a script that has its own
gmsh model open, that model is gone and the next gmsh call raises an exception.
**Why:** every function called `gmsh.initialize()` and `gmsh.finalize()`. Since 1.7.0 a function
called inside your session builds into a model of its own, removes it afterwards, and restores your
current model and your gmsh options.
**Do instead:** with an older version, make the mesh first, then open the file in your own session
(`gmsh.open`).
<!-- verified (1.6.0): a gmsh.initialize() + addBox model, then cgc.slab: gmsh.isInitialized() == 0 afterwards and gmsh.model.list() raises. (1.7.0, gmsh 4.14.0): gmsh stays initialized, the model list, the current model and the options are unchanged; test_agent_skill.py::test_skill_behaviour_claims -->

## Before 1.7: after a failed call, later calls fail too

**What happens:** with 1.6 and earlier, once a geometry call has raised (for example
`biv_ellipsoid(base_cut_z=0)`), every later `lv_ellipsoid` call in the same Python process fails
with "The 1D mesh seems not to be forming a closed loop", although its arguments are fine.
**Why:** the failed call stopped before `gmsh.finalize()`, so gmsh stayed initialized with the
half-built model, and `lv_ellipsoid` built into that model. Since 1.7.0 a function finalizes gmsh
(or, in your own session, removes its model) also when it raises.
**Do instead:** with an older version, call `gmsh.finalize()` after catching an error from a
geometry function (or start a new process) before making the next mesh.
<!-- verified (1.6.0): biv_ellipsoid(base_cut_z=0) -> RuntimeError, gmsh.isInitialized() == 1; lv_ellipsoid (7/10/17/20) then fails twice with "closed loop"; after gmsh.finalize() it works. (1.7.0, gmsh 4.14.0): a failed slab call leaves gmsh finalized and lv_ellipsoid works; test_agent_skill.py::test_skill_behaviour_claims -->

## Before 1.7: unmarked boundary, or no `LV` marker, in the BiV

**What happens:** with 1.6 and earlier, moving the RV towards the LV leaves surfaces without a
marker, without a warning. With the cm defaults, `rv_offset_x` 0.99, 0.95 and 0.8 leave the whole
LV endocardium unmarked (752 triangles, and the file has no `LV` marker at all); 0.9, 0.7 and 0.5
leave part of it (`biv_ellipsoid(rv_offset_x=0.5)`: 208 of 3114 boundary triangles). `base_cut_z=0`
raises `RuntimeError: Surface does not fit any known category`.
**Why:** the function sorted the surfaces by bounding boxes and skipped the surface with gmsh tag 9,
which is the right one to skip only for some dimensions. Since 1.7.0 it sorts each surface by the
ellipsoid it lies on, and every offset above (and `base_cut_z=0`) marks every boundary triangle
with all of `EPI`, `BASE`, `LV`, `RV` present.
**Do instead:** with an older version, keep `rv_offset_x` at the default (1.0) or larger, in the
default's proportion to the radii. With any version, run the check in [meshes.md](meshes.md) after
a change of the BiV's dimensions: every boundary triangle marked, and all four surface markers
present.
<!-- verified (1.6.0, gmsh 4.15.2): rv_offset_x 1.2/1.1/1.0/0.6 -> 0 unmarked; 0.99/0.95/0.8 -> 752 unmarked, groups BASE EPI RV only; 0.9 -> 252, 0.7 -> 232, 0.5 -> 208 of 3114; base_cut_z 0 -> RuntimeError. (1.7.0, gmsh 4.14.0): rv_offset_x 0.5/0.6/0.7/0.8/0.9/0.95/0.99/1.0/1.2 and base_cut_z 0 -> 0 unmarked, all of BASE EPI LV RV; test_agent_skill.py::test_skill_lv_and_biv_claims, test_robustness.py::test_biv_marks_every_surface_correctly -->

## A gmsh without Netgen

**What happens:** with 1.7.0 and later, every function except `biv_ellipsoid` warns
(`RuntimeWarning: This gmsh is built without Netgen ...`) and makes a mesh that differs from the
one a gmsh with Netgen makes. With 1.6 and earlier, `lv_ellipsoid`, `lv_ellipsoid_2D`, `slab` and
`slab_in_bath` raise `Netgen optimizer is not compiled in this version of Gmsh` instead.
**Why:** the functions optimize the mesh with gmsh's Netgen optimizer, which some gmsh builds
(Debian's `python3-gmsh` package, for one) leave out.
**Do instead:** check `General.BuildOptions` for `Netgen` ([install.md](install.md)); the x86_64
PyPI wheel and the gmsh in the dolfinx images have it. A mesh made without it is usable, but name the build
with it, as its element counts differ.
<!-- verified (gmsh 4.14.0, Debian's python3-gmsh, no Netgen): Mesh.OptimizeNetgen = 1 then generate(3) -> "Netgen optimizer is not compiled in this version of Gmsh"; 1.7.0 warns, test_robustness.py::test_without_netgen_warns_and_meshes; the build options of the x86_64 PyPI wheel of gmsh 4.15.2 list Netgen, and install.md's dolfinx image lists it -->

## The BiV's element quality jumps with small changes

**What happens:** the worst element of a BiV is fine at one size and nearly flat at the next: with
the defaults, worst `minSICN` 0.26 at `char_length` 0.25, 0.07 at 0.22, 0.30 at 0.21; with
`rv_offset_x` 1.1 it is 0.01.
**Why:** the fused and cut ellipsoids leave thin slivers of surface near the septum and the base,
which some sizes resolve badly.
**Do instead:** check the worst quality ([meshes.md](meshes.md)) of every BiV you make, and if it
is far below the others (around 0.1 or less), try a slightly different `char_length`.
<!-- verified: char_length sweep 0.5 ... 0.18 with defaults: minSICN 0.26 0.25 0.10 0.26 0.07 0.30 0.24 0.30 0.27; rv_wall_thickness 0.3: 0.10 0.08 0.30 0.05 0.04; rv_offset_x 1.1: 0.01; scenario run 3 found 0.01-0.28 in mm -->

## The LV's `ENDORING` and `EPIRING` are not the base rings

**What happens:** a boundary condition on `ENDORING` or `EPIRING` acts along the whole length of the
ventricle, from apex to base, not on the base's edge.
**Why:** in `lv_ellipsoid` and `lv_ellipsoid_flat_base` (and the functions built on them) meshed
with gmsh (the default) each of these markers mixes curves from the seams of the revolution:
`EPIRING` holds one epicardial and three endocardial meridians (apex to base), and `ENDORING` the
radial base line in the plane z = 0 and three epicardial meridians. Neither holds the circles where
the base meets the endocardium and the epicardium.
**Do instead:** pass `mesh_backend="numpy"` (2.0 and later), whose `ENDORING` and `EPIRING` are the
edges `BASE` shares with `ENDO` and `EPI`; or take the base rings from the gmsh mesh: the nodes of
`BASE` at the endocardial and epicardial radii (or the edges `BASE` shares with `ENDO` and `EPI`).
The apex points `ENDOPT` and `EPIPT` are correct.
<!-- verified: per curve of the groups (gmsh 4.15.2, 7/10/17/20; the entity bounding boxes in tests/structured/lv_gmsh_models.json): EPIRING curve 4 spans x -5..20 with r 0..9.99 (the whole epicardial meridian), curves 9/26/43 x -5..17 r 0..7; ENDORING curve 2 is the radial base line (x -5, r 6.69..9.68), curves 7/24/41 span x -5..20; same in lv_ellipsoid; test_agent_skill.py::test_skill_behaviour_claims -->

## Surface triangles point different ways

**What happens:** a solver that takes the direction of a pressure or a flux from the order of a
surface triangle's nodes gets the sign wrong on some surfaces.
**Why:** gmsh keeps the orientation of the geometry's faces. In `lv_ellipsoid` every marked triangle
points into the wall; in `lv_ellipsoid_flat_base`, the slabs and the BiV every one points out of the
volume; in the gmsh cylinders the inner walls (`INSIDE`, `INSIDE_CURVED`, `INSIDE_FLAT`, ...) point into
the wall while the other surfaces, the inner floor and roof included, point out. The structured
meshes (`mesh_backend="numpy"`, the default for the slab and the cylinders, an option for the LV) point
every marked facet out of the volume, the cylinders' `INSIDE` markers included (into the cavity).
**Do instead:** take the outward normal from the volume element the face belongs to (as dolfinx's
`FacetNormal` does), or check and flip: the check in [meshes.md](meshes.md) counts, per marker, the
triangles that point out of the volume.
<!-- verified: check_block2 on lv_ellipsoid (0 of 382 ENDO out), lv_ellipsoid_flat_base (380 of 380), slab, slab_in_bath, biv (all out), cylinder (+ floor), cylinder_elliptical, cylinder_racetrack, cylinder_D_shaped (INSIDE* 0 out, the rest all out), cylinder_cut d_shaped with floor (INSIDE_FLAT/INSIDE_CURVED 0 out, INSIDE_BOTTOM all out); numpy (2.0 branch): cylinder(floor_thickness=3, roof_thickness=3), cylinder_elliptical and slab, every marker all out; racetrack, D-shaped and cut cylinders: test_cylinder_profiles.py asserts every facet outward; test_agent_skill.py::test_skill_behaviour_claims -->

## `slab_in_bath` with its Python defaults

`slab_in_bath` is deprecated in 2.0 and will be removed: it raises a `DeprecationWarning` (and
`geo slab-in-bath` prints the same message). Prefer `slab` for new work.

**What happens:** with no arguments it runs for minutes (stopped after five); with `dx` 0.05 and
the default margins it leaves 360 of 1448 boundary triangles unmarked, prints 16 lines, and names
the lower y face `y0` (lower case).
**Why:** the default `dx` 0.001 on a 1 × 0.01 × 0.7 box asks for tens of millions of elements (an estimate); with
`bx` = `by` = 0 the bath's side faces match none of the marker positions.
**Do instead:** pass `dx` (and the dimensions) explicitly, give the bath side margins (`bx`,
`by` > 0) if its sides need markers, and look up the marker names in [geometries.md](geometries.md).
<!-- verified: the default run stopped after > 5 min; unmarked.py: dx 0.05 -> 360 of 1448 unmarked, 8 "Wtf!" lines; bx = by = 0.1 -> 0 unmarked; checks.py: 16 lines on stdout; test_agent_skill.py::test_skill_behaviour_claims -->

## Inverted or impossible dimensions are accepted

**What happens:** `cylinder(inner_radius=20, outer_radius=15, mesh_backend="gmsh")` writes a file with
no elements and no error, and `cylinder_cut(inner_radius=25, mesh_backend="gmsh")` (outer 20) writes a
mesh without complaint (the default numpy backend raises a `ValueError` for both); with either
backend a `fillet_radius` too large for the corner is reduced without a word.
**Why:** the gmsh versions check only the flat-face distances against the radii (`ValueError`), and
the fillet is capped at the gap.
The numpy backend also rejects valid shapes it can't mesh well: its quality guard raises when
the inner and outer flats sit at very different angular positions or a flat is close to the
centre, and in `cylinder_cut` a fillet must be smaller than its flat-face distance
([geometries.md](geometries.md)). The guard checks the mapping (the hexahedra's quality); the
tetrahedra split from thin or long cells can still score arbitrarily low for very thin layers,
so use a smaller `char_length` (and floor and roof layers not much thinner than it) for better tetrahedra.
**Do instead:** check inner < outer yourself, and run the check in [meshes.md](meshes.md), which
reports an empty mesh. For a shape the numpy backend rejects, pass `mesh_backend="gmsh"`.
<!-- verified: cylinder ri 20 ro 15 -> no elements (mesh_backend="gmsh"; numpy: ValueError); cylinder_cut inner 25 -> 1443 tets; fillet_radius 20 gives the same mesh as None (2358 tets, minSICN 0.302); inner_flat_face_distance 14 -> ValueError; numpy guard: structured.cylinder.HEXAHEDRON_FLOOR, test_cylinder_profiles.py::test_profile_cylinder_guard; test_agent_skill.py::test_skill_behaviour_claims -->

## Marker names and tags differ between shapes

**What happens:** code that looks up `"MYOCARDIUM"` or tag 7 works for one shape and fails, or
silently picks another region, for the next.
**Why:** the volume is `MYOCARDIUM`, `Myocardium` or `VOLUME`; tags depend on the function, and a
cylinder's floor or roof adds markers (and, before 2.0, moved the volume's tag in
`cylinder_D_shaped` and `cylinder_cut`).
**Do instead:** read the tags from the file by name ([meshes.md](meshes.md)), and check the names in
[geometries.md](geometries.md).
<!-- verified: test_agent_skill.py::test_skill_marker_table -->

## A slab thinner than its mesh size

**What happens:** the elements are flattened across the slab: worst `minSICN` 0.08 for
`slab(lz=0.1, dx=0.25)`.
**Why:** `dx` sets both gmsh's minimum and maximum element size. This is the `mesh_backend="gmsh"`
behaviour: the default numpy slab puts at least one cell across, so its cells are thin but valid.
**Do instead:** keep `dx` at most the thinnest dimension; for a thin sheet with an exact number of
elements across it, use a structured mesh from the solver.
<!-- verified: thin-slab runs: lz 3 / 1 / 0.5 with dx 1: 0.48 / 0.36 / 0.35; lz 0.5 dx 0.25: 0.46; lz 0.1 dx 0.25: 0.08 -->

## The file name changes

**What happens:** `slab("mesh.vtk")` writes `mesh.msh`; `slab()` writes to a temporary file;
`cylinder_racetrack()`, `cylinder_D_shaped()` and `cylinder_cut()` without a name write
`cylinder_flat_sides.msh`, `cylinder-d-shaped.msh` and `cylinder_cut.msh` in the current folder.
**Why:** the suffix is always replaced by `.msh`, and the default names differ.
**Do instead:** pass `mesh_name` and use the returned path; convert the format afterwards
([meshes.md](meshes.md)).
<!-- verified: checks.py: slab("out/my.vtk") -> out/my.msh, slab() -> /tmp/tmp*.msh; the defaults from inspect.signature -->

## Docstrings that disagree with the code

**What happens:** following `help(cylinder)` gives another mesh than expected.
**Why:** some docstrings give old defaults: `cylinder` says outer radius 20, floor and roof 10 and
`char_length` 10 (the code: 15, 0, 0, 5); before 2.0 `cylinder_cut` said `roof_thickness` defaults
to None and mirrors the floor (the code: 0.0); `lv_ellipsoid_2D` quotes `lv_ellipsoid`'s metre defaults.
Some `geo` help texts contradict themselves too: `geo cylinder-cut --help` describes
`--inner-flat-face-distance` and `--outer-flat-face-distance` with "Default is 5.0" and "15.0" in
the text, while the defaults are 10 and 17.
**Do instead:** read the signature (`inspect.signature`), or the `[default: ...]` values in
`geo <command> --help`, not the descriptions.
<!-- verified: inspect.getdoc vs inspect.signature for cylinder, cylinder_cut, lv_ellipsoid_2D; geo cylinder-cut --help text (found by scenario run 4) -->

## Meshes differ between gmsh versions and builds

**What happens:** the same call gives another mesh (number of elements, node positions) with
another gmsh, or with the same gmsh on another platform: `lv_ellipsoid` (7/10/17/20, `psize_ref`
3) gave 2,808 tetrahedra with gmsh 4.15.2 on Linux arm64 and 2,838 on Linux x86_64. A gmsh
without OpenCASCADE cannot make the slabs, the BiV or the cylinders.
**Why:** gmsh's meshing algorithms change between versions, and floating-point results differ
between processors; the slabs, BiV and cylinders use gmsh's OpenCASCADE kernel, which some builds
leave out.
**Do instead:** name the gmsh version with the mesh, remake all meshes of a study with one gmsh,
and check `General.BuildOptions` for `OpenCASCADE` ([install.md](install.md)).
<!-- verified: the OpenCASCADE use per function from the source; the build options of this gmsh; 2,808 tets on Linux arm64 (source build) and 2,838 in the repository's CI on Linux x86_64, both gmsh 4.15.2. That meshes differ between versions is the maintainer's experience -->

## No PyPI gmsh on Linux ARM

**What happens:** `pip install cardiac-geometries-core` stops with "No matching distribution found
for gmsh" (or a dependency conflict) on Linux `aarch64`.
**Why:** gmsh's PyPI wheels cover Linux on `x86_64`, macOS and Windows only.
**Do instead:** install gmsh from conda-forge (`python-gmsh`) or use a Docker image with gmsh
([install.md](install.md)).
<!-- verified: see install.md -->
