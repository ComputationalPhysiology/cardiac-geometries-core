---
name: cardiac-geometries-core-meshing
description: Generate idealised cardiac meshes as gmsh .msh files with cardiac-geometries-core - LV ellipsoids (truncated, flat-based, prolate, 2D axisymmetric), a BiV, slabs (also inside a bath) and thick cylinders (circular, elliptical, racetrack, D-shaped, with floor and roof) - from Python or the geo command line, and check their boundary markers. Use when the user wants a cardiac geometry or mesh file for their own solver, asks about these shapes' parameters, units, axes, mesh size or element order, or needs to install gmsh for this package. For dolfinx meshes with fibres, use cardiac-geometriesx instead.
---

# Idealised cardiac meshes with cardiac-geometries-core

cardiac-geometries-core builds idealised cardiac geometries with gmsh and writes them as `.msh`
files with named boundary markers (physical groups). You drive it from Python
(`cardiac_geometries_core.lv_ellipsoid(...)`, one function per shape) or from the `geo` command
line, which the package's Docker image also runs. It does not make solver meshes, fibres or AHA
segments: cardiac-geometriesx wraps these functions for dolfinx and adds fibres (through
fenicsx-ldrb), so a dolfinx user should start there.

Your job: find out what the user really wants, agree on an approach, build it, and check it before
they rely on it. Work through the five steps in order. Ask one question at a time (use your agent's
question tool if it has one, otherwise ask in plain text).

Reference files (read when a step needs them):
- [install.md](install.md): installing the package and gmsh (pip, conda, Docker), and versions
- [geometries.md](geometries.md): every function, its axes, defaults and units, markers and size
  parameter
- [meshes.md](meshes.md): mesh size and cost, element order, quality, file formats, reading the file,
  checking the markers, MPI
- [gotchas.md](gotchas.md): settings that fail silently or give something else than intended

## Step 1: Check the environment

```bash
python -c "import importlib.metadata as m; print(m.version('cardiac-geometries-core'))"
python -c "import gmsh; print(gmsh.__version__)"
```

Since 2.0 gmsh is an optional extra (`pip install "cardiac-geometries-core[gmsh]"`); the second
command is needed only for the gmsh paths (the LV ellipsoids' default, the BiV, `mesh_backend="gmsh"`).

- The skill describes cardiac-geometries-core 2.0. 2.0 adds `cell_type` (hexahedra, and
  quadrilaterals in 2D) and `mesh_backend`, makes numpy the default for the slab and the cylinders, makes
  gmsh optional, unifies the markers and deprecates `slab_in_bath`. 1.7 lets the functions run inside your own gmsh
  session, cleans up after a failed call, marks every BiV surface for any RV offset, and meshes
  without Netgen (with a warning); [gotchas.md](gotchas.md) says what older versions do instead. 1.6
  added `order` (higher-order elements). 1.4 added `floor_thickness` and `roof_thickness` to the cylinders and renamed the BiV's
  endocardial markers to `LV` and `RV` (they were `LV_ENDO` and `RV_ENDO`, with other default
  dimensions); 1.2 added `cylinder_elliptical`, 1.1 `cylinder_cut`. Check the installed version by
  the feature you need (`inspect.signature(cardiac_geometries_core.slab)` lists `order` or not).
- gmsh must be built with OpenCASCADE: the BiV, and the slab and the cylinders with
  `mesh_backend="gmsh"` use it (only the LV ellipsoids do without). Check with
  `python -c "import gmsh; gmsh.initialize(); print(gmsh.option.getString('General.BuildOptions'))"`
  and look for `OpenCASCADE`.
- If the import fails, or pip cannot find gmsh (there is no PyPI wheel for Linux on ARM, `aarch64`),
  go to [install.md](install.md). Never install anything without asking.

## Step 2: Interview the user

Skip a topic when the answer is already clear, or when it would not change what you build.

1. **What the mesh is for**, and what will read it: their own solver, FEniCS/dolfinx, another
   package, or only viewing. A dolfinx user who also wants fibres or AHA segments is better served by
   cardiac-geometriesx (see Related skills); say so before going on.
2. **The shape**: a left ventricle (truncated ellipsoid, or with a flat base; 3D, or 2D
   axisymmetric), both ventricles, a slab (alone, or inside a bath for extracellular potentials), or
   a thick cylinder (circular, elliptical, racetrack, D-shaped; open or closed by a floor and a
   roof). [geometries.md](geometries.md) shows each.
3. **The dimensions and their unit.** The package has no units: every length is in the unit the
   user's solver expects, and the defaults suggest different ones (metres for `lv_ellipsoid`, mm for
   the flat-based LV, slab and cylinders, cm for the BiV). Ask for the unit, then for the
   dimensions, or offer the defaults scaled to that unit. The LV defaults are a benchmark's small
   LV, not an adult's; for a realistic size ask for dimensions from the user's data or a source.
   For a cylinder, ask whether "the wall" means the curved or the flat side.
4. **The resolution**: an element size, or a target number of elements or nodes. Give the
   cost table in [meshes.md](meshes.md) when they are unsure.
5. **The boundaries they need marked** (for boundary conditions or stimulus regions), and whether
   the names and tags in [geometries.md](geometries.md) suit their reader. Regions inside (a
   stimulus cube) are not marked, and the gmsh LV has no base-ring markers ([gotchas.md](gotchas.md)).
   If they apply pressures or fluxes, ask how their solver gets the normal.
6. **The element order**: linear, or quadratic with curved boundaries (`order=2`).
7. **How they will run it**: a Python script (recommended: rerunnable and every argument explicit),
   the `geo` command, or Docker without installing anything.
8. **The file format**, if their reader is older: gmsh writes format 4.1; some readers need 2.2.

## Step 3: Propose alternatives

Propose 2–3 options with trade-offs and a recommendation, then summarise the choice and wait for an
explicit yes. The axes that matter:

- **Which LV function.** `lv_ellipsoid` cuts the base by angles and puts the apex at -x;
  `lv_ellipsoid_flat_base` (and `create_benchmark_geometry_land15`, its defaults: the Land et al.
  2015 mechanics benchmark) cuts at a plane and puts the apex at +x. The prolate versions take a
  focal length and confocal coordinates instead of radii. `lv_ellipsoid_2D` gives the half
  cross-section for an axisymmetric model (gmsh triangles by default; `mesh_backend="numpy"` or
  `cell_type="quadrilateral"` for a structured one). The 3D LVs are unstructured gmsh tetrahedra by
  default, or structured with `mesh_backend="numpy"` (no gmsh needed; `cell_type="hexahedron"` keeps
  the hexahedra), whose surfaces are exact and whose `ENDORING`/`EPIRING` are the base rings.
- **Which cylinder function.** `cylinder_cut` (racetrack or D-shaped, with fillets) and
  `cylinder_racetrack` / `cylinder_D_shaped` (sharp corners) write the same markers
  ([geometries.md](geometries.md)). All cylinders are structured O-grid meshes by default
  (`mesh_backend="numpy"`, no gmsh needed; `cell_type="hexahedron"` keeps the hexahedra), or
  unstructured gmsh tetrahedra with `mesh_backend="gmsh"`.
- **Python, `geo` or Docker.** Same geometry, but some defaults differ between Python and `geo`
  (the table in [geometries.md](geometries.md)); pass every dimension explicitly in either.
- **This package or another.** cardiac-geometriesx for dolfinx meshes with fibres, AHA segments and
  patient geometries; a structured box mesh from the solver itself (for example
  `dolfinx.mesh.create_box`) when a slab must have an exact, uniform resolution (for example the
  benchmark's resolutions in a convergence study): the slab here is a structured grid split into
  tetrahedra (`mesh_backend="numpy"`, the default), or an unstructured tetrahedral mesh with
  `mesh_backend="gmsh"`; `cell_type="hexahedron"` keeps the hexahedra.

## Step 4: Build

Write a short script that passes every argument the user chose, by keyword, and writes into a
folder of results. For a coarse LV in mm:

```python
from pathlib import Path

import cardiac_geometries_core as cgc

outdir = Path("results")
outdir.mkdir(exist_ok=True)
path = cgc.lv_ellipsoid_flat_base(
    mesh_name=outdir / "lv.msh",
    r_short_endo=7.0,
    r_short_epi=10.0,
    r_long_endo=17.0,
    r_long_epi=20.0,
    quota_base=-5.0,
    psize=3.0,
    order=1,
)
print(path)
```

The same with the command line (the flat-based LV has no command; `lv-ellipsoid` with these radii
gives a flat base at x = +5 and the apex at -x, but with other long radii pass
`--mu-base-endo` and `--mu-base-epi` as `-acos(b / r_long)` for a flat base at x = b, see
[geometries.md](geometries.md)):

```bash
geo lv-ellipsoid --r-short-endo 7 --r-short-epi 10 --r-long-endo 17 --r-long-epi 20 --psize-ref 3 results/lv.msh
```

- Read the installed signature before using an argument
  (`python -c "import inspect, cardiac_geometries_core as c; print(inspect.signature(c.slab))"`, or
  `geo slab --help`); some docstrings give other defaults than the code ([gotchas.md](gotchas.md)).
- Every function returns the path it wrote, always with the suffix `.msh`.
- From 1.7 the functions can be called inside your own gmsh session, which they leave as they
  found it. With older versions call them outside it (each one starts and ends gmsh), and if one
  raises, call `gmsh.finalize()` before the next, or later calls fail ([gotchas.md](gotchas.md)).
- Under MPI, make the mesh on rank 0 only ([meshes.md](meshes.md)).

## Step 5: Check, then hand over

Before the user relies on the mesh, run the checks in [meshes.md](meshes.md) on the file:

1. The markers are the ones you expect, all present, with their tags (the table in
   [geometries.md](geometries.md)), and **every boundary triangle carries one**: the slab in a bath
   (and, before 1.7, the BiV) can leave surfaces unmarked, or a marker out, without a warning
   ([gotchas.md](gotchas.md)).
2. The bounding box and the apex and base positions match the dimensions and unit the user gave.
3. The element count and the worst element quality (`minSICN`) are reasonable (a BiV's can drop to
   0.01 with small changes), and the mesh has 3D elements at all (inverted radii give an empty mesh
   without an error).
4. For an LV from `lv_ellipsoid`, the base is flat if it should be.
5. Which way each marker's triangles point, if the user's solver takes normals from them.

Then hand over: the file, the unit, the long axis and where apex and base are, the markers with
their tags, the element order, the gmsh version that made it (meshes differ between gmsh versions),
and the script or command that remakes it. Ask before any run that may take more than a few
minutes: an element size of an eightieth of the geometry's length took 7–15 s, and the time grows
about 8 times with each halving ([meshes.md](meshes.md)).

## Related skills

These packages are made to work together, and each has a skill of its own. Hand over to it when the
task moves there.

| Skill | Repository | Use it when |
|---|---|---|
| **cardiac-geometries** | `ComputationalPhysiology/cardiac-geometriesx` | the task needs a dolfinx mesh with markers, fibers, regions or coordinates in one file; the place to start when several packages are involved |
| **ldrb-fibers** | `finsberg/fenicsx-ldrb` | fibers are needed on a dolfinx mesh that already exists, or with control over the method and all angles |
| **ukb-atlas-meshing** | `ComputationalPhysiology/ukb-atlas` | an anatomical heart from the UK Biobank atlas is wanted as surfaces, a `.msh` file or corresponding points, without dolfinx |
| **mesh-warping** | `ComputationalPhysiology/fenicsx-warp` | many shapes with the same mesh topology are wanted, or an extreme shape cannot be meshed directly |
| **ventricular-coordinates** | `ComputationalPhysiology/cardiac-coordinates` | apicobasal, transmural or rotational coordinates, or AHA and RV regions, are needed on a BiV or LV mesh |

If a skill is not installed, offer the user its install command,
`npx skills add REPOSITORY --skill SKILL`, or read it at
`https://raw.githubusercontent.com/REPOSITORY/main/plugins/PACKAGE/skills/SKILL/SKILL.md`, where
`PACKAGE` is the last part of `REPOSITORY`.

For simulations on dolfinx meshes, `finsberg/fenicsx-beat` has the skill **beat-simulation**
(electrophysiology).

## Ground rules

- Do not invent functions, arguments or markers: the functions are those in
  [geometries.md](geometries.md), and the installed signature decides.
- Say the unit of every length you pass, and pass every dimension explicitly: the Python and `geo`
  defaults differ, and they imply different units.
- Say which way the long axis points: x for the LV ellipsoids (apex at -x for `lv_ellipsoid`, at
  +x for `lv_ellipsoid_flat_base`), z for the BiV and the cylinders.
- Check that every boundary triangle is marked, and every marker present, before handing over a BiV
  or a slab in a bath; before 1.7, keep the BiV's `rv_offset_x` at its default or larger.
- `ENDORING` and `EPIRING` are not the gmsh LV's base rings (they are with `mesh_backend="numpy"`);
  surface triangles do not all point out of the volume.
- Name the gmsh version with the mesh; the same call can give another mesh with another gmsh.
