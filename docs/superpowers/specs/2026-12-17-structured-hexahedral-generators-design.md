# Structured meshes with numpy, hexahedral generators, and gmsh as an optional extra

Status: design, awaiting Henrik's approval. Date: 2026-12-17.

## Context and why

Henrik wants hexahedral meshes supported natively across the cardiac toolchain. Users ask for them, and a
paper in preparation should not have to list "no hexahedral meshes" as a limitation. This document is the
first of five pieces of work, each with its own spec and PR:

0. **cardiac-geometries-core (this document):** structured meshes built with numpy, hexahedral
   generators, and gmsh as an optional extra.
4. **ukb-atlas:** a structured hexahedral BiV built from biv-me's control elements.
1. **cardiac-geometriesx:** a `cell_type` switch that passes through to core and ukb-atlas, a
   tetrahedron-to-hexahedron split for meshes without a structured generator, hexahedral `from_volume`, and
   its own uniform hexahedral refinement.
2. **fenicsx-ldrb:** tests on hexahedra (it already works on them).
3. **cardiac-coordinates:** native hexahedral Cobiveco, UVC and AHA.

They run in the order 0, 4, 1, 2, 3. cardiac-geometriesx will call what this piece builds.

Henrik's experience with gmsh's OCC kernel is that it is not always available, and that gmsh upgrades
can break meshes that used to work. So:
- the structured meshes are built with numpy, not gmsh;
- the cylinders and the slab move to numpy entirely, for both cell types;
- gmsh becomes an optional dependency.

Henrik also asked for this to be a full refactoring: the generators' marker quirks are fixed, not
carried over.

## Goals

### A numpy mesh builder

A gmsh-free module builds structured meshes from block layouts mapped onto analytic shapes:
- **Cell types:** hexahedra (quadrilaterals in 2D) natively, and tetrahedra by splitting each
  hexahedron. The split must be conforming, so neighbouring hexahedra cut their shared faces along the
  same diagonal.
- **Exact surfaces:** boundary nodes lie exactly on the analytic surfaces (ellipsoids, cylinder walls,
  planes).
- **Order:** `order=1` gives linear cells. `order=2` gives curved second-order cells (27-node hexahedra,
  9-node quadrilaterals, 10-node tetrahedra), with the extra nodes placed exactly by the mapping.
- **Output:**
  - The mesh is returned in memory: points, cells, cell type, order, and the physical groups per
    dimension with their names and ids. Piece 1 builds DOLFINx meshes from this directly, without a
    file or gmsh.
  - It is also written as a gmsh `.msh` file by core's own writer, without gmsh. gmsh, meshio and
    DOLFINx (`dolfinx.io.gmsh`) can read the file, with its physical groups.
  - The generator functions keep returning the `Path`, as now.

### Generators

| Generator | Tetrahedra (default) | `cell_type="hexahedron"` |
|---|---|---|
| `slab` | **numpy** (was gmsh); gmsh with `mesher="gmsh"` | numpy |
| `cylinder`, `cylinder_elliptical` | **numpy** (was gmsh); gmsh with `mesher="gmsh"` | numpy |
| `cylinder_racetrack`, `cylinder_D_shaped`, `cylinder_cut` | **numpy** (was gmsh), see "Fallback" below; gmsh with `mesher="gmsh"` | numpy |
| `lv_ellipsoid`, `lv_ellipsoid_flat_base`, `prolate_lv_ellipsoid`, `prolate_lv_ellipsoid_flat_base`, `create_benchmark_geometry_land15` | gmsh, unchanged; numpy with `mesher="numpy"` | numpy |
| `lv_ellipsoid_2D` | gmsh, unchanged; numpy with `mesher="numpy"` | numpy (quadrilaterals) |
| `biv_ellipsoid` | gmsh, unchanged | not available (split route in piece 1) (superseded by `2026-12-22-biv-surface-blocks-design.md`) |
| `slab_in_bath` | gmsh, **deprecated** | not available |

- **New arguments:**
  - `cell_type="tetrahedron"` (default) or `"hexahedron"` on every generator in the table except
    `biv_ellipsoid` and `slab_in_bath`.
  - `--cell-type` on their CLI commands.
  - A `mesher` argument, `"numpy"` or `"gmsh"`, with `--mesher` on the CLI, on the same generators.
    The default is `"numpy"` for the slab and cylinders, and `"gmsh"` for the LV generators. Users who
    want the gmsh version of a slab or cylinder keep it with `mesher="gmsh"`.
  - `cell_type="hexahedron"` uses numpy. Asking for it together with `mesher="gmsh"` is an error.
  - **The gmsh slab and cylinders keep their gmsh code, but write the new markers.** Their
    geometry and meshing are otherwise as before, so `mesher="gmsh"` gives the old mesh with the
    corrected markers.
- **The same shape for both cell types and meshers:** the same geometric parameters (radii, angles,
  base position, lengths, thicknesses) describe the same shape whichever cell type or mesher is used.
- **The LV's tetrahedral default does not change:** for the same parameters, the LV generators give the
  same gmsh mesh as before, as far as gmsh is deterministic. The paper's meshes depend on this; Henrik
  decided to switch the default after the paper.
- **The slab and cylinders do change:** their tetrahedral meshes change, because they are now structured
  meshes from numpy. This goes in the release note.
- **Fallback:** the racetrack, D-shaped and cut cylinders are a 2D profile extruded. Their numpy
  version maps the angle onto the profile. If a profile cannot be mapped without inverted cells over
  its accepted parameters, that generator's default stays `mesher="gmsh"`, and hexahedra raise
  `NotImplementedError`. The builder reports which ones fell back.
- **`slab_in_bath`:** a `DeprecationWarning` saying it will be removed, matching cardiac-geometriesx,
  which already deprecates its wrapper. No other work on it.

### Markers: consistent, with the quirks fixed

- **Within a generator:** the physical-group names and ids are the same for every cell type and mesher.
- **The same ids whatever the parameters:** a group that is empty for some parameters is still written,
  or at least keeps its id. No numbering assigned in order.
- **One scheme for all cylinders, with fixed ids:**

  | Name | Id |
  |---|---|
  | `INSIDE` | 1 |
  | `OUTSIDE` | 2 |
  | `TOP` | 3 |
  | `BOTTOM` | 4 |
  | `VOLUME` | 5 |
  | `INSIDE_TOP` | 6 |
  | `INSIDE_BOTTOM` | 7 |
  | `INSIDE_CURVED` | 8 |
  | `INSIDE_FLAT` | 9 |
  | `OUTSIDE_CURVED` | 10 |
  | `OUTSIDE_FLAT` | 11 |

  - `INSIDE_TOP` and `INSIDE_BOTTOM` mark the faces of the cavity that a roof or floor closes. Today
    `cylinder` lumps these into `INSIDE`.
  - For the racetrack, D-shaped and cut cylinders, `INSIDE_CURVED`/`INSIDE_FLAT` and
    `OUTSIDE_CURVED`/`OUTSIDE_FLAT` *replace* `INSIDE`/`OUTSIDE`, so groups never overlap. DOLFINx
    facet tags hold one value per facet; a facet in two groups would break reading.
  - The racetrack's `*_FLAT1`/`*_FLAT2` and `*_CURVED1`/`*_CURVED2` merge into one group each.
  - (Amended while writing the plan: the earlier wording, "additional groups ... do not replace",
    would have put facets in two groups.)
- **Every boundary facet carries a marker.** Quirks found in the existing generators are fixed for both
  meshers, for example the lower-case `"y0"` (in `slab_in_bath`, which is now deprecated and is left as
  it is) or groups that vanish for some parameters. The builder lists every marker change.
- **LV markers stay as they are:** `ENDO`, `EPI`, `BASE`, `MYOCARDIUM`, `ENDORING`, `EPIRING`, `ENDOPT`,
  `EPIPT`, and the 2D `APEX`, plus any others the gmsh version writes, with the same ids. That keeps the
  gmsh default and the numpy version consistent. An LV quirk found during the work is fixed in both,
  and listed.
  - **One quirk is already known:** with the apex off the axis, gmsh leaves the open apex surface
    unmarked. Both meshers mark it `APEX` (dimension 2, id 9), and only when the apex is off the axis.

### gmsh as an optional extra

- `pip install cardiac-geometries-core[gmsh]`.
- `import cardiac_geometries_core` and the CLI work without gmsh.
- Every numpy path works without gmsh.
- A gmsh path (the LV default, `mesher="gmsh"` anywhere, `biv_ellipsoid`, `slab_in_bath`, any
  fallback cylinder) raises a clear `ImportError` naming the extra when gmsh is missing.
- **Release:** 2.0.0, with a release note covering the optional extra, the new slab and cylinder meshes,
  the marker changes, and the deprecation.
- cardiac-geometriesx will depend on `cardiac-geometries-core[gmsh]` (piece 1).

## Non-goals

- `biv_ellipsoid` in hexahedra. Two intersecting ellipsoids need the same junction treatment as the UKB
  BiV (piece 4). The split route in cardiac-geometriesx covers it. (Superseded by
  `2026-12-22-biv-surface-blocks-design.md`.)
- Any work on `slab_in_bath` beyond the deprecation.
- Switching the LV generators' default to numpy. That happens after the paper.
- Unstructured or hex-dominant meshing of arbitrary shapes.
- Anything in cardiac-geometriesx. That is piece 1, including adapting to the new cylinder markers and
  the `[gmsh]` extra.

## Anti-goals: these would count as failures even if the tests pass

- A hexahedral mesh that contains any non-hexahedral cell, such as a prism or a pyramid at the apex.
  DOLFINx cannot use mixed meshes.
- Marker names or ids that differ between cell types or meshers for one generator, or that depend on
  the parameters.
- A numpy path that imports gmsh, directly or through an import at module level.
- A change in the LV generators' default (gmsh tetrahedral) meshes.

## Constraints

- Python and dependencies: keep `requires-python` as it is (`>=3.8`). The numpy path needs only numpy.
- Tests run with and without gmsh installed. CI gets a job without gmsh.
- The `.msh` writer must produce files that gmsh's API (`gmsh.open`/`gmsh.merge`) and
  `dolfinx.io.gmsh`/`fenicsx_compat.model_to_mesh`, which is what cardiac-geometriesx uses, read
  correctly, physical groups included.
- Formatting and linting: the repo's pre-commit (ruff).

## Approaches considered

- **A. Rebuild each shape in gmsh's `geo` kernel from extrusions and revolutions with hexahedral layers,**
  plus a 5-block apex cap. Rejected:
  - The `geo` kernel cannot build patches that lie exactly on an ellipsoid, so the cap's nodes would
    have to be moved after meshing.
  - It keeps the meshes at the mercy of gmsh versions.
- **B. Build the solid in OCC, cut it into six-sided blocks with planes, and mesh each block as a
  transfinite hexahedral grid.** One technique for every shape, with exact surfaces. Rejected because
  Henrik has found OCC unavailable in some installs and unstable across gmsh upgrades.
- **C. Map numpy-built structured block layouts onto each shape, and write `.msh` ourselves (chosen).**
  - It is exact on the surfaces, order 2 is exact, and it has no gmsh dependency.
  - It is robust across versions.
  - Each shape needs its own mapping, but every shape in scope has an analytic description.
  - Henrik chose it and asked for gmsh to become optional. He then decided that numpy becomes the
    default for the cylinders and the slab, while the LV keeps gmsh as its default until after the
    paper. The gmsh slab and cylinders stay available through `mesher="gmsh"`.

## Decided

- **The block layouts:**
  - **Slab:** one block.
  - **Cylinders:** an annulus of 4 sectors, extruded along the axis. The elliptical, racetrack,
    D-shaped and cut cylinders map the angle onto their profile.
    - A closed floor or roof (`floor_thickness`/`roof_thickness` > 0) and the solid cylinder
      (`inner_radius=0` or `inner_height=0`) need a disc through the axis. That disc is an O-grid: a
      centre block plus 4 blocks around it, conforming with the annulus sectors, and stacked in z with
      the floor, cavity and roof layers.
    - This is the same component as the LV apex cap, so it is built once and used for both.
  - **LV ellipsoids:**
    - The wall is parameterised by (transmural depth, the long-axis angle μ, the circumferential angle θ),
      as in today's revolved section. μ is the angle of the existing `ellipsoid_point`, or the prolate
      spheroidal μ for the `prolate_*` variants.
    - Away from the apex, the wall is a structured grid in (depth, μ, θ).
    - The apex is closed by the O-grid cap: a central block over the apex plus 4 blocks around it.
      These meet the revolved part at a fixed μ, so no cell touches the long axis degenerately.
    - A mesh node lies at the apex on both the endocardium and the epicardium, for `ENDOPT` and `EPIPT`.
    - **An apex off the axis** (`mu_apex_*` ≠ −π) works as in the gmsh version: the shell stays open at
      the apex, so there is no cap. The wall is a structured grid in (depth, μ, θ) all the way, and
      `ENDOPT`/`EPIPT` are the rim nodes at θ = 0, as gmsh places them now.
    - If only one of the two apexes is on the axis, the numpy mesher raises `NotImplementedError`.
      The gmsh default still handles that case for tetrahedra.
    - **Flat base:** the base plane cuts each ellipsoid at a constant μ (different on endo and epi),
      so the base is a constant-μ grid line on each surface.
  - **`lv_ellipsoid_2D`:** the existing half-section, bounded by `APEX` (on the axis), `EPI`, `BASE` and
    `ENDO`. It is already a topological quadrilateral, so a single structured block meshes it with no
    cap.
- **Resolution:** the existing size parameters (`dx`, `psize`, `psize_ref`) set a target cell size, and
  the number of cells per block edge is derived from it. Each generator documents how.
- **Naming:**
  - `cell_type="hexahedron"` also selects quadrilaterals for `lv_ellipsoid_2D`, so callers have one
    switch. Its docstring says so, and an alias `"quadrilateral"` is accepted there.
  - Likewise, `"tetrahedron"` selects triangles in 2D.

## Tests

- **Every numpy mesh:** for each generator, cell type and mesher combination the table above allows,
  at `order=1` and `order=2`, at default parameters and at a few extremes the generator accepts
  (closed and solid cylinders, flat-base and off-axis LV apexes):
  - every cell has the requested type;
  - no cell is inverted (all corner Jacobians positive), with the minimum scaled Jacobian asserted
    above a threshold the builder sets per shape;
  - every boundary node lies on its analytic surface to round-off;
  - every boundary facet carries a marker, and the names and ids match the scheme above and the other
    cell type;
  - the mesh is conforming: every interior face is shared by exactly two cells.
- **numpy against gmsh, for every generator with both meshers:** with the same parameters, the two
  meshes have the same marker names and ids on the same boundaries. Their volumes and surface areas
  (per marker) agree within a tolerance that shrinks with mesh size. These tests are skipped without
  gmsh.
- **Round trip:** the written `.msh` reads back through gmsh and through `dolfinx.io.gmsh`, giving the
  same cells and physical groups. These tests are skipped when gmsh or DOLFINx is missing.
- **Without gmsh:** in a CI job without gmsh, the package and the CLI import, every numpy path runs, and
  a gmsh path raises the `ImportError` naming the extra.
- **The LV default is unchanged:** the existing LV tests pass unchanged. The slab and cylinder tests are
  updated for the new default and markers, and they also run with `mesher="gmsh"`.

## Left to the builder

- The module layout (for example, a `structured/` subpackage) and the names of the in-memory API and
  its return type.
- The `.msh` format version (4.1 or 2.2, ASCII or binary), subject to the round-trip tests.
- The tetrahedral split pattern (5 or 6 per hexahedron), subject to conformity.
- Exactly how the size parameters map to cell counts per block, the size of the apex cap (the μ where
  it meets the revolved wall), and the per-shape quality thresholds.
- How the cylinder profiles' angle is distributed along the profile (equal angle or equal arc length).
- The details of the CLI help text, the docs page and the release note.
