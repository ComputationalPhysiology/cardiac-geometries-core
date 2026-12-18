# Geometry gallery in the docs — design

Date: 2026-12-18

## Intent

The docs site today is only the README. Users have no way to *see* the geometries the package
makes before picking a generator. We want a gallery that shows every supported geometry as an
interactive 3D view (rotate/zoom/pan) and, for each one, how the cell types and backends compare:
tetrahedra vs hexahedra, gmsh vs numpy.

Who it is for: users choosing which generator (and which cell type/backend) fits their problem.

## Goals

- One gallery chapter in the jupyter-book docs, with **one page per section**:
  1. Slab — `slab`
  2. Cylinders — `cylinder`, `cylinder_elliptical`, `cylinder_racetrack`, `cylinder_D_shaped`,
     `cylinder_cut`
  3. LV ellipsoids — `lv_ellipsoid`, `lv_ellipsoid_flat_base`, `prolate_lv_ellipsoid`,
     `prolate_lv_ellipsoid_flat_base`, `create_benchmark_geometry_land15`
  4. 2D LV — `lv_ellipsoid_2D`
  5. BiV ellipsoid — `biv_ellipsoid`
- **One row per generator.** A row holds the valid cell-type/backend combinations side by side:
  - 3D generators: `tet + gmsh`, `tet + numpy`, `hex + numpy`.
    `hex + gmsh` is not supported (it raises by design in `utils.resolve_backend`); the row says so
    in a short note rather than showing an empty panel.
  - `lv_ellipsoid_2D`: `triangle + gmsh`, `triangle + numpy`, `quadrilateral + numpy`.
  - `biv_ellipsoid`: only `tet + gmsh` exists, so its row has a single view.
- Views in a row are **linked** (rotating one rotates the others) and each has a title naming its
  cell type and backend.
- Each view is **coloured by boundary marker** (the physical groups the mesh carries, e.g. ENDO,
  EPI, BASE; X0..Z1 for the slab), with a legend using the marker names, and shows mesh edges so
  the tet/hex difference is visible.
- Each generator section has a one-sentence description, the Python call, and the matching `geo`
  CLI command.
- Meshes are generated **during the docs build**, coarse, in a temporary directory, so the pages
  always match the current code and the build doubles as a smoke test of every generator.

## Non-goals

- `slab_in_bath` (deprecated) is not shown.
- Higher-order (order 2) variants are not shown.
- No parameter-explorer widgets; views are static meshes you can rotate, not live re-meshing.
- No change to the generators themselves.

## Anti-goals

- Pages so heavy they are slow to load: each pyvista HTML export inlines its own viewer (~1 MB
  per row before mesh data), which is why the gallery is split into one page per section and
  meshes are kept coarse.
- A gallery that silently drifts from the code (why we build at docs-build time, not commit
  pre-rendered files).
- Breaking the docs build in CI (`jupyter-book build -W --keep-going .` treats warnings as errors).

## Constraints

- Docs are jupyter-book < 2 (`_config.yml`, `_toc.yml`; `_toc.yml` currently only has
  `root: README`). `.py` files are already executed as notebooks via jupytext
  (`nb_custom_formats`), with `execute_notebooks: cache`.
- Docs CI (`.github/workflows/build_docs.yml`) runs in `ghcr.io/fenics/dolfinx/lab:stable` and
  installs `.[docs]`. The build needs gmsh (with OpenCASCADE — the BiV and cylinders use it),
  pyvista with HTML export (trame), meshio (or another way to read `.msh` with physical tags),
  and offscreen rendering (OSMesa or xvfb), which is not available by default.
- Interactive output: pyvista's HTML export of a `Plotter(shape=(1, n))` with `link_views()` was
  verified to work (pyvista 0.49; ~1.1 MB for a 3-panel row of a sphere). `Plotter.export_html`
  is deprecated in favour of `plotter.trame.export_html` / the `"html"` jupyter backend.

## Approaches considered

- **A. Build meshes and views during the docs build, one page per section (chosen).** Always in
  sync with the code, standard pyvista + jupyter-book route, exercises every generator. Costs a
  slower docs build and extra docs dependencies (gmsh, pyvista/trame, offscreen rendering).
- B. Pre-generate light mesh files offline, commit them, render with one shared viewer from a CDN.
  Lighter pages and fast build, but custom JavaScript and the views can go stale.
- C. Static screenshots with an interactive view on click. Fastest pages, least interactive, and
  still needs the same build setup as A.

Chosen by the user: A, one page per section.

## Decided

- Approach A; five pages as listed above, under a "Geometry gallery" chapter in `_toc.yml`.
- One row per generator, valid combinations only, with a note for `hex + gmsh`.
- Coloured by boundary marker, with edges shown.
- Coarse meshes, generated into a temporary directory at build time.

- A way to reproduce the CI docs build locally (same container, `jupyter-book build -W`),
  documented in CONTRIBUTING.md.
- No new unit tests; the docs build is the check.

## Calls made during review (not discussed with the user)

- `create_benchmark_geometry_land15` is kept although it is `lv_ellipsoid` with its defaults;
  its description says it is the Land et al. (2015) benchmark preset.
- Colours are assigned by marker *name*, so the same marker has the same colour across a row
  even if backends number them differently.
- `execute_notebooks: cache` is kept. CI builds from a fresh checkout, so the site stays in sync;
  locally, `jupyter-book clean .` may be needed to pick up generator changes (to be documented in
  CONTRIBUTING.md).

## Left to the builder

- Shared helper code (load a `.msh`, extract tagged boundary facets and names, build a linked row)
  — where it lives (e.g. a small module next to the pages) and its shape.
- Exact coarse resolution per generator, keeping each page reasonably light.
- How to get offscreen rendering and gmsh-with-OCC in the docs CI container (apt OSMesa / xvfb,
  pip gmsh), and the exact docs extra contents.
- Whether to embed via the `"html"` jupyter backend or `trame.export_html` + an HTML display, as
  long as the result is interactive on the built site and passes `-W`.
- Ignoring/cleaning any generated files so they are never committed.
