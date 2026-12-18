# Geometry Gallery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a "Geometry gallery" chapter to the jupyter-book docs. It has one page per geometry family, and each generator gets one row of linked, interactive pyvista views comparing cell types and backends.

**Architecture:** Each gallery page is a jupytext `.py` notebook executed at docs-build time. A small helper module next to the pages generates coarse meshes into a temp dir and reads them with meshio. It then builds one `pyvista.Plotter(shape=(1, n))` per generator, coloured by boundary-marker name, and shows it with the `"html"` jupyter backend, which gives a self-contained interactive vtk.js view in the built page.

**Tech Stack:** jupyter-book < 2 (myst-nb + jupytext), pyvista[jupyter] (trame HTML export), meshio, gmsh (from the docs container), numpy.

**Spec:** `docs/superpowers/specs/2026-12-18-geometry-gallery-design.md`

## Global Constraints

- Docs build command, same as CI: `jupyter-book build -W --keep-going .` must pass with no warnings.
- CI docs container: `ghcr.io/fenics/dolfinx/lab:stable`. gmsh (with OpenCASCADE) comes from the container. Do **not** add `gmsh` to the `docs` extra, because there is no pip wheel for aarch64 Linux.
- Pages: Slab, Cylinders, LV ellipsoids, 2D LV, BiV ellipsoid. `slab_in_bath` and order-2 meshes are not shown.
- 3D rows: `tetrahedron+gmsh`, `tetrahedron+numpy`, `hexahedron+numpy`. 2D row: `triangle+gmsh`, `triangle+numpy`, `quadrilateral+numpy`. The BiV row has only `tetrahedron+gmsh`.
- Each row with a hex/quad case carries the note: *"Hexahedra (quadrilaterals in 2D) need the numpy backend; `backend="gmsh"` with them is an error."*
- Colours are keyed by marker **name**, so the same name gets the same colour in every view of a row. Edges are shown.
- Each generator section has a one-sentence description, a Python call, and a `geo` command where one exists. `lv_ellipsoid_flat_base`, `prolate_lv_ellipsoid`, `prolate_lv_ellipsoid_flat_base` and `create_benchmark_geometry_land15` have no `geo` command, so they show "Python only".
- No new unit tests; the docs build is the check (user decision).
- Format Python with `ruff format`.
- **Never commit without asking the user first** (org rule). Each task ends with "ask to commit".

## Review Focus

- **Marker numbering differs between backends:** the gmsh and numpy meshes of one generator must still show the same colour for the same name. Check visually on the cylinder rows (OCC tagging).
- **gmsh/Netgen warnings and gmsh `Info` output leak into the rendered page:** expect clean output cells. Use `verbose=False`, and filter `RuntimeWarning` and `PyVistaDeprecationWarning` in the helper.
- **Page weight:** each built page under ~15 MB. Check `ls -la _build/html/gallery/` after the build and coarsen the meshes if a page is over.
- **No offscreen GL in the container:** the HTML export must still work (it worked locally without OSMesa). If it doesn't, install `libosmesa6` or use `xvfb` in `build_docs.yml` and in the local script.
- **Stale local cache:** `execute_notebooks: cache` does not re-run a page when generator code changes. Document `jupyter-book clean .` in CONTRIBUTING.md.

---

### Task 1: Gallery helper, docs dependencies, local build and the Slab page

This task proves the whole pipeline end to end on the simplest geometry.

**Files:**
- Create: `docs/gallery/gallery_helpers.py`
- Create: `docs/gallery/index.md` (chapter intro: what the rows show, the cell-type/backend table, the note on hex+gmsh, a link to each page)
- Create: `docs/gallery/slab.py`
- Create: `scripts/build_docs.sh`
- Modify: `_toc.yml`, `pyproject.toml` (`docs` extra), `CONTRIBUTING.md`, `.github/workflows/build_docs.yml` (only if the container needs extra system packages), `.gitignore` (add `_build/`, if it isn't already ignored)

**Interfaces:**
- Produces (in `docs/gallery/gallery_helpers.py`):
  - `CASES_3D: list[tuple[str, str]] = [("tetrahedron", "gmsh"), ("tetrahedron", "numpy"), ("hexahedron", "numpy")]`
  - `CASES_2D: list[tuple[str, str]] = [("triangle", "gmsh"), ("triangle", "numpy"), ("quadrilateral", "numpy")]`
  - `load_mesh(path: Path, tdim: int) -> tuple[pv.UnstructuredGrid, pv.UnstructuredGrid]`: returns `(cells, facets)`. `cells` holds the `tdim`-dimensional cells. `facets` holds the `tdim-1` cells, with a string cell array `"marker"` from `gmsh:physical` mapped through meshio's `field_data`, restricted to entries of dimension `tdim-1`.
  - `show_row(generator: Callable[..., Path], cases: list[tuple[str, str]], *, tdim: int = 3, **kwargs) -> None`: for each case, calls `generator(mesh_name=<tmpdir>/<case>.msh, cell_type=..., backend=..., verbose=False, **kwargs)`. It lays the cases out in a `Plotter(shape=(1, len(cases)), window_size=(300 * len(cases), 350))` with `link_views()` and gives each panel a title like `"tet · gmsh"`. It colours the facets by marker using one name→colour map built from the sorted union of names in the row, and shows a legend once. For `tdim=2` it draws the cells grey with edges and the facet lines coloured (`line_width≈4`). It displays the hex/quad note (Global Constraints) under the row when any case is hexahedron or quadrilateral. Passing `cases=[("tetrahedron", "gmsh")]` works, which the BiV page needs; in that case the helper doesn't pass `cell_type` or `backend` at all, because `biv_ellipsoid` accepts neither (pass them only when `len(cases) > 1`, or add a `pass_cell_args: bool = True` flag; your choice, and later tasks use whichever you pick).
  - At import, the helper sets `pv.set_jupyter_backend("html")` and `pv.OFF_SCREEN = True`, and filters the warnings listed under Review Focus.
- Page pattern (every later page follows it): a jupytext percent/light `.py` file. Each generator gets a markdown section (heading, one sentence, a ```python block with the call, a ```bash block with `geo <cmd> mesh.msh --cell-type hex`) followed by a code cell tagged `remove-input` that calls `show_row(...)` with coarse kwargs. A first `remove-cell` cell imports the helpers.

- [ ] **Step 1: Docs dependencies.** Set `docs = ["jupyter-book<2.0", "jupytext", "pyvista[jupyter]", "meshio"]` in `pyproject.toml`.
- [ ] **Step 2: Local build script.** `scripts/build_docs.sh` runs the CI build in the CI container:
  `docker run --rm -v "$PWD":/work -w /work ghcr.io/fenics/dolfinx/lab:stable bash -c 'python3 -m pip install ".[docs]" && jupyter-book build -W --keep-going .'`. It passes through any system-package install that CI needs, so the two stay identical. Make it executable. In CONTRIBUTING.md, add a "Building the docs" section: the script, the equivalent no-Docker command (a venv with system gmsh, `pip install -e ".[docs]"`, then the same `jupyter-book` command), and `jupyter-book clean .` for stale pages.
- [ ] **Step 3: Write `gallery_helpers.py`** to the interface above.
- [ ] **Step 4: Write `docs/gallery/index.md` and `docs/gallery/slab.py`.** The slab page uses `slab` with `lx=20, ly=7, lz=3, dx=2` (coarse); the `geo` command is `geo slab`. Register a "Geometry gallery" part in `_toc.yml` with `docs/gallery/index` and its sections `slab`, `cylinders`, `lv_ellipsoid`, `lv_ellipsoid_2d`, `biv_ellipsoid`. Add only the pages that exist so far, so `-W` passes.
- [ ] **Step 5: Build.** Run `scripts/build_docs.sh`, or the no-Docker command where Docker is missing (this dev container has no Docker; use a `--system-site-packages` venv so gmsh 4.14 is visible). Expected: the build succeeds with no warnings, and `_build/html/docs/gallery/slab.html` exists.
- [ ] **Step 6: Look at it.** Open the slab page in a browser and check: three panels, rotating one rotates all three, the legend shows X0–Z1, colours match across the panels, the hex+gmsh note is shown, and there's no stray stderr output. Check the page size against the limit in Review Focus.
- [ ] **Step 7: Format and ask to commit.** Run `ruff format docs/gallery`, then ask the user before committing.

### Task 2: Cylinders page

**Files:** Create `docs/gallery/cylinders.py`; modify `_toc.yml`.

**Interfaces:** Consumes `show_row` and `CASES_3D` from Task 1.

- [ ] **Step 1: Write the page** with five sections: `cylinder`, `cylinder_elliptical`, `cylinder_racetrack`, `cylinder_D_shaped`, `cylinder_cut`. The `geo` commands are `cylinder`, `cylinder-elliptical`, `cylinder-racetrack`, `cylinder-d-shaped`, `cylinder-cut`. Take the descriptions and the coarse-size argument from each function's docstring, and pick a coarse size so each row has at most about 10k cells.
- [ ] **Step 2: Add the page to `_toc.yml`, then build** (as in Task 1, Step 5). Expected: no warnings, and the colours match across backends in every row.
- [ ] **Step 3: Run `ruff format` and ask to commit.**

### Task 3: LV ellipsoids page

**Files:** Create `docs/gallery/lv_ellipsoid.py`; modify `_toc.yml`.

- [ ] **Step 1: Write the page** with five sections: `lv_ellipsoid`, `lv_ellipsoid_flat_base`, `prolate_lv_ellipsoid`, `prolate_lv_ellipsoid_flat_base`, `create_benchmark_geometry_land15`. Only `lv_ellipsoid` has a `geo` command (`geo lv-ellipsoid`); the others say "Python only". The Land 2015 section says it is the Land et al. (2015) benchmark preset of `lv_ellipsoid`. For coarseness, use `psize_ref=0.01` for `lv_ellipsoid` (checked: it loads with all 8 named markers in all three cases) and the matching size argument for the others.
- [ ] **Step 2: Add the page to `_toc.yml`, build, then run `ruff format` and ask to commit.**

### Task 4: 2D LV page

**Files:** Create `docs/gallery/lv_ellipsoid_2d.py`; modify `_toc.yml`.

- [ ] **Step 1: Write the page** with a single section: `lv_ellipsoid_2D` with `CASES_2D` and `tdim=2`. The `geo` command is `geo lv-ellipsoid-2d` (check its `--cell-type` choices with `geo lv-ellipsoid-2d --help` and show the right flag). Expected view: a grey surface with edges and coloured boundary lines.
- [ ] **Step 2: Add the page to `_toc.yml`, build, then run `ruff format` and ask to commit.**

### Task 5: BiV page

**Files:** Create `docs/gallery/biv_ellipsoid.py`; modify `_toc.yml`.

- [ ] **Step 1: Write the page** with a single section: `biv_ellipsoid`, with a single `tetrahedron+gmsh` view (see the Task 1 interface on not passing cell arguments). The `geo` command is `geo biv-ellipsoid`. Add one line saying the BiV has gmsh tetrahedra only. Use a coarse `char_length` (for example 0.6) and check that the markers are all present.
- [ ] **Step 2: Add the page to `_toc.yml`, then do a full clean build** with `jupyter-book clean . && scripts/build_docs.sh` (or the no-Docker equivalent). Expected: no warnings, all five pages present, each under ~15 MB.
- [ ] **Step 3: Run `ruff format` and ask to commit.**
