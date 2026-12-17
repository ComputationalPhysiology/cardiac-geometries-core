# Structured numpy meshes, hexahedral generators and optional gmsh: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a gmsh-free numpy mesher that builds structured hexahedral (and split tetrahedral) meshes for
the slab, the cylinders and the LV ellipsoids, make it the default for the slab and cylinders, unify and
fix the markers, and make gmsh an optional extra.

**Architecture:**
- A new subpackage `cardiac_geometries_core.structured` builds meshes from *blocks*: parametric maps of
  the unit square or cube onto the shape, each with a cell count per direction and a marker per face.
  It merges them into one conforming `Mesh` (points, cells, physical groups).
- `split.py` turns hexahedra into tetrahedra (and quadrilaterals into triangles).
- `msh.py` writes MSH 2.2 files without gmsh.
- Each public generator gains `cell_type` and `mesher` arguments and dispatches to numpy or to its
  existing gmsh code.

**Tech Stack:**
- Python ≥ 3.8 and numpy only for the numpy path.
- gmsh 4.15 as an optional extra.
- pytest.
- DOLFINx 0.12 for the round-trip tests only, skipped when it is missing.

**Spec:** `docs/superpowers/specs/2026-12-17-structured-hexahedral-generators-design.md`. Read it first;
this plan argues from it.

## Global Constraints

- **Python:** `requires-python = ">=3.8"` is unchanged. No new runtime dependency besides numpy; in
  particular no scipy.
- **No gmsh on the numpy path:** no module on it imports gmsh at module level. `import
  cardiac_geometries_core` and `import cardiac_geometries_core.cli` must succeed without gmsh.
- **The gmsh extra:** `pyproject.toml` moves `gmsh` from `dependencies` to
  `[project.optional-dependencies] gmsh = ["gmsh"]`, and `test` gains `gmsh`.
- **The missing-gmsh error:** a gmsh path without gmsh raises `ImportError` with exactly
  `"This needs gmsh. Install it with: pip install cardiac-geometries-core[gmsh]"`.
- **The LV default is unchanged:** for the same parameters, the LV generators' gmsh meshes stay the
  same (the existing tests are the check).
- **Physical groups never overlap within a dimension:** each facet carries exactly one tag.
- **Marker ids, exactly as listed** (dimension, id):
  - **Slab:** `X0` (2,1), `X1` (2,2), `Y0` (2,3), `Y1` (2,4), `Z0` (2,5), `Z1` (2,6), `Myocardium` (3,7).
  - **Cylinders:**

    | Name | (dim, id) |
    |---|---|
    | `INSIDE` | (2,1) |
    | `OUTSIDE` | (2,2) |
    | `TOP` | (2,3) |
    | `BOTTOM` | (2,4) |
    | `VOLUME` | (3,5) |
    | `INSIDE_TOP` | (2,6) |
    | `INSIDE_BOTTOM` | (2,7) |
    | `INSIDE_CURVED` | (2,8) |
    | `INSIDE_FLAT` | (2,9) |
    | `OUTSIDE_CURVED` | (2,10) |
    | `OUTSIDE_FLAT` | (2,11) |

    Profiles with flats use `*_CURVED`/`*_FLAT` instead of `INSIDE`/`OUTSIDE`.
  - **LV 3D:**

    | Name | (dim, id) |
    |---|---|
    | `ENDOPT` | (0,1) |
    | `EPIPT` | (0,2) |
    | `EPIRING` | (1,3) |
    | `ENDORING` | (1,4) |
    | `BASE` | (2,5) |
    | `ENDO` | (2,6) |
    | `EPI` | (2,7) |
    | `MYOCARDIUM` | (3,8) |
    | `APEX` | (2,9), only when the apex is off the axis |

  - **LV 2D:**

    | Name | (dim, id) |
    |---|---|
    | `ENDOPT` | (0,1) |
    | `EPIPT` | (0,2) |
    | `APEX` | (1,3) |
    | `MYOCARDIUM` | (2,4) |
    | `ENDO` | (1,5) |
    | `EPI` | (1,6) |
    | `BASE` | (1,7) |
    | `ENDORING` | (0,8) |
    | `EPIRING` | (0,9) |

- **Defaults:** `cell_type` defaults to `"tetrahedron"` everywhere. `mesher` defaults to `"numpy"` for the
  slab and cylinders, and to `"gmsh"` for the LV generators. `cell_type="hexahedron"` together with
  `mesher="gmsh"` raises `ValueError`.
- **The release:** 2.0.0. Do not bump the version in this branch: Henrik releases with bump-my-version.
  The release note text goes in the PR description.
- **Formatting:** ruff via pre-commit. Run `pre-commit run --all-files` before each commit.

## Review Focus

1. **Coarse sizes.** A size parameter larger than the wall thickness or the whole shape (e.g.
   `cylinder(char_length=100)`) must still give a valid mesh with at least the minimum cell counts
   (Task 3's `cells_along`). It must not give zero cells or a crash. Tests in Tasks 5, 6 and 8.
2. **Nearly degenerate shapes:**
   - a flat distance close to the radius (tiny curved parts);
   - a floor thickness of 1e-3 × height;
   - an apex μ a hair off −π.

   Each must give a valid mesh or a clear `ValueError` naming the parameter, never inverted cells.
   Tests in Tasks 6, 7 and 8.
3. **Second-order tetrahedra on curved shapes.** Every node of a `tetrahedron`, `order=2` mesh must lie
   on the analytic surface it belongs to, not just the corners. Test in Task 4 (generic) and Task 8
   (LV).
4. **Bad argument values.** An unknown `cell_type` or `mesher` string, or `cell_type="quadrilateral"`
   on a 3D generator, raises `ValueError` listing the allowed values. Test in Task 5.
5. **`mesh_name=""` with numpy.** It writes to the same kind of temporary path as the gmsh path
   (`utils.handle_mesh_name`), and the file is closed and readable. Test in Task 5.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/cardiac_geometries_core/structured/__init__.py` | Public API: `Mesh`, `PhysicalGroup`, `write_msh`, and the shape functions `slab`, `cylinder`, `cylinder_elliptical`, `cylinder_racetrack`, `cylinder_D_shaped`, `cylinder_cut`, `lv_ellipsoid`, `lv_ellipsoid_2D` |
| `structured/mesh.py` | `Mesh` and `PhysicalGroup` dataclasses, and the gmsh node orderings of higher-order cells |
| `structured/msh.py` | `write_msh` (MSH 2.2 ASCII) |
| `structured/blocks.py` | `Block`, `cells_along`, `assemble`: block grids to a conforming `Mesh` |
| `structured/split.py` | `to_simplices`: hexahedra to tetrahedra, quadrilaterals to triangles, groups included |
| `structured/quality.py` | `scaled_jacobians`, `check_conforming`, `boundary_facets` (used by tests, and by `assemble` as a self-check) |
| `structured/ogrid.py` | The O-grid disc (centre block + 4 ring blocks) mapped onto a closed profile, shared by the cylinders and the LV apex cap |
| `structured/profiles.py` | Closed 2D profiles as segment sequences (circle, ellipse, racetrack, D, cut with fillets) with flat/curved labels |
| `structured/slab.py`, `structured/cylinder.py`, `structured/lv.py`, `structured/lv2d.py` | The block layouts per shape |
| `src/cardiac_geometries_core/utils.py` | Lazy gmsh import (`require_gmsh`), `resolve_mesher` |
| `slab.py`, `cylinder.py`, `lv_ellipsoid.py` | New keyword arguments, dispatch, unified gmsh markers, the `slab_in_bath` deprecation |
| `cli.py` | `--cell-type`, `--mesher` |
| `biv_ellipsoid.py` | Lazy gmsh import only |
| `pyproject.toml`, `.github/workflows/main.yml` | The gmsh extra, and a CI job without gmsh |
| `plugins/cardiac-geometries-core/skills/cardiac-geometries-core-meshing/*.md` | The agent skill's marker tables and options (checked by `tests/test_agent_skill.py`) |
| `tests/structured/test_*.py` | New tests, one file per module above |

---

### Task 1: gmsh becomes optional

**Files:**
- Modify: `pyproject.toml`
- Modify: `src/cardiac_geometries_core/utils.py`, `slab.py`, `cylinder.py`, `lv_ellipsoid.py`,
  `biv_ellipsoid.py`, `cli.py`
- Modify: `tests/test_gmsh.py`, `tests/test_robustness.py`, `tests/test_cli.py`, `tests/test_agent_skill.py`
- Modify: `.github/workflows/main.yml`
- Create: `tests/test_optional_gmsh.py`

**Interfaces:**
- Produces: `utils.require_gmsh() -> types.ModuleType`. It returns the `gmsh` module or raises the exact
  `ImportError` from Global Constraints. `utils.gmsh_session` calls it on entry. Every gmsh-using
  function gets gmsh through it, not through a module-level import.

- [ ] **Step 1: Write the failing tests** in `tests/test_optional_gmsh.py`. Each runs a fresh interpreter
  with gmsh blocked: `subprocess.run([sys.executable, "-c", CODE])`, where `CODE` starts with
  `import sys; sys.modules["gmsh"] = None`.
  - `test_import_without_gmsh`: `import cardiac_geometries_core, cardiac_geometries_core.cli` exits 0.
  - `test_gmsh_path_without_gmsh_raises`: calling `cardiac_geometries_core.biv_ellipsoid("x.msh")` raises
    `ImportError` whose message contains `pip install cardiac-geometries-core[gmsh]`. Assert on the
    subprocess stderr.
  - `test_cli_help_without_gmsh`: `python -m cardiac_geometries_core --help` exits 0.

- [ ] **Step 2: Run them, and check they fail.**
  Run `python3 -m pytest tests/test_optional_gmsh.py -v`. Expected: FAIL, with `ImportError`
  (`import of gmsh halted`) at package import.

- [ ] **Step 3: Implement the lazy imports.**
  - Remove every module-level `import gmsh` in `src/`.
  - Add `require_gmsh()` to `utils.py`. Inside functions, use `gmsh = utils.require_gmsh()`.
  - `utils.gmsh_session`'s wrapper calls `require_gmsh()` first. Its helpers take `gmsh` from it.
  - `pyproject.toml`: add the `gmsh` extra and add `gmsh` to `test`, as in Global Constraints.

- [ ] **Step 4: Make the gmsh-only test modules skip without gmsh.**
  - In `test_gmsh.py`, `test_robustness.py` and `test_agent_skill.py`, replace `import gmsh` with
    `gmsh = pytest.importorskip("gmsh")` at the top.
  - In `test_cli.py`, the same for its gmsh-only cases.

- [ ] **Step 5: Run the whole suite, with gmsh and without it.**
  - With gmsh: `python3 -m pytest`. Expected: everything that passed before still passes.
  - Without gmsh: `python3 -m venv /tmp/nogmsh && /tmp/nogmsh/bin/pip install -e ".[dev]" pytest pytest-cov
    && /tmp/nogmsh/bin/python -m pytest`. Expected: the gmsh tests are skipped and the rest pass.

- [ ] **Step 6: Add a CI job without gmsh.**
  - Add a second job, `no-gmsh`, to `.github/workflows/main.yml`. It runs on `python:3.12-slim`, does
    `pip install -e . pytest pytest-cov`, then `python -m pytest`.
  - Run the existing job with `pip install -e ".[test]"`, which now includes gmsh.

- [ ] **Step 7: Commit.** Message: `make gmsh an optional extra`.

### Task 2: Mesh container and MSH writer

**Files:**
- Create: `structured/__init__.py`, `structured/mesh.py`, `structured/msh.py`
- Test: `tests/structured/test_msh.py`

**Interfaces:**
- Produces:
  ```python
  CellType = Literal["hexahedron", "quadrilateral", "tetrahedron", "triangle"]

  @dataclass(frozen=True)
  class PhysicalGroup:
      name: str
      dim: int                 # 0 points, 1 lines, 2 surfaces, 3 volumes
      tag: int
      entities: np.ndarray     # (k, nodes per entity) int64, gmsh node order; dim 0: (k, 1)

  @dataclass(frozen=True)
  class Mesh:
      points: np.ndarray       # (n, 3) float64
      cells: np.ndarray        # (m, nodes per cell) int64, gmsh node order
      cell_type: CellType
      order: int               # 1 or 2
      groups: tuple[PhysicalGroup, ...]   # one group of dim == tdim covers all cells
      @property
      def tdim(self) -> int: ...
      def group(self, name: str) -> PhysicalGroup: ...   # KeyError lists the names

  def write_msh(mesh: Mesh, path: str | Path) -> Path
  ```
- **The entity types of each group follow from `dim`, `cell_type` and `order`:**
  - **Facets:** quadrilaterals of hexahedra, triangles of tetrahedra, lines in 2D.
  - **Ridges:** lines.
  - **Points:** points.
- **The gmsh element type numbers:**

  | Entity | `order=1` | `order=2` |
  |---|---|---|
  | point | 15 | 15 |
  | line | 1 | 8 |
  | triangle | 2 | 9 |
  | quadrilateral | 3 | 10 |
  | tetrahedron | 4 | 11 |
  | hexahedron | 5 | 12 |

  Type 12 is the 27-node hexahedron.

- [ ] **Step 1: Write the failing tests** in `tests/structured/test_msh.py`, on a hand-built mesh of two
  unit hexahedra side by side (12 nodes), with groups `X0` (2,1) on its x=0 face and `VOLUME` (3,5).
  - `test_write_msh_reads_in_gmsh`:
    - Run it only with gmsh (`pytest.importorskip`).
    - After `gmsh.open`, `gmsh.model.getPhysicalGroups()` equals `[(2, 1), (3, 5)]`, and the names are
      `"X0"` and `"VOLUME"`.
    - It has 2 hexahedra (type 5) and 1 quadrilateral.
  - `test_write_msh_reads_in_dolfinx`:
    - Run it only with DOLFINx (`pytest.importorskip`).
    - Read it through `dolfinx.io.gmsh.read_from_msh`, and assert:
      - `mesh.topology.cell_name() == "hexahedron"`;
      - the assembled volume `∫1 dx` equals 2.0 within 1e-12;
      - `facet_tags.find(1)` has 1 entry.
  - `test_write_msh_second_order_volume`: the same two cells at `order=2` (27 nodes each, gmsh order),
    with the middle nodes pushed outward on the x=0 face by a known bump. Read in DOLFINx, the volume
    equals the analytic value within 1e-10. This catches node-ordering mistakes.

- [ ] **Step 2: Run them, and check they fail.** Run `python3 -m pytest tests/structured/test_msh.py -v`.
  Expected: FAIL, because `cardiac_geometries_core.structured` does not exist.

- [ ] **Step 3: Implement `mesh.py` and `msh.py`.**
  - Write MSH 2.2 ASCII: `$MeshFormat 2.2 0 8`, `$PhysicalNames`, `$Nodes`, `$Elements`.
  - Each element's two tags are (physical tag, elementary tag = physical tag).
  - Lower-dimensional groups come first, then the cells.
  - Node ids are 1-based.
  - Empty groups are not written.

- [ ] **Step 4: Run the tests, and check they pass.** Expected: PASS, or SKIP where gmsh or DOLFINx is
  missing.

- [ ] **Step 5: Commit.** Message: `structured: Mesh container and MSH 2.2 writer`.

### Task 3: Block assembly and quality checks

**Files:**
- Create: `structured/blocks.py`, `structured/quality.py`
- Test: `tests/structured/test_blocks.py`

**Interfaces:**
- Consumes: `Mesh` and `PhysicalGroup` (Task 2).
- Produces:
  ```python
  @dataclass(frozen=True)
  class Block:
      map: Callable[..., np.ndarray]   # tdim arrays of parameters in [0, 1] -> (..., 3) points
      n: tuple[int, ...]               # cells per parameter direction, len == tdim
      faces: Mapping[str, str]         # "u0","u1","v0","v1"[,"w0","w1"] -> marker name

  def cells_along(length: float, size: float, minimum: int = 1, even: bool = False) -> int
      # max(minimum, ceil(length / size)), rounded up to even if asked

  def assemble(
      blocks: Sequence[Block],
      order: int,
      markers: Mapping[str, tuple[int, int]],            # name -> (dim, tag)
      ridges: Mapping[str, tuple[str, str]] = {},        # name -> the two facet markers it lies between
      peaks: Mapping[str, Sequence[float]] = {},         # name -> exact coordinates of a node
  ) -> Mesh   # hexahedra (tdim 3) or quadrilaterals (tdim 2)

  def scaled_jacobians(mesh: Mesh) -> np.ndarray   # (m,) minimum over corners; tets/tris: normalised
  def boundary_facets(mesh: Mesh) -> np.ndarray     # facets of exactly one cell, as sorted corner tuples
  def check_conforming(mesh: Mesh) -> None          # raises ValueError naming the first violation
  ```
- **Rules for `assemble`:**
  - Every parameter grid is evaluated at `order * n` points per direction, so order-2 nodes come from the
    map, not from interpolation.
  - Nodes are merged when they are closer than `1e-9` × the bounding-box diagonal. Merging is
    deterministic and numpy-only.
  - Facet groups come from the block faces listed in `faces`. A block face not listed is interior and
    must coincide with another block's face. `check_conforming` checks this.
  - `ridges` are the edges (in 2D, the nodes) shared by facets of the two named markers.
  - Each `peaks` entry is the single node at the given coordinates. It is an error if there is none.
  - The cell orientation is made positive (corner Jacobian > 0) by flipping the local w (2D: v)
    direction of a block whose map is left-handed.
  - `assemble` calls `check_conforming` before returning.

- [ ] **Step 1: Write the failing tests** in `tests/structured/test_blocks.py`.
  - `test_two_blocks_share_a_face`:
    - Two unit-cube blocks at x∈[0,1] and x∈[1,2], each with n=(2,2,2), `faces={"u0": "X0"}` on the
      first block.
    - Assert 16 cells and 45 nodes (5×3×3), that `check_conforming` passes, and that `X0` has 4
      entities.
  - `test_left_handed_map_is_flipped`: a block whose map mirrors z. Assert
    `scaled_jacobians(mesh).min() > 0`.
  - `test_order2_nodes_come_from_the_map`:
    - A block mapping the unit square onto a quarter annulus (r 1→2).
    - With `order=2`, every node whose parameter `u == 0` satisfies `|x| == 1` to 1e-14.
  - `test_ridges_and_peaks`:
    - The two-block cube with markers `X0` on the u0 face and `Y0` on the v0 face of the first block.
    - The ridge `("X0", "Y0")` has 2 line entities.
    - A peak at `(0, 0, 0)` is one node, and a peak at `(0.3, 0.3, 0.3)` raises `ValueError`.
  - `test_cells_along`: `cells_along(10, 3) == 4`, `cells_along(10, 300) == 1`,
    `cells_along(10, 3, even=True) == 4`, `cells_along(10, 4, even=True) == 4`, and
    `cells_along(1, 1, minimum=2) == 2`.

- [ ] **Step 2: Run them, and check they fail.** Expected: `ImportError`.

- [ ] **Step 3: Implement `blocks.py` and `quality.py`.**
  - Build the gmsh corner and higher-order node order from the `(order*n+1)`-sized parameter grid using
    index tables defined once in `mesh.py`. These are the tables Task 2's writer test already checks.
  - Scaled Jacobian at a corner = det(e1, e2, e3) / (|e1||e2||e3|), with e_i the edges to the three
    neighbouring corners. For tetrahedra, normalise so the regular tetrahedron gives 1.

- [ ] **Step 4: Run the tests, and check they pass.**

- [ ] **Step 5: Commit.** Message: `structured: block assembly and quality checks`.

### Task 4: Hexahedra to tetrahedra

**Files:**
- Create: `structured/split.py`
- Test: `tests/structured/test_split.py`

**Interfaces:**
- Consumes: `Mesh`, `assemble`, `check_conforming`, `scaled_jacobians`.
- Produces: `to_simplices(mesh: Mesh) -> Mesh`:
  - hexahedra become tetrahedra, and quadrilaterals become triangles;
  - facet groups are split consistently with the cells;
  - ridges and peaks are kept;
  - order 2 is kept.

- **Algorithm (the tests do not settle it):**
  - **Face diagonals:** split every quadrilateral (a cell face, or a 2D cell) along the diagonal through
    its smallest global node index. Neighbouring cells and the boundary facets then agree.
  - **Tetrahedra per hexahedron:** with those face diagonals, split each hexahedron into 5 or 6
    tetrahedra, using the table of Dompierre, Labbé, Vallet and Camarero (1999), "How to subdivide
    pyramids, prisms and hexahedra into tetrahedra" (8th International Meshing Roundtable).
  - **Configurations that need a Steiner point:** add the cell's centre node, which is order-2 node 26 of
    the hexahedron. At order 1, add the point the block map gives at the cell's parameter centre. So
    `assemble` must keep the cell-centre parameter values, or `to_simplices` must take the blocks;
    choose one and document it.
  - **Order 2:** every edge of a tetrahedron is a hexahedron edge, a face diagonal or a body diagonal.
    Its midpoint is therefore the hexahedron's edge, face-centre or body-centre node (all present in the
    27-node hexahedron), so no new mapped points are needed. Edges to a Steiner point are the exception:
    their midpoints are evaluated with the block map.

- [ ] **Step 1: Write the failing tests** in `tests/structured/test_split.py`.
  - `test_split_is_conforming_and_valid`:
    - For a 3×3×3-block (27 blocks) unit cube, with n=(2,2,2) each and node numbering shuffled at random
      (`numpy.random.default_rng(0).permutation`, applied before splitting):
      - `check_conforming` passes;
      - every scaled Jacobian is > 0;
      - the total volume is 1 to 1e-12.
  - `test_split_keeps_groups`: the `X0` facets of the two-block cube become twice as many triangles.
    Their total area is unchanged to 1e-12.
  - `test_split_order2_nodes_on_surface`: the quarter-annulus block from Task 3, extruded in z (a 3D
    block), at `order=2`. After `to_simplices`, every node of every facet in the inner-wall group has
    radius 1 to 1e-14. (This is Review Focus 3.)
  - `test_split_quadrilaterals`: a 2D block at `order=1` and `order=2`. Each quadrilateral becomes 2
    triangles, and `check_conforming` passes.

- [ ] **Step 2: Run them, and check they fail.**
- [ ] **Step 3: Implement `to_simplices`.**
- [ ] **Step 4: Run the tests, and check they pass.**
- [ ] **Step 5: Commit.** Message: `structured: split hexahedra into tetrahedra`.

### Task 5: The numpy slab, and the dispatch pattern

**Files:**
- Create: `structured/slab.py`
- Modify: `slab.py`, `cli.py`, `utils.py`, `structured/__init__.py`
- Test: `tests/structured/test_slab.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `assemble`, `cells_along`, `to_simplices`, `write_msh`, `require_gmsh`.
- Produces:
  - `utils.resolve_mesher(cell_type: str, mesher: str | None, default: str, tdim: int) -> tuple[CellType, str]`:
    - It accepts `"tetrahedron"` and `"hexahedron"`. In 2D it also accepts `"triangle"` and
      `"quadrilateral"`, mapping 3D names to their 2D counterparts.
    - It raises `ValueError` listing the allowed values on anything else, and on hexahedra with gmsh.
    - It returns the 2D/3D cell type and `"numpy"` or `"gmsh"`.
  - `structured.slab(lx=20.0, ly=7.0, lz=3.0, dx=1.0, cell_type="tetrahedron", order=1) -> Mesh`.
  - `cardiac_geometries_core.slab(..., order=1, cell_type: str = "tetrahedron", mesher: str | None = None)`.
    The new keyword arguments are appended after `order`. The default mesher is `"numpy"`.
  - CLI: `geo slab --cell-type [tetrahedron|hexahedron] --mesher [numpy|gmsh]`. Every CLI command that
    gets them later uses the same two options and help text.
  - **The dispatch pattern every later generator copies:**
    - resolve with `resolve_mesher`;
    - numpy: build the `Mesh`, then `write_msh(mesh, utils.handle_mesh_name(mesh_name))`, and return
      the `Path`;
    - gmsh: the existing body, with markers as in Global Constraints.

- [ ] **Step 1: Write the failing tests** in `tests/structured/test_slab.py`.
  - `test_slab_numpy`:
    - Parametrize over `cell_type` ∈ {tetrahedron, hexahedron} and `order` ∈ {1, 2}.
    - Assert `check_conforming`, and `scaled_jacobians(...).min() > 0.99` for hexahedra and `> 0.4` for
      tetrahedra.
    - The marker names and tags equal the slab list in Global Constraints.
    - Every boundary facet is in a group: the union of the facet groups equals `boundary_facets`.
    - Each face group's nodes lie on its plane to 1e-14.
  - `test_slab_matches_gmsh`:
    - Run it only with gmsh.
    - Compare `slab(mesher="gmsh")` read back with gmsh against the numpy file.
    - The physical groups (dim, tag, name) are identical.
    - The total area per facet group and the volume agree to 1e-10. The slab is flat, so they are exact.
  - `test_slab_coarse`: `slab(dx=100)` gives 1 hexahedron with `cell_type="hexahedron"`. (Review Focus 1.)
  - `test_bad_arguments`: `slab(cell_type="prism")`, `slab(mesher="netgen")`,
    `slab(cell_type="hexahedron", mesher="gmsh")` and `slab(cell_type="quadrilateral")` each raise
    `ValueError`, and the message names the allowed values. (Review Focus 4.)
  - `test_slab_temporary_name`: `slab()` with `mesh_name=""` returns an existing `.msh` path that
    `write_msh`'s file reads back. (Review Focus 5.)
  - In `tests/test_cli.py`, `test_slab_cli_options`: `geo slab out.msh --cell-type hexahedron` exits 0.
    The file has only hexahedra (check by parsing `$Elements`, so it works without gmsh).

- [ ] **Step 2: Run them, and check they fail.**
- [ ] **Step 3: Implement `structured/slab.py` (one block, n from `cells_along(l, dx)` per direction), `resolve_mesher`, and the dispatch in `slab.py` and `cli.py`.**
- [ ] **Step 4: Run `tests/structured/test_slab.py`, `tests/test_cli.py` and `tests/test_gmsh.py`, and check they pass.**
- [ ] **Step 5: Commit.** Message: `slab: numpy mesher (default) and hexahedra`.

### Task 6: O-grid disc, plain and elliptical cylinders, unified cylinder markers

**Files:**
- Create: `structured/ogrid.py`, `structured/profiles.py`, `structured/cylinder.py`
- Modify: `cylinder.py` (`cylinder`, `cylinder_elliptical`), `cli.py`, `structured/__init__.py`
- Test: `tests/structured/test_cylinder.py`

**Interfaces:**
- Consumes: Task 3, Task 4, Task 5's dispatch pattern.
- Produces:
  ```python
  class Profile:   # a closed curve in the xy-plane, counter-clockwise, as segments
      segments: tuple[Segment, ...]            # each: kind "arc" | "line", label "CURVED" | "FLAT",
                                               # point(t: np.ndarray) -> (k, 2) for t in [0, 1], length
  def circle(r: float) -> Profile
  def ellipse(rx: float, ry: float) -> Profile   # 4 quarter segments
  def ogrid_blocks(outer: Profile, n_quarter: int, n_radial: int, map3d, faces) -> list[Block]
      # centre square + 4 ring blocks of the disc bounded by `outer`;
      # map3d(x, y, s) lifts a disc point (and the third parameter s) into 3D
  ```
- **Each profile has 4 quarters:** the profile is cut into 4 arcs at fixed parameters, and an O-grid
  ring block spans one quarter. Inner and outer profiles always have the same segment structure, so
  their segments correspond one to one.
- `structured.cylinder(inner_radius=10.0, outer_radius=15.0, height=40.0, floor_thickness=0.0,
  roof_thickness=0.0, char_length=5.0, cell_type="tetrahedron", order=1) -> Mesh`.
- `structured.cylinder_elliptical(...)` uses the same parameters as the gmsh function, minus
  `mesh_name`/`verbose`, plus `cell_type` and `order`.
- **The z layout follows the gmsh code:**
  - the cavity spans `[floor_thickness, height − roof_thickness]`;
  - a floor or roof layer is an O-grid disc of the *inner* profile plus the annulus out to the outer
    profile, so it conforms with the wall above and below;
  - `inner_radius == 0`, or no cavity height, gives a solid cylinder: an O-grid disc of the *outer*
    profile, extruded.
- **The gmsh `cylinder` and `cylinder_elliptical`** write the unified markers:
  - the cavity's floor and roof faces become `INSIDE_BOTTOM`/`INSIDE_TOP`;
  - all ids are fixed, as listed.

- [ ] **Step 1: Write the failing tests** in `tests/structured/test_cylinder.py`.
  - Parametrize over:
    - **Shapes:**
      - the defaults;
      - closed (`floor_thickness=3, roof_thickness=3`);
      - floor only;
      - solid (`inner_radius=0`);
      - `cylinder_elliptical` with defaults and with `outer_radius_y=25`.
    - **Cell types:** both. **Orders:** 1 and 2.
  - `test_cylinder_numpy`:
    - `check_conforming`, and `scaled_jacobians(...).min() > 0.3`.
    - The markers are a subset of the cylinder table with exactly those ids. `INSIDE_TOP`/`INSIDE_BOTTOM`
      are present exactly when the roof or floor closes the cavity.
    - Every boundary facet is in exactly one group.
    - Every node of `INSIDE`/`OUTSIDE` lies on its circle or ellipse to 1e-12 (relative). Every node of
      `TOP`/`BOTTOM`/`INSIDE_*` lies on its plane.
  - `test_cylinder_matches_gmsh`:
    - Run it only with gmsh.
    - The same (dim, tag, name) groups.
    - The volume and the area per group agree to 2% at the default size, and the gap shrinks when
      `char_length` halves.
  - `test_cylinder_thin_floor`: `floor_thickness=0.04` (1e-3 × height) gives a valid mesh with min
    scaled Jacobian > 0. (Review Focus 2.)
  - `test_cylinder_coarse`: `char_length=100` gives a valid mesh. (Review Focus 1.)

- [ ] **Step 2: Run them, and check they fail.**
- [ ] **Step 3: Implement `profiles.circle/ellipse`, `ogrid_blocks`, `structured/cylinder.py`, the dispatch and the unified gmsh markers.**
  - **The O-grid map:** the centre block is the square with corners at 0.5 × the profile's quarter
    points.
  - **Ring blocks:** blend linearly from the square's edge to the profile segment, with the same
    parameter t along both.
  - **Annulus:** blend linearly between the inner and outer profile at the same segment parameter.
  - **Ellipse angle:** distribute it by equal angle in the ellipse's parametric angle.
- [ ] **Step 4: Run the tests and `tests/test_gmsh.py`, and check they pass.**
- [ ] **Step 5: Commit.** Message: `cylinders: numpy mesher (default), hexahedra, unified markers`.

### Task 7: Racetrack, D-shaped and cut cylinders

**Files:**
- Modify: `structured/profiles.py`, `structured/cylinder.py`, `cylinder.py` (`cylinder_racetrack`,
  `cylinder_D_shaped`, `cylinder_cut`), `cli.py`, `structured/__init__.py`
- Test: `tests/structured/test_cylinder_profiles.py`

**Interfaces:**
- Consumes: Task 6's `Profile`, `ogrid_blocks` and the annulus.
- Produces:
  - `profiles.racetrack(radius, flat_distance)`, `profiles.d_shaped(radius, flat_distance)` and
    `profiles.cut(radius, flat_distance, mode, fillet_radius)`. The inner and outer profiles of one
    cylinder must have the same segment sequence; raise `ValueError` if they would not (for example, a
    fillet on only one).
  - The numpy versions in `structured/` take the gmsh functions' parameters, minus `mesh_name`/`verbose`,
    plus `cell_type` and `order`.
  - The gmsh versions write `INSIDE_CURVED`/`INSIDE_FLAT`/`OUTSIDE_CURVED`/`OUTSIDE_FLAT` (merged FLAT1/2
    and CURVED1/2), `TOP`, `BOTTOM`, `INSIDE_TOP`/`INSIDE_BOTTOM` and `VOLUME`, with the fixed ids.
  - **Fallback:** a generator whose numpy version cannot pass Step 1's tests over its accepted
    parameters keeps `mesher` defaulting to `"gmsh"` and raises `NotImplementedError` for hexahedra.
    Report it in the PR description.

- [ ] **Step 1: Write the failing tests** in `tests/structured/test_cylinder_profiles.py`.
  - For each of the three generators, at their defaults, closed (where accepted), with a flat distance
    at 0.98 × the radius (tiny curved parts, Review Focus 2) and, for `cylinder_cut`, with
    `fillet_radius=1.0`:
    - the same checks as `test_cylinder_numpy`;
    - `*_FLAT` nodes lie on their lines and `*_CURVED` nodes on their circles, to 1e-12 relative;
    - no group named `INSIDE` or `OUTSIDE` exists;
    - a gmsh comparison test like Task 6's.
- [ ] **Step 2: Run them, and check they fail.**
- [ ] **Step 3: Implement the profiles, the numpy generators, the dispatch and the gmsh marker changes.**
  - **Breakpoints:** place the 4 quarter breakpoints so that every flat/curved junction is a
    breakpoint or a grid node. That way each facet is entirely flat or entirely curved.
- [ ] **Step 4: Run the tests, and check they pass, or apply the fallback and test that.**
- [ ] **Step 5: Commit.** Message: `profile cylinders: numpy mesher and unified markers`.

### Task 8: The LV ellipsoid in numpy, and the APEX marker

**Files:**
- Create: `structured/lv.py`
- Modify: `lv_ellipsoid.py` (`lv_ellipsoid` and the four wrappers forward `cell_type`/`mesher`; the gmsh
  body marks the open apex surface), `cli.py` (`geo lv-ellipsoid`), `structured/__init__.py`
- Test: `tests/structured/test_lv.py`

**Interfaces:**
- Consumes: Tasks 3, 4 and 6 (`ogrid_blocks` with `circle(1.0)` as the unit disc).
- Produces:
  - `structured.lv_ellipsoid(r_short_endo=0.025, r_short_epi=0.035, r_long_endo=0.09,
    r_long_epi=0.097, psize_ref=0.005, mu_apex_endo=-math.pi, mu_base_endo=-math.acos(5 / 17),
    mu_apex_epi=-math.pi, mu_base_epi=-math.acos(5 / 20), cell_type="tetrahedron", order=1) -> Mesh`.
  - `lv_ellipsoid(..., order=1, cell_type="tetrahedron", mesher=None)`, with the default mesher
    `"gmsh"`. The wrappers `lv_ellipsoid_flat_base`, `prolate_lv_ellipsoid`,
    `prolate_lv_ellipsoid_flat_base` and `create_benchmark_geometry_land15` gain the same two keyword
    arguments and pass them through.
- **The point formula is the existing `ellipsoid_point`:**
  - `x = r_long·cos μ`;
  - `y = r_short·sin μ·cos θ`;
  - `z = r_short·sin μ·sin θ`.

  It holds on each surface, and a node at transmural depth d ∈ [0, 1] is the linear blend of the endo
  and epi points at the same (normalised μ, θ). Note that the flat-base wrappers pass `mu_apex = 0`
  (apex at +x) while `lv_ellipsoid` defaults to `−π` (apex at −x). Handle both.
- **The apex is on the axis when `sin(mu_apex) == 0`** (to 1e-12), separately for endo and epi.
  - **Both on the axis:** the wall runs from a cap parameter `μ_cap` to the base, as a grid in
    (d, μ, θ) with θ in 4 quarters. The cap is `ogrid_blocks` of the unit disc, lifted by:
    - ρ = |(p, q)|, mapped to μ = μ_apex + ρ·(μ_cap − μ_apex) per surface;
    - θ = atan2(q, p);
    - extruded through the wall in d.
  - **The cap's cell counts:** `n_quarter` is even, so the disc centre is a node: that node is `ENDOPT`
    on endo and `EPIPT` on epi, given as `peaks` at the exact apex points.
  - **Choose `μ_cap`** so that the cap's ring blocks are about as wide as one wall cell, and document the
    rule.
  - **Neither on the axis:** no cap. The wall grid runs from μ_apex to the base, the open apex surface is
    `APEX` (2,9), and `ENDOPT`/`EPIPT` are the rim nodes at θ = 0, matching gmsh.
  - **Only one on the axis:** `NotImplementedError`, whose message says that `mesher="gmsh"` handles
    it.
  - **Rings:** `ENDORING` = ridge(`ENDO`, `BASE`), and `EPIRING` = ridge(`EPI`, `BASE`).
  - **Resolution:** with `cells_along` and `psize_ref`, `n_quarter` follows from the quarter
    circumference of the epi base circle, `n_μ` from the endo meridian length between `μ_cap` and the
    base, and `n_d` from the wall thickness at the base.

- [ ] **Step 1: Write the failing tests** in `tests/structured/test_lv.py`.
  - Parametrize over:
    - **Shapes:**
      - `lv_ellipsoid` defaults (`psize_ref=0.01`);
      - `lv_ellipsoid_flat_base` defaults;
      - `prolate_lv_ellipsoid` defaults;
      - `create_benchmark_geometry_land15`;
      - an off-axis apex (`mu_apex_endo=-2.8, mu_apex_epi=-2.9`).
    - **Cell types:** both. **Orders:** 1 and 2.
  - `test_lv_numpy`:
    - `check_conforming`, and `scaled_jacobians(...).min() > 0.2`.
    - The markers equal the LV 3D table: `APEX` is present exactly in the off-axis case.
    - Every boundary facet is in exactly one group.
    - Every `ENDO` node satisfies the endo ellipsoid equation `(x/r_long)² + (y²+z²)/r_short² = 1` to
      1e-12. The same holds for `EPI`, and for every node of every `ENDO` facet at order 2 (Review
      Focus 3).
    - `ENDOPT` and `EPIPT` are single nodes at the analytic apex points (on-axis cases).
    - `ENDORING` and `EPIRING` are closed loops.
  - `test_lv_matches_gmsh`:
    - Run it only with gmsh.
    - The same (dim, tag, name) groups.
    - The volume and the per-group areas agree to 3%, and the gap shrinks when `psize_ref` halves.
  - `test_lv_mixed_apex_raises`: `mu_apex_endo=-math.pi, mu_apex_epi=-2.9` with `mesher="numpy"` raises
    `NotImplementedError`.
  - `test_lv_near_axis`: `mu_apex_endo = mu_apex_epi = -math.pi + 1e-6` gives a valid mesh, or a
    `ValueError` naming `mu_apex`. (Review Focus 2.)
  - `test_lv_default_unchanged`: run it only with gmsh. `lv_ellipsoid()` with no new arguments writes
    the same element counts as before this branch. Pin the counts from a run on `main` in the test.
  - `test_lv_gmsh_apex_marker`: run it only with gmsh. The gmsh `lv_ellipsoid` with an off-axis apex
    has the group `(2, 9, "APEX")`; on the axis, it doesn't.
- [ ] **Step 2: Run them, and check they fail.**
- [ ] **Step 3: Implement `structured/lv.py`, the wrapper forwarding, and the gmsh `APEX` surface group.**
  - In the gmsh body, the revolved apex line gives surfaces only when it has length. Add them as
    physical group (2, 9) after the existing groups, so existing ids don't move.
- [ ] **Step 4: Run the tests and `tests/test_gmsh.py`, and check they pass.**
- [ ] **Step 5: Commit.** Message: `lv_ellipsoid: numpy mesher, hexahedra, APEX marker for open apex`.

### Task 9: The 2D LV section

**Files:**
- Create: `structured/lv2d.py`
- Modify: `lv_ellipsoid.py` (`lv_ellipsoid_2D`), `cli.py`, `structured/__init__.py`
- Test: `tests/structured/test_lv2d.py`

**Interfaces:**
- Produces:
  - `structured.lv_ellipsoid_2D(r_short_endo=7.0, r_short_epi=10.0, r_long_endo=17.0, r_long_epi=20.0,
    psize_ref=3.0, mu_apex_endo=-math.pi, mu_base_endo=-math.acos(5 / 17), mu_apex_epi=-math.pi,
    mu_base_epi=-math.acos(5 / 20), cell_type="tetrahedron", order=1) -> Mesh`. It accepts the 3D or
    2D names, mapped as in `resolve_mesher`, like every other `structured` function.
  - `lv_ellipsoid_2D(..., cell_type="tetrahedron", mesher=None)`. The default mesher is `"gmsh"`, and
    `resolve_mesher` maps the cell type to `triangle`/`quadrilateral`.
- **One block** on the half-section, in (d, μ) at θ = 0 (`z = 0`):
  - the faces are `APEX` (μ = μ_apex), `BASE` (μ = μ_base), `ENDO` (d = 0) and `EPI` (d = 1);
  - the peaks are `ENDOPT` and `EPIPT` at the apex ends;
  - `ENDORING` and `EPIRING` are the nodes ridge(`ENDO`, `BASE`) and ridge(`EPI`, `BASE`).

- [ ] **Step 1: Write the failing tests:**
  - `test_lv2d_numpy`, over both cell types and both orders:
    - `check_conforming`, min scaled Jacobian > 0.2;
    - the markers equal the LV 2D table;
    - `ENDO`/`EPI` nodes lie on their ellipses to 1e-12.
  - `test_lv2d_matches_gmsh`: run it only with gmsh. The same groups, and the area to 2%.
- [ ] **Step 2: Run them, and check they fail.**
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run them, and check they pass.**
- [ ] **Step 5: Commit.** Message: `lv_ellipsoid_2D: numpy mesher and quadrilaterals`.

### Task 10: Deprecation, agent skill, docs, and the final check

**Files:**
- Modify: `slab.py` (`slab_in_bath`), `cli.py` (`geo slab-in-bath` prints the warning)
- Modify: `plugins/cardiac-geometries-core/skills/cardiac-geometries-core-meshing/{SKILL,geometries,meshes,gotchas,install}.md`
- Modify: `README.md`
- Test: `tests/test_gmsh.py`, `tests/test_agent_skill.py`

- [ ] **Step 1: Write the failing test:** `test_slab_in_bath_deprecated`.
  `pytest.warns(DeprecationWarning, match="slab_in_bath is deprecated and will be removed")`. That is
  the same text cardiac-geometriesx uses.
- [ ] **Step 2: Run it, and check it fails.** Then implement the warning (`stacklevel` pointing at the
  caller), and run it again.
- [ ] **Step 3: Update the agent skill.**
  - Update the skill's marker tables to the Global Constraints ids.
  - Document `cell_type`, `mesher`, the `[gmsh]` extra (`install.md`) and the `slab_in_bath`
    deprecation.
  - Run `python3 -m pytest tests/test_agent_skill.py`. Expected: PASS, because the test checks every
    marker, option and default the skill quotes against the package.
- [ ] **Step 4: Update the README.**
  - Document the install line with `[gmsh]`, a hexahedral example (`geo lv-ellipsoid out.msh
    --cell-type hexahedron`), and the per-generator default mesher table from the spec.
- [ ] **Step 5: Run the full verification:**
  - `python3 -m pytest` (with gmsh and DOLFINx): all pass.
  - The gmsh-free venv from Task 1, Step 5: all pass, with the gmsh tests skipped.
  - `pre-commit run --all-files`: clean.
- [ ] **Step 6: Commit.** Message: `deprecate slab_in_bath; document hexahedra and the gmsh extra`.
- [ ] **Step 7: Write the PR description.** Don't open the PR without Henrik's OK. It contains:
  - the release note for 2.0.0: the gmsh extra, the new slab and cylinder defaults, every marker change
    with old and new (name, id), the `APEX` group and the deprecation;
  - any fallback cylinders from Task 7.
