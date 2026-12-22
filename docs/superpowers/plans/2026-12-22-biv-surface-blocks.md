# `biv_surface_blocks` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A native structured hexahedral `biv_ellipsoid`, built from a public layout `structured.biv_surface_blocks` that works on any four surfaces.

**Architecture:** A new module `structured/biv.py` holds:
- the edge tracing and ellipsoid ray casts;
- the 19-block layout from the 2026-12-21 spike: 9 LV-wall blocks over the septum, band and rest
  regions; 4 RV free-wall ray blocks; 3 junction-wedge blocks;
- `structured.biv_ellipsoid`.

The public `biv_ellipsoid` dispatches on `cell_type` and `mesh_backend`, as `lv_ellipsoid` does.
The spike's code is in `/tmp/claude-0/s/607233395835/scratchpad/biv/layout.py`, with its tuned
values in `best.json` there. Use it as a reference for the geometry, not as code to copy: its
corners were tuned by hand.

**Tech Stack:** Python ≥3.10, numpy, scipy (`brentq`, `minimize`), pytest, click (rich_click).

**Spec:** `docs/superpowers/specs/2026-12-22-biv-surface-blocks-design.md`

## Global Constraints

- **The gmsh path is not touched.** Tetrahedra and gmsh stay the default for `biv_ellipsoid`. The
  gmsh code moves unchanged into a private function.
- **No mixed cells, no staircase base.** The base lies on `z = base_cut_z` to round-off
  (`abs(z - base_cut_z) < 1e-9`).
- **Hexahedral `biv_ellipsoid` groups:** `EPI` (2, 1), `BASE` (2, 2), `LV` (2, 3), `RV` (2, 4),
  `Myocardium` (3, 1). These are the gmsh path's, as measured.
- **Role face names:** `LV_ENDO`, `SEPTUM`, `RV_FREEWALL`, `LV_EPI`, `RV_EPI`, `BASE`.
- **Quality bar:** worst scaled Jacobian ≥ 0.2 on the sweep (Task 3), and ≥ 0.3 on the defaults at
  `char_length=0.4`.
- **Speed:** the default mesh builds in a few seconds. No per-call tuning that takes minutes.
- **Dependencies:** numpy and scipy only. Nothing at module scope may import gmsh.
- **Release:** none in this plan. 2.3.0 is Henrik's to bump.
- **Code style:**
  - ruff, line length 100;
  - Google-style docstrings with `Raises:` as in `structured/lv.py`;
  - `from __future__ import annotations`.
- **Test command** (environment variables do not persist between shell calls; extend
  `PYTHONPATH`, never replace it):
  `PYTHONPATH=$PWD/src:/usr/local/dolfinx-real/lib/python/dist-packages:/usr/local/lib: /dolfinx-env/bin/python -m pytest`,
  written `$T` below.
- **Pre-commit:** `/dolfinx-env/bin/pre-commit run --files <changed files>`. ruff format may
  reformat; run it twice.
- **Commits:** end every commit message with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **An RV that wraps under the LV apex,** e.g. a large `rv_radius_z` or a small `lv_radius_z`.
   It must raise a `ValueError` naming the parameter, not fold or hang. Task 4's
   `test_biv_ellipsoid_rv_under_apex_raises` covers it.
2. **Cavity edge on top of the wall edge.** When the RV wall is thin (e.g. `rv_wall_thickness=0.05`),
   the band is almost empty. Expect either a valid mesh or a `ValueError` saying the band is too thin,
   never inverted cells. Task 2's `test_band_too_thin_raises` covers it.
3. **`lv_radius_x != lv_radius_y`:** the LV is not circular in cross-section, so the
   "horizontal" ray direction must come from the LV surface normal, not from `(cos θ, sin θ)`. The
   sweep in Task 3 includes `lv_radius_y=1.9`.
4. **Base cut near the equator or above it** (`base_cut_z=2`): the cross-sections widen toward the
   base, so the edges may not be monotone in `θ`. The tracer must still give one curve, or raise.
   The sweep covers `base_cut_z` 0 and 2.
5. **Order 2:** the mid-edge nodes along the shared curves must still coincide (the parameters are
   evaluated at `2n+1` points). Task 4's `test_biv_ellipsoid_order_2` covers it.

---

### Task 1: Ellipsoid ray casts and edge tracing

**Files:**
- Create: `src/cardiac_geometries_core/structured/biv.py`
- Test: `tests/structured/test_biv.py`

**Interfaces:**
- Produces, in `structured/biv.py`:
  - `RaySurface = Callable[[np.ndarray, np.ndarray], np.ndarray]`: `(origins (..., 3),
    directions (..., 3)) -> distance (...)`. The distance is the largest `λ` with
    `origin + λ·direction` on the surface (the exit), in units of `|direction|`, and NaN for a ray
    that misses.
  - `EdgeCurve = Callable[[np.ndarray], np.ndarray]`: `sigma (...) -> (t, theta)`, shape
    `(..., 2)`. It has two attributes:
    - `length`, the curve's length in 3D on the surface it was traced on;
    - `ends`, the `theta` values of its two ends.
  - `ellipsoid_level(centre, radii) -> Callable[[np.ndarray], np.ndarray]`:
    `sum(((p - c) / r)**2) - 1`, negative inside.
  - `ellipsoid_ray(centre, radii) -> RaySurface`, closed form.
  - `ellipsoid_map(centre, radii, base_z) -> SurfaceMap`: `(t, theta) -> (cx + rx·sin μ·cos θ,
    ry·sin μ·sin θ, cz - rz·cos μ)`, where `μ = t·arccos(-(base_z - cz)/rz)`. So `t = 1` lies on
    `z = base_z` and `t = 0` is the apex.
  - `trace_edge(surface: SurfaceMap, level, theta0: float) -> EdgeCurve`.
- Consumes `SurfaceMap` from `structured/lv.py`.

`trace_edge` finds the curve where `level(surface(t, θ))` changes sign, the region around `theta0`
being the inside:
- **Coordinates:** work in disc coordinates `(X, Y) = t·(cos θ, sin θ)`.
- **Ends:** find the two ends on the rim `t = 1` with `brentq`.
- **Tracing:** cast rays in the disc from a centre on the `theta0` meridian. The centre lies
  halfway between where that meridian crosses the curve and the rim. Each ray's crossing is found
  with `brentq`.
- **Direction and parametrisation:** order the curve from the end with the larger `theta` to the
  other end, through the inside. `sigma` is the normalised 3D arc length on `surface`.
- **Raises `ValueError`:**
  - "does not cross the base" when the region does not reach the rim on both sides;
  - "is not star-shaped" when a ray crosses twice;
  - "encloses the apex" when the inside region contains `t = 0`.

- [ ] **Step 1: Write the failing tests**

```python
LV_EPI = ((0.0, 0.0, 0.0), (2.2, 2.2, 4.5))
RV_IN = ((1.0, 0.0, 0.0), (2.8, 1.9, 3.9))
RV_OUT = ((1.0, 0.0, 0.0), (3.2, 2.3, 4.3))


def test_ellipsoid_ray_exit():
    ray = biv.ellipsoid_ray((1.0, 0.0, 0.0), (2.0, 1.0, 1.0))
    d = ray(np.array([[1.0, 0, 0], [5.0, 0, 0]]), np.array([[1.0, 0, 0], [0, 0, 1.0]]))
    assert d[0] == pytest.approx(2.0) and np.isnan(d[1])


def test_ellipsoid_map_base_and_apex():
    m = biv.ellipsoid_map(*LV_EPI, base_z=1.0)
    th = np.linspace(0, 2 * np.pi, 9)
    assert np.allclose(m(np.ones_like(th), th)[:, 2], 1.0)
    assert np.allclose(m(np.zeros(1), np.zeros(1)), [[0, 0, -4.5]])


@pytest.mark.parametrize("rv, t_min", [(RV_IN, 0.28), (RV_OUT, 0.17)])
def test_trace_edge_on_ellipsoids(rv, t_min):
    epi = biv.ellipsoid_map(*LV_EPI, base_z=1.0)
    edge = biv.trace_edge(epi, biv.ellipsoid_level(*rv), theta0=0.0)
    s = np.linspace(0, 1, 201)
    tt = edge(s)
    assert np.allclose(tt[[0, -1], 0], 1.0)  # ends on the base
    assert tt[0, 1] > 0 > tt[-1, 1]  # larger theta first
    assert np.abs(biv.ellipsoid_level(*rv)(epi(tt[:, 0], tt[:, 1]))).max() < 1e-6
    assert tt[:, 0].min() == pytest.approx(t_min, abs=0.02)  # the spike's values


def test_trace_edge_enclosing_apex_raises():
    epi = biv.ellipsoid_map(*LV_EPI, base_z=1.0)
    with pytest.raises(ValueError, match="encloses the apex"):
        biv.trace_edge(epi, biv.ellipsoid_level((1.0, 0, 0), (2.5, 3.0, 5.0)), theta0=0.0)
```

- [ ] **Step 2: Run the tests and watch them fail**

Run: `$T tests/structured/test_biv.py -q`
Expected: FAIL, collection error (`cannot import name 'biv'`)

- [ ] **Step 3: Implement the four functions and the two types in `structured/biv.py`**

The level residual must be at most 1e-6 at every `sigma`, not only at the traced points. Trace
enough rays (the spike used 4000) or interpolate in `(X, Y)`. Do not interpolate `t` and `θ`
separately.

- [ ] **Step 4: Run the tests and watch them pass**

Run: `$T tests/structured/test_biv.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
/dolfinx-env/bin/pre-commit run --files src/cardiac_geometries_core/structured/biv.py tests/structured/test_biv.py
git add src/cardiac_geometries_core/structured/biv.py tests/structured/test_biv.py
git commit -m "structured: ellipsoid ray casts and edge tracing for the BiV layout"
```

### Task 2: `biv_surface_blocks`, the layout

**Files:**
- Modify: `src/cardiac_geometries_core/structured/biv.py`
- Modify: `src/cardiac_geometries_core/structured/__init__.py` (export it and add it to `__all__`)
- Test: `tests/structured/test_biv.py`

**Interfaces:**
- Consumes the Task 1 functions.
- Produces:

```python
def biv_surface_blocks(
    lv_endo: SurfaceMap, lv_epi: SurfaceMap,
    rv_endo: RaySurface, rv_epi: RaySurface,
    cavity_edge: EdgeCurve, wall_edge: EdgeCurve,
    base_normal: Sequence[float], size: float, *,
    lv_layers: Optional[int] = None, rv_layers: Optional[int] = None,
    names: Optional[Mapping[str, str]] = None,
) -> List[Block]
```

`names` maps role to face name. It defaults to the identity, and every face carries a role name or
none.

**The layout** is the spike's (`layout.py: build`), with these rules replacing its tuning:
- **Surfaces of the disc blocks:** the 2D blocks in disc coordinates are Coons patches. Every edge on
  a shared curve is evaluated through that curve's one parametrisation. The rim is
  `θ ↦ (1, θ)`; the edges are `cavity_edge` and `wall_edge`.
- **The band** interpolates `t` and `θ` linearly between the edges at the same `sigma`, so its
  `sigma` ends lie on the rim.
- **Counts:**
  - `N = cells_along(wall_edge.length, size)`;
  - every block corner on an edge sits at `sigma = k/N`, with `k` rounded from its rule;
  - the ring depths come from `cells_along(3D rim length of that piece, size)`.
- **Layers:**
  - `lv_layers` defaults to `cells_along(median LV wall thickness at t = 1, size)`;
  - `rv_layers` defaults to `cells_along(median free-wall ray length at t = 1, size)`, rounded up to
    even, at least 2;
  - an odd `rv_layers` raises `ValueError("rv_layers must be even ...")`.
- **Free-wall ray direction:** `d = normalise(n - (1 - h)(n·b) b)`, where:
  - `n` is the LV epicardium's outward unit normal, by central differences of `lv_epi` in
    `(X, Y)`, oriented away from `lv_endo`;
  - `b = base_normal`;
  - `h = clip(dist / H, 0, 1)`, with `dist` the distance below the base plane and
    `H = 0.25 · |lv_epi(1, ·) - lv_epi(0, 0)|·b`, a quarter of the apex-to-base height.
- **Distances along the ray:**
  - RV endocardium: `rv_endo(s, d)`, set to exactly 0 on block faces on the cavity edge (by the
    block parameter, e.g. `v == 0`, not by tolerance);
  - RV epicardium: `rv_epi(s, d)`.
- **The junction's RV-epicardium edge** runs from the wall-edge point `W` to the free wall's top `P`.
  Cast the straight segment along `d` at the cavity-edge point with `rv_epi`, then snap the ends
  exactly to `W` and `P` (add the linear correction of the end errors).
- **The junction split:**
  - the split point on the band is at `r1` of the way from the cavity edge (start at 0.3, from the
    spike);
  - the free-wall split is at mid-depth;
  - the centre is the triangle's centroid;
  - each quad has `rv_layers/2` cells per side;
  - the band has `rv_layers` cells across, `rv_layers/2` on each side of `r1`.
- **Corner placement** (the design's open item): implement candidate A first.
  - Build a chart that keeps the heart's proportions: `ξ = θ·ρ(t)`, `η = s(t)`. Here `ρ(t)` is the
    mean of `|∂ lv_epi/∂θ|` over `θ`, and `s(t)` the meridian arc length from the base.
  - Map each half O-grid's boundary to the canonical half disc by 3D arc length: the straight side
    to the diameter, the edge or rim side to the semicircle.
  - Place the canonical interior corners `(±0.5, 0.5)` with mean-value coordinates of the
    boundary in the chart, then map back to `(t, θ)`.
  - Place the boundary corners by the canonical proportions in 3D arc length.
  - Task 3 decides whether candidate A is enough.
- **Raises `ValueError`:**
  - an edge not ending on `t = 1`;
  - the cavity edge not strictly inside the wall edge ("the cavity edge must lie inside the wall
    edge");
  - a band narrower than a tenth of `size` anywhere ("the band ... is too thin");
  - a ray that misses `rv_epi` or reaches it before `rv_endo`;
  - `size <= 0`.

- [ ] **Step 1: Write the failing tests**

```python
ROLE_MARKERS = {
    "LV_ENDO": (2, 1),
    "SEPTUM": (2, 2),
    "RV_FREEWALL": (2, 3),
    "LV_EPI": (2, 4),
    "RV_EPI": (2, 5),
    "BASE": (2, 6),
    "MYOCARDIUM": (3, 1),
}


def default_inputs(**over):  # biv_ellipsoid's defaults
    p = dict(base=1.0, lv=(2.2, 2.2, 4.5), lvt=0.5, rv=(3.2, 2.3, 4.3), rvt=0.4, off=1.0) | over
    sub = lambda r, w: tuple(x - w for x in r)
    lv_epi = biv.ellipsoid_map((0, 0, 0), p["lv"], p["base"])
    lv_endo = biv.ellipsoid_map((0, 0, 0), sub(p["lv"], p["lvt"]), p["base"])
    c = (p["off"], 0, 0)
    return dict(
        lv_endo=lv_endo,
        lv_epi=lv_epi,
        rv_endo=biv.ellipsoid_ray(c, sub(p["rv"], p["rvt"])),
        rv_epi=biv.ellipsoid_ray(c, p["rv"]),
        cavity_edge=biv.trace_edge(lv_epi, biv.ellipsoid_level(c, sub(p["rv"], p["rvt"])), 0.0),
        wall_edge=biv.trace_edge(lv_epi, biv.ellipsoid_level(c, p["rv"]), 0.0),
        base_normal=(0, 0, 1),
    )


def test_biv_surface_blocks_default():
    mesh = structured.assemble(
        structured.biv_surface_blocks(**default_inputs(), size=0.4), 1, ROLE_MARKERS
    )
    assert {g.name for g in mesh.groups} == set(ROLE_MARKERS)
    assert scaled_jacobians(mesh).min() >= 0.3
    assert_facets_outward(mesh)
    base = mesh.points[np.unique(mesh.group("BASE").entities)]
    assert np.abs(base[:, 2] - 1.0).max() < 1e-9


def test_biv_surface_blocks_layers():
    kw = default_inputs()
    a = structured.assemble(
        structured.biv_surface_blocks(**kw, size=0.4, lv_layers=2, rv_layers=2), 1, ROLE_MARKERS
    )
    b = structured.assemble(
        structured.biv_surface_blocks(**kw, size=0.4, lv_layers=4, rv_layers=4), 1, ROLE_MARKERS
    )
    assert len(b.cells) > 1.8 * len(a.cells)


def test_odd_rv_layers_raises():
    with pytest.raises(ValueError, match="rv_layers must be even"):
        structured.biv_surface_blocks(**default_inputs(), size=0.4, rv_layers=3)


def test_cavity_outside_wall_raises():
    kw = default_inputs()
    kw["cavity_edge"], kw["wall_edge"] = kw["wall_edge"], kw["cavity_edge"]
    with pytest.raises(ValueError, match="inside the wall edge"):
        structured.biv_surface_blocks(**kw, size=0.4)


def test_band_too_thin_raises():
    with pytest.raises(ValueError, match="too thin"):
        structured.biv_surface_blocks(**default_inputs(rvt=0.01), size=0.4)


def test_names_map_roles():
    names = {
        "LV_ENDO": "LV",
        "SEPTUM": "RV",
        "RV_FREEWALL": "RV",
        "LV_EPI": "EPI",
        "RV_EPI": "EPI",
        "BASE": "BASE",
    }
    blocks = structured.biv_surface_blocks(**default_inputs(), size=0.4, names=names)
    assert {n for b in blocks for n in b.faces.values()} == {"LV", "RV", "EPI", "BASE"}
```

- [ ] **Step 2: Run the tests and watch them fail**

Run: `$T tests/structured/test_biv.py -q`
Expected: the 6 new tests fail, with `AttributeError: ... has no attribute 'biv_surface_blocks'`

- [ ] **Step 3: Implement `biv_surface_blocks` in `structured/biv.py`, and export it**

- [ ] **Step 4: Run the tests and watch them pass**

Run: `$T tests/structured/test_biv.py -q`
Expected: 11 passed. If `test_biv_surface_blocks_default` misses 0.3 with candidate A, go on to
Task 3 and leave this test failing. Record the measured value in the ledger.

- [ ] **Step 5: Commit**

```bash
/dolfinx-env/bin/pre-commit run --files src/cardiac_geometries_core/structured/biv.py src/cardiac_geometries_core/structured/__init__.py tests/structured/test_biv.py
git add src/cardiac_geometries_core/structured/biv.py src/cardiac_geometries_core/structured/__init__.py tests/structured/test_biv.py
git commit -m "structured: biv_surface_blocks, a hexahedral BiV layout on any four surfaces"
```

### Task 3: The quality bar on the sweep

**Files:**
- Modify: `src/cardiac_geometries_core/structured/biv.py`
- Test: `tests/structured/test_biv.py`

**Interfaces:**
- Consumes `biv_surface_blocks` and `default_inputs`.
- Produces the final corner and split rules. No signature changes.

**The sweep:** 17 cases, `size=0.4`:
- the defaults;
- the CLI's defaults (`rvt=0.3`);
- `off`, `rv[0]`, `rv[1]`, `rv[2]`, `rvt` and `lvt`, each ×0.8 and ×1.2;
- `base` 0 and 2;
- `lv=(2.2, 1.9, 4.5)`.

**Which rule is enough.** Try the candidates in this order and stop at the first that passes every
case:
- A: the chart rule from Task 2;
- B: A, then up to 20 Laplacian smoothing steps of the interior corners only, in the chart;
- C: A as the start of a Nelder–Mead search on the interior corners, run at `size = 4·size`,
  bounded by `maxfev=60`. It must take under 5 s on the defaults (time it), and the code must
  record why it is there.

The junction split `r1`: keep 0.3 if it passes. Otherwise fit a rule from the triangle's shape
(e.g. `r1` = the free-wall thickness over the band width, clipped to [0.25, 0.5]).

A case that raises a topology `ValueError` is not a pass. Record it as a ruling with its message.
If its geometry really breaks a design assumption, mark it `xfail` with that reason.

- [ ] **Step 1: Write the failing test**

```python
SWEEP = [
    {},
    {"rvt": 0.3},
    *[
        {k: v}
        for k, v in [
            ("off", 0.8),
            ("off", 1.2),
            ("rvt", 0.32),
            ("rvt", 0.48),
            ("lvt", 0.4),
            ("lvt", 0.6),
            ("base", 0.0),
            ("base", 2.0),
            ("lv", (2.2, 1.9, 4.5)),
        ]
    ],
    *[
        {"rv": tuple(x * f if i == j else x for i, x in enumerate((3.2, 2.3, 4.3)))}
        for j in range(3)
        for f in (0.8, 1.2)
    ],
]


@pytest.mark.parametrize("over", SWEEP, ids=str)
def test_biv_surface_blocks_sweep(over):
    mesh = structured.assemble(
        structured.biv_surface_blocks(**default_inputs(**over), size=0.4), 1, ROLE_MARKERS
    )
    assert scaled_jacobians(mesh).min() >= 0.2
```

- [ ] **Step 2: Run it and record each case's worst scaled Jacobian in the ledger**

Run: `$T tests/structured/test_biv.py -q -k sweep`
Expected: some cases fail below 0.2, or pass if candidate A is already enough. Either way, record
the numbers.

- [ ] **Step 3: Apply the candidates in order until every case passes; the default must also be ≥ 0.3**

- [ ] **Step 4: Run the whole file**

Run: `$T tests/structured/test_biv.py -q`
Expected: 28 passed (11 + 17), apart from xfails each backed by a ruling. The file runs in under
60 s.

- [ ] **Step 5: Commit**

```bash
/dolfinx-env/bin/pre-commit run --files src/cardiac_geometries_core/structured/biv.py tests/structured/test_biv.py
git add src/cardiac_geometries_core/structured/biv.py tests/structured/test_biv.py
git commit -m "structured: BiV corner placement meeting the quality bar on a shape sweep"
```

### Task 4: `structured.biv_ellipsoid`

**Files:**
- Modify: `src/cardiac_geometries_core/structured/biv.py`
- Modify: `src/cardiac_geometries_core/structured/__init__.py` (export it and add it to `__all__`)
- Test: `tests/structured/test_biv.py`

**Interfaces:**
- Consumes `biv_surface_blocks` and the Task 1 helpers.
- Produces:

```python
BIV_MARKERS = {"EPI": (2, 1), "BASE": (2, 2), "LV": (2, 3), "RV": (2, 4), "Myocardium": (3, 1)}
BIV_NAMES = {"LV_ENDO": "LV", "SEPTUM": "RV", "RV_FREEWALL": "RV", "LV_EPI": "EPI", "RV_EPI": "EPI", "BASE": "BASE"}

def biv_ellipsoid(
    char_length: float = 0.4, base_cut_z: float = 1.0, rv_wall_thickness: float = 0.4,
    lv_wall_thickness: float = 0.5, rv_offset_x: float = 1.0, lv_radius_x: float = 2.2,
    lv_radius_y: float = 2.2, lv_radius_z: float = 4.5, rv_radius_x: float = 3.2,
    rv_radius_y: float = 2.3, rv_radius_z: float = 4.3, cell_type: str = "tetrahedron",
    order: int = 1,
) -> Mesh
```

**Geometry:**
- LV centred at the origin, RV at `(rv_offset_x, 0, 0)`;
- inner radii = outer minus the wall thickness;
- edges traced with `theta0 = 0`;
- `size = char_length`;
- built with `build_mesh(blocks, cell_type, order, BIV_MARKERS)`.

**Checks before building.** Each raises `ValueError` naming the parameter:
- non-positive radii, thicknesses or `char_length`;
- a thickness that is not below every radius it is subtracted from;
- `base_cut_z` not inside `(-r_z, r_z)` of all four ellipsoids;
- "the RV outer ellipsoid reaches under the LV apex (rv_radius_z, rv_offset_x)" when
  `(0, 0, -lv_radius_z)` lies inside the RV outer ellipsoid;
- "the RV cavity does not reach the base (rv_offset_x, rv_radius_x)" when no point of the
  `theta = 0` base rim of the LV epicardium is inside the RV inner ellipsoid.

- [ ] **Step 1: Write the failing tests**

```python
def myocardium_volume(p, n=2_000_000):  # fixed-seed Monte Carlo of the gmsh model's solid
    ...  # inside (LV outer ∪ RV outer), outside LV inner, outside (RV inner minus LV outer), z < base


def hex_volume(mesh):  # 5-tetrahedra split of each hexahedron (as in the spike's check.py)
    ...


def test_biv_ellipsoid_hex_default():
    start = time.perf_counter()
    mesh = structured.biv_ellipsoid(cell_type="hexahedron")
    assert time.perf_counter() - start < 10  # "a few seconds"
    assert [(g.name, g.dim, g.tag) for g in mesh.groups] == [
        ("EPI", 2, 1),
        ("BASE", 2, 2),
        ("LV", 2, 3),
        ("RV", 2, 4),
        ("Myocardium", 3, 1),
    ]
    assert scaled_jacobians(mesh).min() >= 0.3
    assert hex_volume(mesh) == pytest.approx(myocardium_volume({}), rel=0.01)


def test_biv_ellipsoid_surface_nodes_on_ellipsoids():
    mesh = structured.biv_ellipsoid(cell_type="hexahedron")
    on = lambda name, *ells: (
        ...
    )  # every node of the group is within 1e-6 of one of the levels, or on the base
    on("LV", LV_ENDO)
    on("RV", RV_IN, LV_EPI)
    on("EPI", LV_EPI, RV_OUT)


def test_biv_ellipsoid_order_2():
    mesh = structured.biv_ellipsoid(cell_type="hexahedron", order=2)
    check_conforming(mesh)
    assert scaled_jacobians(mesh).min() > 0


def test_biv_ellipsoid_tetrahedra():
    mesh = structured.biv_ellipsoid(cell_type="tetrahedron")
    assert mesh.cell_type == "tetrahedron"
    check_conforming(mesh)


def test_biv_ellipsoid_rv_under_apex_raises():
    with pytest.raises(ValueError, match="under the LV apex"):
        structured.biv_ellipsoid(cell_type="hexahedron", rv_radius_z=6.0)


def test_biv_ellipsoid_bad_thickness_raises():
    with pytest.raises(ValueError, match="rv_wall_thickness"):
        structured.biv_ellipsoid(cell_type="hexahedron", rv_wall_thickness=2.5)
```

The `...` helpers are test utilities. The spike's `check.py` already has the volume formulas.

- [ ] **Step 2: Run the tests and watch them fail**

Run: `$T tests/structured/test_biv.py -q -k biv_ellipsoid`
Expected: 6 failed, `AttributeError: ... has no attribute 'biv_ellipsoid'`

- [ ] **Step 3: Implement `biv_ellipsoid`, `BIV_MARKERS`, `BIV_NAMES` and the checks; export them**

- [ ] **Step 4: Run the tests and watch them pass**

Run: `$T tests/structured -q`
Expected: everything in `tests/structured` passes (439 before this plan, plus the new tests)

- [ ] **Step 5: Commit**

```bash
/dolfinx-env/bin/pre-commit run --files src/cardiac_geometries_core/structured/biv.py src/cardiac_geometries_core/structured/__init__.py tests/structured/test_biv.py
git add src/cardiac_geometries_core/structured/biv.py src/cardiac_geometries_core/structured/__init__.py tests/structured/test_biv.py
git commit -m "structured: biv_ellipsoid, the BiV ellipsoid in hexahedra"
```

### Task 5: The public `biv_ellipsoid` and the CLI

**Files:**
- Modify: `src/cardiac_geometries_core/biv_ellipsoid.py`
- Modify: `src/cardiac_geometries_core/cli.py`
- Test: `tests/test_mesh_backend.py`, `tests/test_optional_gmsh.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes `structured.biv_ellipsoid` and `write_msh`.
- Produces `biv_ellipsoid(..., order=1, cell_type="tetrahedron", mesh_backend=None) -> Path`.

**The dispatch:**
- `utils.resolve_mesh_backend(cell_type, mesh_backend, default="gmsh", tdim=3, order=order)`;
- the gmsh body moves unchanged into `_biv_ellipsoid_gmsh(...)`, which takes over the
  `@utils.gmsh_session` decorator. The public function must not need gmsh on the numpy path;
- the numpy path calls `structured.biv_ellipsoid` and
  `write_msh(mesh, utils.handle_mesh_name(mesh_name))`;
- the docstring gains `cell_type` and `mesh_backend`, worded as in `lv_ellipsoid`.

**The CLI:**
- `biv_ellipsoid` gets `@cell_type_option` and `@mesh_backend_option` above `@clean_errors`, and
  passes both on;
- the help of `mesh_backend_option` reads "gmsh for the LV and the BiV".

**Tests that change** (the BiV now has a numpy alternative):
- `test_gmsh_path_without_gmsh_raises` and
  `test_cli_gmsh_only_command_without_gmsh_is_a_clean_error` switch to `slab_in_bath`, the last
  gmsh-only generator. Ignore its `DeprecationWarning`;
- new: `test_biv_without_gmsh_suggests_numpy` (`'or use mesh_backend="numpy"'` in stderr);
- new: `test_biv_numpy_without_gmsh` (`cgc.biv_ellipsoid('x.msh', cell_type='hexahedron')` returns
  0 with gmsh blocked).

- [ ] **Step 1: Write and change the tests**

```python
# tests/test_mesh_backend.py
def test_biv_ellipsoid_hex_writes_msh(tmp_path):
    path = cgc.biv_ellipsoid(tmp_path / "biv.msh", cell_type="hexahedron")
    groups = read_msh_groups(path)  # use whatever helper this file already uses for .msh groups
    assert groups == {
        ("EPI", 2, 1),
        ("BASE", 2, 2),
        ("LV", 2, 3),
        ("RV", 2, 4),
        ("Myocardium", 3, 1),
    }


def test_biv_ellipsoid_hex_with_gmsh_backend_raises():
    with pytest.raises(ValueError, match="needs mesh_backend='numpy'"):
        cgc.biv_ellipsoid("x.msh", cell_type="hexahedron", mesh_backend="gmsh")


# tests/test_cli.py
def test_biv_ellipsoid_cli_hex(tmp_path):
    res = CliRunner().invoke(cli.biv_ellipsoid, ["--cell-type", "hex", str(tmp_path / "b.msh")])
    assert res.exit_code == 0, res.output
```

- [ ] **Step 2: Run them and watch them fail**

Run: `$T tests/test_mesh_backend.py tests/test_optional_gmsh.py tests/test_cli.py -q`
Expected: the new tests fail (`unexpected keyword argument 'cell_type'`, `No such option:
--cell-type`); the switched optional-gmsh tests pass already

- [ ] **Step 3: Implement the dispatch and the CLI options**

- [ ] **Step 4: Run the whole suite**

Run: `$T -q`
Expected: all pass (562 before this plan, plus the new tests). The gmsh tests for `biv_ellipsoid`
are unchanged and still pass.

- [ ] **Step 5: Commit**

```bash
/dolfinx-env/bin/pre-commit run --files src/cardiac_geometries_core/biv_ellipsoid.py src/cardiac_geometries_core/cli.py tests/test_mesh_backend.py tests/test_optional_gmsh.py tests/test_cli.py
git add src/cardiac_geometries_core/biv_ellipsoid.py src/cardiac_geometries_core/cli.py tests/test_mesh_backend.py tests/test_optional_gmsh.py tests/test_cli.py
git commit -m "biv_ellipsoid: cell_type and mesh_backend, hexahedra with the numpy backend"
```

### Task 6: Docs

**Files:**
- Modify: `README.md`
- Modify: `docs/gallery/biv_ellipsoid.py`
- Modify: `docs/superpowers/specs/2026-12-17-structured-hexahedral-generators-design.md`
- Modify: `docs/superpowers/specs/2026-12-22-biv-surface-blocks-design.md`

The changes:
- **README:**
  - "Every 3D generator except `biv_ellipsoid` and `slab_in_bath`" becomes "except
    `slab_in_bath`";
  - the backend table's `biv_ellipsoid` row becomes "gmsh | numpy with `mesh_backend="numpy"` (or
    `cell_type="hexahedron"`)";
  - the building-blocks paragraph gains a sentence on `biv_surface_blocks`: the BiV layout on two
    LV surface maps, two RV ray-cast surfaces and the RV cavity's and outer wall's edges.
- **Gallery:** `show_row(cgc.biv_ellipsoid, CASES_3D, char_length=0.4)`, plus a sentence on the
  hexahedral BiV and a CLI line with `--cell-type hex`.
- **Old design:** the `biv_ellipsoid` row and the "Two intersecting ellipsoids …" bullet each get
  "(superseded by `2026-12-22-biv-surface-blocks-design.md`)".
- **This design:**
  - the non-goal "The CLI's different defaults (RV offset 1.4, other radii)" is wrong: the click
    options match the function's defaults except `--rv-wall-thickness` 0.3 (and `--char-length`
    0.5); only the command function's unused signature defaults differ. Say so;
  - in the quality bar, "the CLI's defaults" becomes "the CLI's RV wall of 0.3".

- [ ] **Step 1: Make the changes**

- [ ] **Step 2: Build the gallery page**

Run: `PYTHONPATH=$PWD/src:/usr/local/dolfinx-real/lib/python/dist-packages:/usr/local/lib: /dolfinx-env/bin/jupyter-book build -W --keep-going .`
Expected: the build succeeds and the BiV page shows a tetrahedral and a hexahedral view. If the full
book can't build here (VTK can't render in this container), build a cut-down ToC with the BiV page,
as the ukb gallery was built. Warnings may only come from pages outside that ToC.

- [ ] **Step 3: Run pre-commit and the whole suite**

Run: `/dolfinx-env/bin/pre-commit run --all` then `$T -q`
Expected: both pass

- [ ] **Step 4: Commit**

```bash
git add README.md docs/gallery/biv_ellipsoid.py docs/superpowers/specs/2026-12-17-structured-hexahedral-generators-design.md docs/superpowers/specs/2026-12-22-biv-surface-blocks-design.md
git commit -m "docs: the hexahedral BiV ellipsoid"
```
