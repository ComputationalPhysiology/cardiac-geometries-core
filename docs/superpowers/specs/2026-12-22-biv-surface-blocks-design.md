# `biv_surface_blocks`: a hexahedral BiV layout on any four surfaces

Status: design, awaiting Henrik's approval. Date: 2026-12-22.

## Context and why

Hexahedral meshes are being added across the cardiac toolchain (the five pieces in
`2026-12-17-structured-hexahedral-generators-design.md`). That design left `biv_ellipsoid` without
hexahedra: two intersecting ellipsoids "need the same junction treatment as the UKB BiV", and
cardiac-geometriesx's tetrahedron-to-hexahedron split was to cover it. A split mesh is a poor
hexahedral mesh, so this design gives `biv_ellipsoid` a native structured layout instead.

2.2.0 added `lv_surface_blocks`, the LV layout on any two surfaces given as maps. ukb-atlas uses it for
its clipped LV-only hexahedral mesh. This design does the same for the biventricle. The layout is
written against surface maps and two curves, not against ellipsoids, so it can later give ukb-atlas a
clipped BiV in hexahedra: the clipped atlas has the same structure.

A throwaway spike (2026-12-21, on `biv_ellipsoid`'s defaults) showed the layout works:
- 19 blocks, 3,344 to 12,096 hexahedra;
- worst scaled Jacobian 0.29 to 0.34, median about 0.87, at orders 1 and 2;
- a base flat to round-off;
- a volume within 0.2% of the analytic domain.

It took two tuning steps, below, that a real version must replace with rules.

## Goals

- **Native hexahedral `biv_ellipsoid`:** `biv_ellipsoid(..., cell_type="hexahedron")` (or
  `mesh_backend="numpy"`) builds a conforming hexahedral mesh with no gmsh. Like `lv_ellipsoid`,
  `cell_type="tetrahedron"` with `mesh_backend="numpy"` gives the conforming split of the same
  mesh.
- **Same markers as the gmsh path:** the same group names and tags as the gmsh `biv_ellipsoid`,
  so downstream code (cardiac-geometriesx, fenicsx-ldrb) does not care which backend made the mesh:
  - `EPI`: the LV and RV epicardium;
  - `BASE`;
  - `LV`: the LV endocardium;
  - `RV`: the RV endocardium, septum included;
  - `Myocardium`.
- **Exact surfaces:**
  - every boundary node lies on its analytic surface;
  - the base lies on `z = base_cut_z`;
  - the RV cavity's edge on the septum is a mesh edge.
- **A public layout:** `structured.biv_surface_blocks`, beside `lv_surface_blocks`, takes surface
  maps and returns blocks for `assemble`.
- **Fast:** the default mesh builds in a few seconds.

## Non-goals

- **ukb-atlas clipped BiV.** This design only keeps the API usable for it. It needs its own design:
  the atlas surfaces as maps, the insertion line and epicardial seam as the two curves.
- **Orders above 2.** These follow the numpy backend's limit; order 3 raises as it does today.
- **`biv_ellipsoid` shapes outside the layout's topology** (see Constraints). These raise; they
  are not meshed some other way.
- **The CLI's defaults.** (Corrected while planning: the CLI's options match the function's
  defaults except `--rv-wall-thickness` 0.3 and `--char-length` 0.5; only the command function's
  unused signature defaults, such as an RV offset of 1.4, differ. Nothing is changed.)

## Anti-goals

- **No change to the gmsh path:**
  - tetrahedra and gmsh stay the default;
  - the gmsh path's code is not touched.
- **No mixed cells:** no wedges, pyramids or tetrahedra in a hexahedral mesh. No staircase base.
- **No per-call tuning that takes minutes.** The spike's optimiser took about 4 minutes. That is
  not acceptable as the normal path.

## The layout

The layout works in the LV's surface coordinates: `t` from the apex (0) to the base (1) and the
angle `theta`, as in `lv_surface_blocks`. On the LV epicardium there are two U-shaped curves. Both
start and end on the base:
- the **cavity edge**, where the RV cavity meets the septum;
- the **wall edge**, where the RV's outer wall meets the LV epicardium.

The cavity edge lies inside the wall edge, and neither reaches the LV apex. On the defaults the
cavity edge bottoms out at about `t = 0.28` and the wall edge at about `t = 0.17`. The bottom of
the cavity edge is the RV apex. It needs no special treatment: it is a smooth stretch of a ring of
blocks.

The blocks:

1. **LV wall:** 9 blocks, each a blend from LV endocardium to LV epicardium at the same surface
   point, over three regions of the LV surface:
   - **Septum** (inside the cavity edge): a half O-grid of 4 blocks. Its straight side is the base,
     and its 3 ring blocks follow the cavity edge. The outer face is the septum's RV side.
   - **Band** (between the two edges): 1 block, swept along the U.
   - **Rest** (outside the wall edge; the LV free wall and the apex): a half O-grid of 4 blocks. Its
     3 ring blocks follow the base, and its centre block touches the wall edge. It holds the LV
     apex as an ordinary interior point.
2. **RV free wall:** 4 blocks, one over each septum block, made of rays from the LV epicardium,
   between the RV endocardium and RV epicardium.
   - The ray direction is the LV epicardium's normal, turned to lie in the base plane near the
     base, so that the base stays flat.
   - At the cavity edge the RV endocardium meets the LV epicardium, so the ray starts there.
3. **Junction wedge:** 3 blocks over the band, filling the solid wedge between the band and the RV
   epicardium.
   - Its cross-section is the triangle formed by the cavity edge, the wall edge and the top of the
     free wall's ray from the cavity edge.
   - The triangle is split into three quads (as ukb-atlas's junction does), and each quad is swept
     along the whole U.

**How blocks meet:** each RV block spans the whole U, and the band and junction blocks meet several
LV-wall blocks along one face. `assemble` allows this, because conformity is checked per facet: the
nodes only have to coincide. So all blocks along a curve use one shared parametrisation of that
curve, with every block corner at a node of it.

**Faces carry role names**, which the caller maps to markers:

| Role | Surface |
|---|---|
| `LV_ENDO` | LV endocardium |
| `SEPTUM` | septum, RV side |
| `RV_FREEWALL` | RV endocardium of the free wall |
| `LV_EPI` | LV epicardium |
| `RV_EPI` | RV epicardium |
| `BASE` | base |

`biv_ellipsoid` maps `SEPTUM` and `RV_FREEWALL` to `RV`, and `LV_EPI` and `RV_EPI` to `EPI`.
ukb-atlas will keep them apart.

## The public API

```python
structured.biv_surface_blocks(
    lv_endo, lv_epi,          # SurfaceMap (t, theta) -> points, as lv_surface_blocks
    rv_endo, rv_epi,          # RaySurface: (origins, directions) -> distance to exit, NaN for a miss
    cavity_edge, wall_edge,   # (sigma) -> (t, theta), sigma 0..1, both ends at t = 1
    base_normal,              # unit normal of the base plane, out of the mesh
    size, *, lv_layers=None, rv_layers=None, names=None,
) -> list[Block]

structured.biv_ellipsoid(<the biv_ellipsoid geometry parameters>, size, cell_type, order) -> Mesh
```

- **RV surfaces as ray casts.** The free wall and the junction's RV epicardial edge only ever need
  "where does this ray leave the surface". An ellipsoid answers that in closed form, and a
  triangulated atlas surface with a ray cast.
- **The edges are curves in the LV's `(t, theta)`.** `biv_ellipsoid` computes them from the
  ellipsoids: the cavity edge from the RV inner ellipsoid, the wall edge from the RV outer
  ellipsoid. ukb-atlas will pass its insertion line and epicardial seam.
- **Layer counts:**
  - `lv_layers` sets the cells through the LV wall;
  - `rv_layers` sets the cells through the RV free wall, and also across the band. It is even,
    because the junction split meets the free wall at its mid-depth.
  - Both default to the median wall thickness over `size`, as in `lv_surface_blocks`.
- **`names` maps the six roles to face names.**
- **`biv_ellipsoid` gains `cell_type` and `mesh_backend`,** resolved by `utils.resolve_mesh_backend`
  with `default="gmsh"`, as `lv_ellipsoid` does:
  - `char_length` becomes `size`;
  - `box_size` and `verbose` apply to the gmsh path only.
- **The CLI's `biv_ellipsoid` gains `--cell-type` and `--mesh-backend`,** as `lv-ellipsoid` has.

## Constraints

**The layout's topology.** The layout assumes:
- both edges are simple curves on the LV epicardium with both ends on the base;
- the cavity edge lies strictly inside the wall edge;
- neither edge encloses the LV apex;
- every free-wall ray leaves the RV endocardium before the RV epicardium.

`biv_surface_blocks` raises `ValueError` when an assumption fails, naming it. `biv_ellipsoid` checks
its parameters first and names the parameter at fault: for example, an RV outer ellipsoid that
reaches under the LV apex, or an RV cavity that does not reach the base.

**Quality bar:**
- `assemble` and `check_facets_outward` pass;
- the worst scaled Jacobian is at least **0.2** on the default `biv_ellipsoid`, the CLI's RV wall
  of 0.3 and a sweep of shapes around them (RV offset, RV radii and wall thicknesses each varied by
  ±20%, base cut between `z = 0` and `z = 2`);
- at least **0.3** on the defaults, which the spike reached.

As built: 12 shapes of the sweep pass (worst 0.237, defaults 0.320). Five break the topology
and raise instead: the RV's y radius ×1.2 and an LV y radius of 1.9 (the RV's outer wall wraps
around the LV, leaving the LV epicardium in two pieces); the RV's z radius ×1.2 (it reaches under
the LV apex); and an RV offset of 0.8 or the RV's x radius ×1.2 (the RV's outer wall also covers
the LV behind it, so the wall edge has a second piece). `biv_surface_blocks` checks for that
second piece, and `biv_ellipsoid` names the RV placement parameters when the layout fails or the
mesh folds. Shapes just short of wrapping around build at 0.13 to 0.19.

**Dependencies:** scipy becomes a required dependency of the package (`brentq` for the edge's base
ends, `cKDTree` for the self-crossing check); the rest of `structured` stays numpy only.

## Approaches considered

1. **Surface-map layout with half O-grids and a junction wedge (chosen).** This is the spike's
   layout, generalised to maps and curves. It meets every goal, and its one weak point (corner
   placement) is a rule to find, not a topology change.
2. **Extend `lv_surface_blocks` with fixed `theta` quarters split at the insertion.** Not chosen:
   the edges are not lines of constant `theta`, and they curve around the LV as they go down, so
   block edges cannot follow them.
3. **Leave `biv_ellipsoid` to cardiac-geometriesx's tetrahedron-to-hexahedron split.** This was the
   old plan, and it is the fallback if this design fails its quality bar. Not chosen: split
   hexahedra are poorly shaped, and every tetrahedron's edge is cut, so the mesh is 4× finer than
   asked for.

## Left to the builder

**Corner placement (the main open item).** In the spike, the interior corners of the two half
O-grids were placed by an optimiser, which moved the worst scaled Jacobian from 0.02 to 0.63–0.68.
The cause: `(t, theta)` stretches the circumference about 3× at the base, so the septum region that
looks wide and shallow there is tall and narrow on the heart.

The builder finds a rule that meets the quality bar on the whole sweep. Candidates:
- place the corners by canonical half-disc proportions in a chart that keeps the heart's
  proportions (arc length along the meridian against arc length around);
- the same, followed by a few smoothing steps of those corners only.

If no rule meets the bar, the fallback is a short, deterministic optimisation of the corners at a
coarse resolution, bounded to a few seconds, with the reason recorded in the code.

**The junction split point.** The spike put the triangle's split point on the band at 30% of the way
from the cavity edge to the wall edge, which moved the junction from 0.15 to 0.34. The builder fixes
the rule (a constant, or one from the triangle's shape) against the sweep.

**Curve parametrisation.** The two edges need matching `sigma`; the spike used normalised arc
length. Points on the cavity edge must give a zero free-wall ray length exactly, so that the free
wall, the junction and the band share their nodes there. The spike needed a tolerance for this,
because its curve was interpolated.

**Ray direction near the base.** The spike blended the normal into the base plane over 1.5 length
units below the base. The builder sets this relative to the geometry's size.

**Cell counts** along the U and around each half O-grid, from `size`, as long as every block corner
on a shared curve falls on a node of it.

**Tests,** at least:
- the default builds with every group;
- the base is flat;
- every surface node lies on its ellipsoid;
- the volume is within 1% of the analytic myocardium (fixed-seed Monte Carlo or quadrature);
- the sweep meets the quality bar;
- order 2 and the tetrahedral split build;
- `lv_layers` and `rv_layers` take effect, and an odd `rv_layers` raises;
- the topology checks raise with their messages;
- the public `biv_ellipsoid` writes a `.msh` with the gmsh path's group names and tags.

**Docs:**
- the README's paragraph on the building blocks;
- a hexahedral BiV in the gallery;
- the old design's "not available (split route in piece 1)" row, superseded here.

## Release

A minor release, **2.3.0**: new public functions, and the gmsh path unchanged.
