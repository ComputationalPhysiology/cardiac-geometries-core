# Meshes: size, order, quality, format, checks

## Size and cost

Measured with gmsh 4.15.2 on one core of an Apple silicon laptop (a Linux arm64 container); expect
other times on other machines, other counts with another gmsh version, and counts that differ by
about 1% on another platform (Linux x86_64 gave 2,838 tets for the first row).
<!-- verified: test_agent_skill.py::test_skill_mesh_numbers checks these counts to within 5% -->

| Geometry | Size | Elements | Time |
|---|---|---|---|
| `lv_ellipsoid`, radii 7/10/17/20 (mm) | `psize_ref` 3 | 2,808 tets | 0.2 s |
| | `psize_ref` 2 | 6,782 tets | 0.5 s |
| | `psize_ref` 1 | 34,838 tets | 1.9 s |
| | `psize_ref` 0.5 | 218,931 tets | 15 s |
| `lv_ellipsoid_flat_base`, defaults (mm) | `psize` 3 | 2,820 tets | 0.1 s |
| | `psize` 1.5 | 12,576 tets | 0.5 s |
| `slab` 20 × 7 × 3 (mm) | `dx` 1 | 2,713 tets | 0.1 s |
| | `dx` 0.5 | 16,107 tets | 0.8 s |
| | `dx` 0.25 | 112,672 tets | 7 s |
| `slab` 20 × 7 × 0.5 (mm) | `dx` 0.5 | 4,895 tets | 0.2 s |
| | `dx` 0.25 | 25,912 tets | 1.0 s |
| `biv_ellipsoid`, defaults (cm) | `char_length` 0.5 | 3,163 tets | 1.0 s |
| | `char_length` 0.4 (default) | 4,797 tets | 1.0 s |
| | `char_length` 0.2 | 29,474 tets | 1.7 s |
| `slab_in_bath` 1 × 0.01 × 0.5, `bz` 0.1 | `dx` 0.05 | 3,016 tets | 0.2 s |
| | `dx` 0.02 | 15,692 tets | 1.1 s |
| | `dx` 0.01 | 57,187 tets | 4 s |
| `cylinder`, defaults (radii 10 / 15, height 40) | `char_length` 5 | 1,175 tets | 0.05 s |
| | `char_length` 2.5 | 6,588 tets | 0.2 s |
| `cylinder_cut`, D-shaped, radii 20 / 28, height 60, floor 8 | `char_length` 3 | 15,910 tets | 0.6 s |

The `slab`, `cylinder` and `cylinder_cut` rows are for `mesh_backend="gmsh"`. The default numpy `cylinder` has 2,160
tetrahedra (split from 360 hexahedra) at `char_length` 5, and 12,240 (from 2,040) at 2.5. The
default numpy slab has 6 tetrahedra per grid cell, `6 * ceil(20 / dx) * ceil(7 / dx) * ceil(3 / dx)` in total.

Halving the size gives about 6–7 times the elements and 8 times the time, so `slab` at `dx` 0.1 mm
(the finest resolution of the Niederer benchmark) would be about 1.7 million tets and several
minutes: ask before running it, and consider a structured box mesh from the solver instead
(SKILL.md, Step 3). `slab_in_bath` with its Python default `dx` 0.001 did not finish in five minutes.

For a wall (the LV's, a cylinder's), the wall thickness divided by the element size is about the
number of elements across it: the default flat-based LV (wall 3, `psize` 3) has about one. Tell the
user that number and let them choose (for nearly incompressible mechanics, linear tetrahedra one
element thick lock; several elements across, or `order=2`, are the usual remedies).
<!-- verified: sizes.py and cost runs (scratch) with gmsh 4.15.2 (flat base psize 3 ndiv 2 also 12,576); test_agent_skill.py::test_skill_mesh_numbers recomputes the 3 / 2 / 1 LV, 1 / 0.5 slab and default BiV counts when gmsh is 4.15.2; the dx 0.1 slab is extrapolated (112,672 x 2.5^3), not run; slab_in_bath defaults stopped after > 5 min -->

## Element order

`order=2` (cardiac-geometries-core 1.6 and later; `--order 2` in `geo`) gives 10-node tetrahedra (6-node
triangles in 2D) whose extra nodes lie on the curved surfaces, then untangles elements that this
distorts. The element count is unchanged; the nodes are about 6 times as many (`lv_ellipsoid`,
`psize_ref` 3: 767 nodes at order 1, 4,892 at order 2). On the LV's epicardium the edge midpoints
of an order-1 mesh are off the ellipsoid by about 1 % of the radius; at order 2 they are on it to
round-off.
<!-- verified: sizes.py: nodes 767 vs 4892, Tetrahedron 10; edge midpoints on EPI of lv_ellipsoid (7/10/17/20, psize_ref 3): max |level set - 1| 9.2e-3 at order 1, 5.6e-16 at order 2 -->

## Quality

gmsh's `minSICN` (scaled inverse condition number; 1 for a regular element, 0 or below for a
degenerate or inverted one) of the worst element was 0.19–0.48 for the LV, the slab, the BiV and the
slab in a bath at the sizes in the table above. Check it for every mesh: the BiV's jumps between 0.01
and 0.31 with small changes of its arguments ([gotchas.md](gotchas.md)). Two settings make it worse:

- a slab thinner than `dx`: `slab(lz=0.1, dx=0.25)` gave 0.08. Keep `dx` at most the thinnest
  dimension, or the mesh has elements flattened across it.
- small fillets in `cylinder_cut`: `fillet_radius=1.0` with `char_length` 5 gave 0.13
  (`mesh_backend="gmsh"`; the numpy mesh joins each fillet to its arc: 0.3 in tetrahedra).
<!-- verified: sizes.py and the thin-slab / fillet runs (gmsh 4.15.2): defaults 0.19-0.48; slab lz 0.1 dx 0.25 -> 0.08; cylinder_cut fillet 1.0 char_length 5 -> 0.13 -->

## Checking a mesh

Run this on the file before handing it over:

```python
import gmsh
import numpy as np


def check_mesh(path):
    """Print each marker with its bounding box (and, for surfaces of a 3D mesh, how many of its
    triangles point out of the volume), the element count and worst quality, and how many boundary
    triangles have no marker."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.open(str(path))
    tags, x, _ = gmsh.model.mesh.getNodes()
    if not len(tags):
        print("the mesh is empty")
        gmsh.finalize()
        return
    x = x.reshape(-1, 3)[np.argsort(tags)]  # row i is node tag i + 1
    dim = 3 if len(gmsh.model.mesh.getElementTypes(3)) else 2
    (etype,) = gmsh.model.mesh.getElementTypes(dim)
    elements, nodes = gmsh.model.mesh.getElementsByType(etype)
    quality = gmsh.model.mesh.getElementQualities(elements, "minSICN")
    print(f"{len(elements)} elements, worst minSICN {quality.min():.2f}")
    print("bounding box", x.min(axis=0), x.max(axis=0))
    owner = {}
    if dim == 3:
        tets = nodes.reshape(len(elements), -1)[:, :4] - 1  # vertices first, also for order 2
        for i, f in enumerate(
            np.sort(tets[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]], axis=2)
        ):
            for face in map(tuple, f):
                owner[face] = -1 if face in owner else i  # -1: an interior face
    marked = set()
    for d, tag in gmsh.model.getPhysicalGroups():
        name = gmsh.model.getPhysicalName(d, tag)
        _, xg = gmsh.model.mesh.getNodesForPhysicalGroup(d, tag)
        xg = xg.reshape(-1, 3)
        line = f"dim {d} tag {tag:2d} {name:16s} {xg.min(axis=0).round(3)} to {xg.max(axis=0).round(3)}"
        if d == 2 and dim == 3:
            out = total = 0
            for entity in gmsh.model.getEntitiesForPhysicalGroup(d, tag):
                for t, tri in zip(*gmsh.model.mesh.getElements(2, entity)[::2]):
                    n = gmsh.model.mesh.getElementProperties(t)[3]
                    for corners in tri.reshape(-1, n)[:, :3] - 1:
                        face = tuple(sorted(corners))
                        marked.add(face)
                        if owner.get(face, -1) < 0:
                            continue  # a marked interface inside the mesh
                        a, b, c = x[corners]
                        centre = x[tets[owner[face]]].mean(axis=0)
                        out += np.dot(np.cross(b - a, c - a), a - centre) > 0
                        total += 1
            line += f", {out} of {total} boundary triangles point out of the volume"
        print(line)
    if dim == 3:
        boundary = {f for f, i in owner.items() if i >= 0}
        print(f"{len(boundary - marked)} of {len(boundary)} boundary triangles have no marker")
    gmsh.finalize()


check_mesh("results/lv.msh")  # the file to check
```

- For `slab_in_bath` with its default margins it reports 360 of 1448 boundary triangles without a
  marker, and "the mesh is empty" for a gmsh cylinder whose inner radius exceeds the outer. Before
  cardiac-geometries-core 1.7, `biv_ellipsoid(rv_offset_x=0.5)` gave 208 of 3114, and some RV offsets
  left out the `LV` marker altogether: check also that every marker you need is listed.
- Each marker's bounding box shows where it is: for the LV, `BASE` should lie in one plane, and
  `ENDOPT`/`EPIPT` at the apex.
- "0 of N point out of the volume" means the marker's triangles all point into the wall, as for
  `lv_ellipsoid` and the gmsh cylinders' inner walls (the numpy meshes point all out); tell the user if their solver takes normals from the
  triangles ([gotchas.md](gotchas.md)).
- Compare the bounding box with the dimensions: for the default flat-based LV it is x from -5 to
  20, y and z from -10 to 10 (to within the mesh: 9.994).
- Count only the volume's boundary: in `slab_in_bath` with side margins the slab's faces (`X0`, ...)
  are interfaces inside the mesh and still marked.
<!-- verified: the block run (gmsh 4.15.2) on lv_ellipsoid (0 of 382 ENDO out), biv_ellipsoid(rv_offset_x=0.5) (208 of 3114 with 1.6.0; 0 of 3114 with 1.7.0 and gmsh 4.14.0), lv_ellipsoid_flat_base(order=2) (0 of 1100, all out), cylinder (+ floor), cylinder_elliptical, cylinder_racetrack, cylinder_D_shaped, slab_in_bath(dx=0.05) (360 of 1448), lv_ellipsoid_2D, cylinder(inner_radius=20, outer_radius=15) (empty); 0.01-0.06 s each -->

## File formats and readers

gmsh writes format 4.1 with the markers as physical groups (names and tags). The file holds the
marked elements of every dimension: an LV's file also has the 2 apex points and the line elements
of `ENDORING`/`EPIRING`, which a simple reader must skip. For a reader that needs format 2.2, or
VTK:

```bash
gmsh results/lv.msh -save -format msh22 -o results/lv-v2.msh
gmsh results/lv.msh -save -format vtk -o results/lv.vtk
```

or, without the `gmsh` command, in Python:

```python
import gmsh

gmsh.initialize()
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.open("results/lv.msh")
gmsh.write("results/lv-v2.msh")
gmsh.finalize()
```

Readers:

- **meshio** reads format 4.1 (and 2.2). It makes one cell block per marker, with the tag in
  `cell_data["gmsh:physical"]` and the names in `field_data` (name to `[tag, dim]`):

  ```python
  import meshio
  import numpy as np

  mesh = meshio.read("results/slab.msh")
  names = {tuple(v): k for k, v in mesh.field_data.items()}  # (tag, dim) -> name
  for block, tags in zip(mesh.cells, mesh.cell_data["gmsh:physical"]):
      dim = 3 if block.type.startswith("tetra") else 2
      print(block.type, len(block.data), names[(tags[0], dim)])
  # The cells of the Niederer stimulus cube (1.5 mm at the origin), by their centroids
  tets = next(b.data for b in mesh.cells if b.type == "tetra")
  stimulus = np.all(mesh.points[tets].mean(axis=1) <= 1.5, axis=1)
  ```
- **dolfinx** 0.10 and later: `dolfinx.io.gmsh.read_from_msh(path, MPI.COMM_WORLD, 0, gdim=3)`
  returns the mesh with `cell_tags`, `facet_tags` and `physical_groups` (name to dim and tag).
  Earlier dolfinx has the same function in `dolfinx.io.gmshio`. For an LV or BiV with fibres, use
  cardiac-geometriesx instead, which reads these files for you.
<!-- verified: gmsh 4.15.2 CLI -save -format msh22 / vtk and the Python MshFileVersion block (header 2.2; scenario run 1: byte-identical, element types 15/1/2/4); the meshio block on slab.msh (6 triangle blocks X0..Z1, tetra Myocardium; 41 of 2713 tets in the cube at dx 1); meshio 5.3.5 read of slab.msh (cell_data gmsh:physical, field_data X0: [1, 2]); dolfinx 0.11 read_from_msh of lv_ellipsoid_flat_base.msh (cell_tags [8], facet_tags [5 6 7], physical_groups); dolfinx.io.gmshio in earlier versions not run here -->

## MPI

The functions run gmsh in serial and know nothing of MPI. Under `mpirun` every rank makes the same
mesh and writes the same file (the work done once per rank). Make it on rank 0 and wait, as
cardiac-geometriesx does:

```python
from mpi4py import MPI

import cardiac_geometries_core as cgc

comm = MPI.COMM_WORLD
if comm.rank == 0:
    cgc.slab(mesh_name="results/slab.msh", lx=20.0, ly=7.0, lz=3.0, dx=0.5)
comm.barrier()
```
<!-- verified: mpi_check.py with mpirun -n 2: both ranks meshed and wrote the same file (readable, 34,838 tets, in this run), and the rank-0 pattern; cardiac-geometriesx mesh.py calls cgc on rank 0 then comm.barrier() -->
