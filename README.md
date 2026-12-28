# Cardiac geometries core

Gmsh files for caridac geometries

Source code : https://github.com/ComputationalPhysiology/cardiac-geometries-core


## Install
You can install the package with pip
```
python3 -m pip install cardiac-geometries-core
```
This installs the numpy backend only, which needs no gmsh. To use gmsh as well (the default backend of the LV ellipsoids, the BiV, `mesh_backend="gmsh"`), install the `gmsh` extra
```
python3 -m pip install "cardiac-geometries-core[gmsh]"
```
or you can just run a container without any installation, i.e
```
docker run --rm -w /home/shared -v $PWD:/home/shared -it ghcr.io/computationalphysiology/cardiac-geometries-core:latest
```
For example the following command will create an lv ellipsoid and save it to a file called `lv-mesh.msh`
```
docker run --rm -w /home/shared -v $PWD:/home/shared -it ghcr.io/computationalphysiology/cardiac-geometries-core:latest lv-ellipsoid lv-mesh.msh
```

### AI agent skill

cardiac-geometries-core ships an [agent skill](https://agentskills.io) that helps you make
idealised cardiac meshes: it checks your environment (including gmsh), asks what the mesh is for
and which shape, dimensions, unit, resolution and markers you need, proposes the function and the
way to run it, and builds and checks the mesh.

- **Claude Code:** `/plugin marketplace add ComputationalPhysiology/cardiac-geometries-core` then
  `/plugin install cardiac-geometries-core@cardiac-geometries-core`
- **Other agents** (Codex, Gemini CLI, GitHub Copilot, Cursor, OpenCode, ...):
  `npx skills add ComputationalPhysiology/cardiac-geometries-core --skill cardiac-geometries-core-meshing`
- **Manually:** copy [`plugins/cardiac-geometries-core/skills/cardiac-geometries-core-meshing`](https://github.com/ComputationalPhysiology/cardiac-geometries-core/tree/main/plugins/cardiac-geometries-core/skills/cardiac-geometries-core-meshing)
  into your agent's skills directory (e.g. `~/.claude/skills/`).

See the section "Using cardiac-geometries-core with an AI agent" below.

## Hexahedral meshes and the backend
Every 3D generator except `slab_in_bath` takes a `cell_type` (`"tetrahedron"`, the default, or `"hexahedron"`; `"quadrilateral"` or `"triangle"` for `lv_ellipsoid_2D`) and a `mesh_backend` (`"numpy"` or `"gmsh"`), with `--cell-type` (`tet` or `hex`) and `--mesh-backend` on the command line. For example, a structured hexahedral LV
```
geo lv-ellipsoid lv-hex.msh --cell-type hex
```
The numpy backend builds structured meshes without gmsh (orders 1 and 2). Asking for hexahedra selects it, and asking for hexahedra together with `mesh_backend="gmsh"` is an error. The backend each generator uses by default:

| Generator | Default backend | Other |
|---|---|---|
| `slab` | numpy | gmsh with `mesh_backend="gmsh"` |
| `cylinder`, `cylinder_elliptical`, `cylinder_racetrack`, `cylinder_D_shaped`, `cylinder_cut` | numpy | gmsh with `mesh_backend="gmsh"` |
| `lv_ellipsoid`, `lv_ellipsoid_flat_base`, `prolate_lv_ellipsoid`, `prolate_lv_ellipsoid_flat_base`, `create_benchmark_geometry_land15` | gmsh | numpy with `mesh_backend="numpy"` (or `cell_type="hexahedron"`) |
| `lv_ellipsoid_2D` | gmsh | numpy with `mesh_backend="numpy"` (or `cell_type="quadrilateral"`) |
| `biv_ellipsoid` | gmsh | numpy with `mesh_backend="numpy"` (or `cell_type="hexahedron"`) |

`slab_in_bath` is deprecated and will be removed.

The building blocks of the numpy backend are public for downstream mesh builders: `cardiac_geometries_core.structured.assemble` and `Block` merge blocks of hexahedra into one conforming mesh, and `check_conforming`, `check_facets_outward`, `scaled_jacobians`, `corner_scaled_jacobians` and `jacobian_determinants` check the result. `lv_surface_blocks` gives the blocks of the LV layout (4 wall blocks and an O-grid apex cap) between any two surfaces given as maps `(t, theta) -> points`, for example surfaces fitted to data. `biv_surface_blocks` gives the blocks of the BiV layout (the LV wall, the RV free wall and the junction between them, with a flat base) from two LV surface maps, the RV's inner and outer surfaces as ray casts, and the two curves on the LV epicardium where the RV cavity and the RV's outer wall meet it.

## Higher order meshes
All geometries can be created with elements of higher order, using the `--order` option on the command line or the `order` argument in python, e.g
```
geo lv-ellipsoid --order 2 lv-mesh.msh
```
The nodes of the higher order elements are placed on the geometry, so that curved boundaries are represented by curved elements.

## Using cardiac-geometries-core with an AI agent

The `cardiac-geometries-core-meshing` skill (installed as above) turns a coding agent into a guide
for making idealised cardiac meshes. It

- checks that cardiac-geometries-core and gmsh are installed, and that gmsh has the OpenCASCADE
  kernel the slabs, the BiV and the cylinders need, and lists the ways to install gmsh (pip,
  conda-forge, Docker);
- asks you, one question at a time, what the mesh is for and what will read it, the shape, its
  dimensions and unit, the resolution, the markers you need and the element order;
- proposes alternatives (which LV or cylinder function, Python or the `geo` command, this package
  or cardiac-geometriesx for dolfinx meshes with fibres) and recommends one;
- writes a script or command with every dimension explicit, then checks the markers (that every
  boundary triangle has one), the bounding box, the element count and quality;
- knows the common pitfalls (Python and `geo` defaults that differ and imply different units, the
  long axis along x for the LV and z for the BiV, surfaces a slab in a bath leaves unmarked);
- points to the skills of the related packages (cardiac-geometriesx, ukb-atlas, fenicsx-ldrb,
  cardiac-coordinates and fenicsx-warp) when the task moves there;
- never installs anything without asking.

Describe what you want, for example

> Make a coarse LV ellipsoid mesh in mm that I can open in my own solver

and the agent loads the skill on its own; or invoke it explicitly
(`/cardiac-geometries-core:cardiac-geometries-core-meshing` in Claude Code,
`/cardiac-geometries-core-meshing` if you copied the folder). Update it with
`/plugin marketplace update cardiac-geometries-core` or `npx skills update`.

## Authors
Henrik Finsberg (henriknf@simula.no)

## License
MIT
