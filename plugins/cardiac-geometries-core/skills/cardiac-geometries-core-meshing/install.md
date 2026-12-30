# Installing cardiac-geometries-core and gmsh

The package itself is pure Python (dependencies: numpy, rich-click). Since 2.0 gmsh is an optional
extra: the numpy backend, the default for the slab and the cylinders and the only one that makes
hexahedra, needs no gmsh. The LV ellipsoids' default backend, the BiV and `mesh_backend="gmsh"` need it,
and without it they raise `GmshNotInstalledError` (an `ImportError`) that says how to install it,
and, where the numpy backend can make the mesh, to pass `mesh_backend="numpy"` (`--mesh-backend numpy` on the
command line) instead. What can go wrong is gmsh: which build you get, and whether it has the
features the package uses. Ask before installing anything.

## pip

```bash
python -m pip install cardiac-geometries-core          # numpy backend only
python -m pip install "cardiac-geometries-core[gmsh]"  # with gmsh
```

The `[gmsh]` extra installs gmsh from PyPI, where gmsh 4.15.2 has wheels for Linux on x86_64, macOS (Intel
and Apple silicon) and Windows only, and no source distribution. On Linux on ARM (`aarch64`, for
example a Docker container on an Apple silicon Mac) pip stops with "No matching distribution found
for gmsh"; use conda or Docker there, or install without the extra and use the numpy backend.
<!-- verified: a clean venv on Linux aarch64: `pip install cardiac-geometries-core` -> ResolutionImpossible, `pip install gmsh` -> "from versions: none"; PyPI JSON for gmsh 4.15.2 lists macosx_10_15_x86_64, macosx_12_0_arm64, manylinux_2_24_x86_64, win_amd64 -->

## conda

conda-forge has gmsh for Linux (x86_64, aarch64, ppc64le), macOS and Windows. Install the Python
API from conda-forge first, then the package with pip:

```bash
conda install -c conda-forge python-gmsh
python -m pip install "cardiac-geometries-core[gmsh]"
```

conda-forge's `python-gmsh` registers itself as the distribution `gmsh`, so pip keeps it and does
not fetch gmsh from PyPI. Its gmsh is built against OpenCASCADE; check `General.BuildOptions` as in
SKILL.md Step 1.
<!-- verified (read, not run: conda is not available here): conda-forge gmsh 4.15.2 builds for linux-64, linux-aarch64, linux-ppc64le, osx-64, osx-arm64, win-64 (anaconda.org API); gmsh-feedstock install_python.sh writes gmsh-<version>.dist-info/METADATA and its test checks importlib.metadata.version('gmsh'); occt is a host and run requirement -->

## Docker

The package's image has gmsh and the `geo` command as its entry point:

```bash
docker run --rm -v "$PWD":/home/shared -w /home/shared ghcr.io/computationalphysiology/cardiac-geometries-core:latest lv-ellipsoid lv.msh
```

For Python inside the image, override the entry point (`--entrypoint python3`). The image is based
on dolfinx's `stable` image and uses its gmsh. dolfinx's images include gmsh built from source with OpenCASCADE (dolfinx's
`docker/Dockerfile.test-env` is a reference recipe: OpenCASCADE built first, then gmsh with
`-DENABLE_OCC_CAF=1 -DENABLE_OPENMP=1 -DENABLE_FLTK=1`), so `pip install cardiac-geometries-core` in a
dolfinx container uses that gmsh.
<!-- verified (read, not run: no docker here): the repository's Dockerfile (FROM dolfinx:stable, ENTRYPOINT ["geo"]) and README; dolfinx main docker/Dockerfile.test-env (GMSH_VERSION=4_15_2, OCCT_VERSION=7_9_3, cmake flags quoted); this environment is a dolfinx 0.11 image whose gmsh 4.15.2 build options include OpenCASCADE -->

## gmsh versions

- Meshes differ between gmsh versions: the same call can give another number of elements and other
  node positions, so name the gmsh version with a mesh, and remake rather than mix meshes from two
  versions in one study. The same gmsh can also give slightly different counts on another platform
  (about 1% between Linux arm64 and x86_64). The numbers in [meshes.md](meshes.md) are for gmsh
  4.15.2 on Linux arm64.
- A gmsh built without Netgen makes meshes that are not optimized with Netgen: cardiac-geometries-core
  1.7.0 and later warn and carry on, earlier versions raise ([gotchas.md](gotchas.md)). Look for
  `Netgen` in `General.BuildOptions`; Debian's `python3-gmsh` leaves it out.
- A gmsh built without OpenCASCADE cannot make the slabs, the BiV or the cylinders with gmsh (they
  use gmsh's OpenCASCADE kernel; `slab`, `cylinder` and `cylinder_elliptical` need no gmsh with
  their default `mesh_backend="numpy"`); the LV ellipsoids use only gmsh's built-in kernel. Debian and Ubuntu
  packages and other distributions' builds vary in which features they include: check
  `General.BuildOptions`.
- A gmsh with a graphical interface needs X11 and OpenGL libraries at run time even when no window
  opens. If `import gmsh` fails with a missing library such as `libGLU.so.1`, install the
  distribution's OpenGL and X libraries, or use conda or Docker.
<!-- verified: gmsh 4.15.2 here (source build, dolfinx image): General.BuildOptions lists OpenCASCADE, Netgen, Fltk, OpenGL; ldd of libgmsh.so lists libGLU, libXrender, libXcursor, libXft, libXinerama, libfltk; the OpenCASCADE use per module from the source (occ calls in slab.py, biv_ellipsoid.py, cylinder.py; geo calls only in lv_ellipsoid.py). That meshes differ between versions is the maintainer's experience. 2,808 vs 2,838 tets for the same lv_ellipsoid call with gmsh 4.15.2 on Linux arm64 and in the repository's CI on Linux x86_64. Debian's python3-gmsh 4.14.0 lists no Netgen. The missing-library failure was not reproduced. -->

## Checking the install

```bash
python -c "import importlib.metadata as m; print(m.version('cardiac-geometries-core'))"
python -c "import gmsh; print(gmsh.__version__)"   # only if you need gmsh
geo --version
geo slab --lx 4 --ly 2 --lz 1 --dx 1 check.msh
```

The package has no `__version__`; ask the installed metadata, or check by feature (Step 1 in
SKILL.md).
