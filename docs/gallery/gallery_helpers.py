"""Helpers for the geometry gallery pages.

Every page generates coarse meshes at docs-build time, reads them with meshio and shows
one row of linked, interactive pyvista views per generator, coloured by boundary marker.
"""

from __future__ import annotations

import contextlib
import html
import io
import inspect
import tempfile
import warnings
from pathlib import Path
from typing import Callable

import matplotlib
import meshio
import numpy as np
import pyvista as pv
from IPython.display import HTML, Markdown, display

pv.OFF_SCREEN = True
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=pv.PyVistaDeprecationWarning)
warnings.filterwarnings("ignore", message="Consider using IPython.display.IFrame")
# Offscreen-rendering fallbacks (no X server, no EGL) are logged by VTK; they are noise here.
pv.vtk_verbosity("off")

CASES_3D: list[tuple[str, str]] = [
    ("tetrahedron", "gmsh"),
    ("tetrahedron", "numpy"),
    ("hexahedron", "numpy"),
]
CASES_2D: list[tuple[str, str]] = [
    ("triangle", "gmsh"),
    ("triangle", "numpy"),
    ("quadrilateral", "numpy"),
]

HEX_NOTE = (
    "Hexahedra (quadrilaterals in 2D) need the numpy backend; "
    '`backend="gmsh"` with them is an error.'
)

_SHORT = {
    "tetrahedron": "tet",
    "hexahedron": "hex",
    "triangle": "triangle",
    "quadrilateral": "quad",
}

_CELL_TYPES = {
    3: {"tetra": pv.CellType.TETRA, "hexahedron": pv.CellType.HEXAHEDRON},
    2: {"triangle": pv.CellType.TRIANGLE, "quad": pv.CellType.QUAD},
    1: {"line": pv.CellType.LINE},
}


def _grid(mesh: meshio.Mesh, dim: int, with_markers: bool) -> pv.UnstructuredGrid:
    """Collect all cells of topological dimension ``dim`` into one pyvista grid."""
    names = {int(tag): name for name, (tag, tdim) in mesh.field_data.items() if int(tdim) == dim}
    cells: list[np.ndarray] = []
    types: list[np.ndarray] = []
    markers: list[str] = []
    physical = mesh.cell_data.get("gmsh:physical")
    for i, block in enumerate(mesh.cells):
        vtk_type = _CELL_TYPES[dim].get(block.type)
        if vtk_type is None:
            continue
        data = block.data
        n = data.shape[1]
        cells.append(np.hstack([np.full((len(data), 1), n), data]).ravel())
        types.append(np.full(len(data), vtk_type, dtype=np.uint8))
        if with_markers:
            tags = physical[i] if physical is not None else np.zeros(len(data), dtype=int)
            markers.extend(names.get(int(t), str(int(t))) for t in tags)
    grid = pv.UnstructuredGrid(np.concatenate(cells), np.concatenate(types), mesh.points)
    if with_markers:
        grid.cell_data["marker"] = np.array(markers)
    return grid


def _embed(plotter: pv.Plotter, height: int) -> HTML:
    """Export the plotter as a self-contained interactive (vtk.js) page in an iframe.

    A widget output would need a live kernel; this works on the static docs site.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "view.html"
        plotter.export_html(path)
        page = path.read_text()
    plotter.close()
    return HTML(
        f'<iframe srcdoc="{html.escape(page)}" '
        f'style="width: 100%; height: {height}px; border: none;"></iframe>'
    )


def load_mesh(path: Path, tdim: int) -> tuple[pv.UnstructuredGrid, pv.UnstructuredGrid]:
    """Read a gmsh file and return ``(cells, facets)``.

    ``cells`` holds the ``tdim``-dimensional cells and ``facets`` the ``tdim - 1``
    dimensional ones, with the name of their physical group in the cell array ``"marker"``.
    """
    mesh = meshio.read(path)
    return _grid(mesh, tdim, with_markers=False), _grid(mesh, tdim - 1, with_markers=True)


def _call(generator: Callable[..., Path], path: Path, cell_type, backend, kwargs) -> Path:
    params = inspect.signature(generator).parameters
    options = dict(kwargs)
    if "cell_type" in params:
        options.update(cell_type=cell_type, backend=backend)
    if "verbose" in params:
        options["verbose"] = False
    return generator(mesh_name=path, **options)


def show_row(
    generator: Callable[..., Path],
    cases: list[tuple[str, str]],
    *,
    tdim: int = 3,
    **kwargs,
) -> None:
    """Generate one mesh per ``(cell_type, backend)`` case and show them side by side.

    The views are linked, coloured by boundary marker name (the same name has the same
    colour in every view) and show the mesh edges. Generators without a ``cell_type``
    argument (the BiV) are called with ``kwargs`` only.
    """
    meshes = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for cell_type, backend in cases:
            path = Path(tmpdir) / f"{generator.__name__}_{cell_type}_{backend}.msh"
            # gmsh and meshio print progress and blank lines; keep them off the page.
            with contextlib.redirect_stdout(io.StringIO()):
                _call(generator, path, cell_type, backend, kwargs)
                meshes.append(load_mesh(path, tdim))

    names = sorted({str(n) for _, facets in meshes for n in facets.cell_data["marker"]})
    cmap = matplotlib.colormaps["tab10" if len(names) <= 10 else "tab20"]
    colours = {name: cmap(i % cmap.N)[:3] for i, name in enumerate(names)}

    plotter = pv.Plotter(shape=(1, len(cases)), window_size=(320 * len(cases), 360), border=False)
    for col, ((cell_type, backend), (cells, facets)) in enumerate(zip(cases, meshes)):
        plotter.subplot(0, col)
        plotter.add_text(f"{_SHORT[cell_type]} · {backend}", font_size=10)
        if tdim == 2:
            plotter.add_mesh(cells, color="lightgrey", show_edges=True)
        for name in names:
            part = facets.extract_cells(facets.cell_data["marker"] == name)
            if part.n_cells == 0:
                continue
            plotter.add_mesh(
                part,
                color=colours[name],
                show_edges=tdim == 3,
                line_width=4 if tdim == 2 else 1,
                label=name,
            )
        if tdim == 2:
            plotter.view_xy()
        if col == len(cases) - 1:
            plotter.add_legend(bcolor="white", face="rectangle", size=(0.3, 0.3), loc="lower right")
    plotter.link_views()
    display(_embed(plotter, height=360))

    if any(ct in ("hexahedron", "quadrilateral") for ct, _ in cases):
        display(Markdown(HEX_NOTE))
