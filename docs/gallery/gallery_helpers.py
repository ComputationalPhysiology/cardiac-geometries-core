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
import matplotlib.colors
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
    '`mesh_backend="gmsh"` with them is an error.'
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


def _embed(plotter: pv.Plotter, height: int, title: str) -> str:
    """Export the plotter as a self-contained interactive (vtk.js) page in an iframe.

    A widget output would need a live kernel; this works on the static docs site.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "view.html"
        plotter.export_html(path)
        page = path.read_text()
    plotter.close()
    return (
        f'<iframe title="{html.escape(title)}" srcdoc="{html.escape(page)}" '
        f'style="width: 100%; height: {height}px; border: none;"></iframe>'
    )


def _row_html(titles: list[str], view: str, colours: dict[str, tuple]) -> str:
    """Panel titles above the views and a marker legend below them.

    They are plain HTML because the vtk.js export drops text and legend actors.
    """
    columns = f"grid-template-columns: repeat({len(titles)}, 1fr);"
    header = "".join(f'<div style="text-align: center;">{html.escape(t)}</div>' for t in titles)
    swatches = "".join(
        '<span style="margin-right: 1.2em; white-space: nowrap;">'
        f'<span style="display: inline-block; width: 0.9em; height: 0.9em; '
        f"background: {matplotlib.colors.to_hex(c)}; vertical-align: middle; "
        f'margin-right: 0.3em;"></span>{html.escape(name)}</span>'
        for name, c in colours.items()
    )
    return (
        '<div class="gallery-row">'
        f'<div class="gallery-titles" style="display: grid; {columns} font-weight: bold;">'
        f"{header}</div>{view}"
        f'<div class="gallery-legend" style="text-align: center;">{swatches}</div></div>'
    )


def load_mesh(path: Path, tdim: int) -> tuple[pv.UnstructuredGrid, pv.UnstructuredGrid]:
    """Read a gmsh file and return ``(cells, facets)``.

    ``cells`` holds the ``tdim``-dimensional cells and ``facets`` the ``tdim - 1``
    dimensional ones, with the name of their physical group in the cell array ``"marker"``.
    """
    mesh = meshio.read(path)
    return _grid(mesh, tdim, with_markers=False), _grid(mesh, tdim - 1, with_markers=True)


def _call(generator: Callable[..., Path], path: Path, cell_type, mesh_backend, kwargs) -> Path:
    params = inspect.signature(generator).parameters
    options = dict(kwargs)
    if "cell_type" in params:
        options.update(cell_type=cell_type, mesh_backend=mesh_backend)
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
    """Generate one mesh per ``(cell_type, mesh_backend)`` case and show them side by side.

    The views are linked, coloured by boundary marker name (the same name has the same
    colour in every view) and show the mesh edges. Generators without a ``cell_type``
    argument (the BiV) are called with ``kwargs`` only.
    """
    meshes = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for cell_type, mesh_backend in cases:
            path = Path(tmpdir) / f"{generator.__name__}_{cell_type}_{mesh_backend}.msh"
            # gmsh and meshio print progress and blank lines; keep them off the page.
            with contextlib.redirect_stdout(io.StringIO()):
                _call(generator, path, cell_type, mesh_backend, kwargs)
                meshes.append(load_mesh(path, tdim))

    names = sorted({str(n) for _, facets in meshes for n in facets.cell_data["marker"]})
    cmap = matplotlib.colormaps["tab10" if len(names) <= 10 else "tab20"]
    colours = {name: cmap(i % cmap.N)[:3] for i, name in enumerate(names)}

    plotter = pv.Plotter(shape=(1, len(cases)), window_size=(320 * len(cases), 360), border=False)
    for col, ((cell_type, mesh_backend), (cells, facets)) in enumerate(zip(cases, meshes)):
        plotter.subplot(0, col)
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
            )
        if tdim == 2:
            plotter.view_xy()
    plotter.link_views()
    titles = [f"{_SHORT[cell_type]} · {mesh_backend}" for cell_type, mesh_backend in cases]
    view = _embed(plotter, height=360, title=f"{generator.__name__}: " + ", ".join(titles))
    display(HTML(_row_html(titles, view, colours)))

    if any(ct in ("hexahedron", "quadrilateral") for ct, _ in cases):
        display(Markdown(HEX_NOTE))
