import functools
import os
import sys
import tempfile
import types
import typing
import warnings
from pathlib import Path

T = typing.TypeVar("T")


def gmsh_missing_message(alternative: typing.Optional[str] = None) -> str:
    """The message for a missing gmsh: how to install it, and ``alternative`` (how to ask for
    the numpy backend, e.g. 'mesh_backend="numpy"') when the numpy backend can make the mesh too."""
    message = (
        "This needs gmsh, which is not installed. "
        'Install it with: pip install "cardiac-geometries-core[gmsh]"'
    )
    if alternative is not None:
        message += f", or use {alternative} (structured meshes, no gmsh needed)"
    return message


class GmshNotInstalledError(ImportError):
    """gmsh is needed but not installed.

    ``numpy_alternative`` says whether the numpy backend could make the mesh instead; the message
    then suggests ``mesh_backend="numpy"`` (the command line suggests ``--mesh-backend numpy``)."""

    def __init__(self, numpy_alternative: bool = False):
        self.numpy_alternative = numpy_alternative
        super().__init__(
            gmsh_missing_message('mesh_backend="numpy"' if numpy_alternative else None), name="gmsh"
        )


def require_gmsh(numpy_alternative: bool = False) -> types.ModuleType:
    """Return the gmsh module, or raise a :class:`GmshNotInstalledError` saying how to install
    it, and, if ``numpy_alternative``, that ``mesh_backend="numpy"`` needs no gmsh."""
    try:
        import gmsh
    except ImportError as e:
        raise GmshNotInstalledError(numpy_alternative) from e
    return gmsh


MESH_BACKENDS = ("numpy", "gmsh")
_CELL_TYPES = {
    3: {"tetrahedron": "tetrahedron", "hexahedron": "hexahedron"},
    2: {
        "tetrahedron": "triangle",
        "triangle": "triangle",
        "hexahedron": "quadrilateral",
        "quadrilateral": "quadrilateral",
    },
}


def resolve_mesh_backend(
    cell_type: str,
    mesh_backend: typing.Optional[str],
    default: str,
    tdim: int,
    order: int = 1,
) -> typing.Tuple[str, str]:
    """Check a generator's ``cell_type`` and ``mesh_backend`` and fill in the default backend.

    Parameters
    ----------
    cell_type : str
        "tetrahedron" or "hexahedron". In 2D (``tdim=2``) also "triangle" or "quadrilateral";
        the 3D names mean their 2D counterparts.
    mesh_backend : str, optional
        "numpy" or "gmsh"; None means ``default``.
    default : str
        The backend to use when ``mesh_backend`` is None, except for hexahedra (quadrilaterals),
        which always use "numpy" then.
    tdim : int
        Dimension of the mesh, 2 or 3.
    order : int, optional
        Order of the mesh elements. The numpy backend makes orders 1 and 2 only.

    Returns
    -------
    tuple
        The cell type for ``tdim`` ("tetrahedron" / "hexahedron", or "triangle" /
        "quadrilateral") and the backend ("numpy" or "gmsh").

    Raises
    ------
    ValueError
        On any other value (the message lists the allowed ones), on hexahedra
        (quadrilaterals) with gmsh, and on an order other than 1 or 2 with numpy.
    GmshNotInstalledError
        When the backend is gmsh and gmsh is not installed (an ImportError).
    """
    cell_types = _CELL_TYPES[tdim]
    if cell_type not in cell_types:
        raise ValueError(f"cell_type must be one of {sorted(cell_types)}, got {cell_type!r}")
    resolved = cell_types[cell_type]
    if mesh_backend is None:  # only numpy makes hexahedra (quadrilaterals)
        mesh_backend = "numpy" if resolved in ("hexahedron", "quadrilateral") else default
    if mesh_backend not in MESH_BACKENDS:
        raise ValueError(f"mesh_backend must be one of {list(MESH_BACKENDS)}, got {mesh_backend!r}")
    if mesh_backend == "gmsh" and resolved in ("hexahedron", "quadrilateral"):
        raise ValueError(
            f"cell_type={cell_type!r} needs mesh_backend='numpy': gmsh makes only simplices here"
        )
    if mesh_backend == "numpy" and order not in (1, 2):
        raise ValueError(
            f"The numpy backend makes elements of order 1 or 2, got order={order}; "
            "mesh_backend='gmsh' supports higher orders"
        )
    if mesh_backend == "gmsh":  # fail here, where we know the numpy backend is an alternative
        require_gmsh(numpy_alternative=order in (1, 2))
    return resolved, mesh_backend


def gmsh_session(func: typing.Callable[..., T]) -> typing.Callable[..., T]:
    """Run a geometry function in a gmsh session, and clean up even if it fails.

    If gmsh is not initialized, start it and finalize it afterwards, also when the
    function raises (otherwise later calls in the same process build into the
    half-built model). If the caller already has a gmsh session, leave it running
    as it was: the function runs with gmsh's default options and builds into a new
    model; afterwards that model is removed, the caller's current model is made
    current again, and the caller's options are restored.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        gmsh = require_gmsh()
        if not gmsh.isInitialized():
            gmsh.initialize()
            try:
                return func(*args, **kwargs)
            finally:
                if gmsh.isInitialized():
                    gmsh.finalize()

        with tempfile.TemporaryDirectory() as tmp:
            options = _save_options(Path(tmp) / "caller.opt")
            models = gmsh.model.list()
            current = gmsh.model.getCurrent()
            try:
                return func(*args, **kwargs)
            finally:
                if gmsh.isInitialized():
                    _remove_new_models(models, current)
                    _restore_options(options)

    return wrapper


class _SavedOptions(typing.NamedTuple):
    path: Path
    verbosity: float


def _save_options(path: Path) -> _SavedOptions:
    """Save the session's options, then reset them to gmsh's defaults.

    gmsh writes only the options that differ from their defaults, so restoring
    them means resetting to the defaults and reading the file back. The settings
    of the session itself (terminal output, what to do on errors) are kept, as
    gmsh.initialize sets them.
    """
    gmsh = require_gmsh()
    verbosity = gmsh.option.getNumber("General.Verbosity")
    terminal = gmsh.option.getNumber("General.Terminal")
    abort_on_error = gmsh.option.getNumber("General.AbortOnError")
    gmsh.write(path.as_posix())
    gmsh.option.restoreDefaults()
    gmsh.option.setNumber("General.Terminal", terminal)
    gmsh.option.setNumber("General.AbortOnError", abort_on_error)
    return _SavedOptions(path, verbosity)


def _restore_options(saved: _SavedOptions) -> None:
    gmsh = require_gmsh()
    gmsh.option.restoreDefaults()
    gmsh.option.setNumber("General.Verbosity", 0)  # don't log reading the file
    gmsh.merge(saved.path.as_posix())
    gmsh.option.setNumber("General.Verbosity", saved.verbosity)


def _remove_new_models(models: list[str], current: str) -> None:
    """Remove the models added since `models` was listed, and make `current` current again.

    gmsh adds new models at the end of its list and makes them current, and
    allows several models with the same name, so the new models are found by
    their number, not their name.
    """
    gmsh = require_gmsh()
    while len(gmsh.model.list()) > len(models):
        gmsh.model.remove()
    # remove() makes the last model current. With a unique name, setCurrent finds
    # the caller's model; with several models of that name, gmsh can't tell them apart.
    if gmsh.model.list().count(current) == 1:
        gmsh.model.setCurrent(current)


def has_netgen() -> bool:
    """Whether the running gmsh is built with the Netgen optimizer (gmsh must be initialized)."""
    gmsh = require_gmsh()
    return "Netgen" in gmsh.option.getString("General.BuildOptions").split()


def _stacklevel_outside_package() -> int:
    """The stacklevel that points a warning at the first caller outside this package."""
    package = Path(__file__).parent
    level = 1
    frame: types.FrameType | None = sys._getframe(1)
    while frame is not None and Path(frame.f_code.co_filename).parent == package:
        frame = frame.f_back
        level += 1
    return level


def _warn_no_netgen() -> None:
    warnings.warn(
        "This gmsh is built without Netgen, so the mesh is not optimized with Netgen: its element "
        "quality may be lower, and it differs from the mesh a gmsh with Netgen makes. Check "
        "gmsh.option.getString('General.BuildOptions') for Netgen.",
        RuntimeWarning,
        stacklevel=_stacklevel_outside_package(),
    )


def enable_netgen_optimizer() -> None:
    """Turn on gmsh's Netgen optimization after 3D meshing, or warn if gmsh has no Netgen."""
    gmsh = require_gmsh()
    if has_netgen():
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
    else:
        _warn_no_netgen()


def optimize_netgen() -> None:
    """Optimize the current mesh with Netgen, or warn if gmsh has no Netgen."""
    gmsh = require_gmsh()
    if has_netgen():
        gmsh.model.mesh.optimize("Netgen")
    else:
        _warn_no_netgen()


def handle_mesh_name(mesh_name: str | Path = "") -> Path:
    if mesh_name == "":
        fd, mesh_name = tempfile.mkstemp(suffix=".msh")
        os.close(fd)
    return Path(mesh_name).with_suffix(".msh")


def set_order(order: int) -> None:
    """Set the order of the mesh in the current gmsh model.

    The nodes added for orders higher than one are placed on the geometry, so
    curved boundaries are represented by curved elements. Elements that this
    distorts too much are then untangled by the high order optimizer.

    Parameters
    ----------
    order : int
        Order of the mesh elements
    """
    gmsh = require_gmsh()
    if order < 1:
        raise ValueError(f"The order of the mesh must be at least 1, got {order}")
    if order == 1:
        return

    gmsh.model.mesh.setOrder(order)
    gmsh.model.mesh.optimize("HighOrder")
