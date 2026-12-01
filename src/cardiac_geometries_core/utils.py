import functools
import tempfile
import typing
import warnings
from pathlib import Path

import gmsh

T = typing.TypeVar("T")


def gmsh_session(func: typing.Callable[..., T]) -> typing.Callable[..., T]:
    """Run a geometry function in a gmsh session, and clean up even if it fails.

    If gmsh is not initialized, start it and finalize it afterwards, also when the
    function raises (otherwise later calls in the same process build into the
    half-built model). If the caller already has a gmsh session, leave it running:
    the function builds into a new model, which is removed afterwards, and the
    caller's current model is made current again. Options the function sets
    (mesh sizes, verbosity) stay set in the caller's session.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        started = not gmsh.isInitialized()
        if started:
            gmsh.initialize()
            previous = None
        else:
            previous = gmsh.model.getCurrent()
        try:
            return func(*args, **kwargs)
        finally:
            if started:
                if gmsh.isInitialized():
                    gmsh.finalize()
            elif gmsh.isInitialized() and gmsh.model.getCurrent() != previous:
                gmsh.model.remove()
                gmsh.model.setCurrent(previous)

    return wrapper


def has_netgen() -> bool:
    """Whether the running gmsh is built with the Netgen optimizer (gmsh must be initialized)."""
    return "Netgen" in gmsh.option.getString("General.BuildOptions").split()


def _warn_no_netgen() -> None:
    warnings.warn(
        "This gmsh is built without Netgen, so the mesh is not optimized with Netgen: its element "
        "quality may be lower, and it differs from the mesh a gmsh with Netgen makes. Check "
        "gmsh.option.getString('General.BuildOptions') for Netgen.",
        RuntimeWarning,
        stacklevel=3,
    )


def enable_netgen_optimizer() -> None:
    """Turn on gmsh's Netgen optimization after 3D meshing, or warn if gmsh has no Netgen."""
    if has_netgen():
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
    else:
        _warn_no_netgen()


def optimize_netgen() -> None:
    """Optimize the current mesh with Netgen, or warn if gmsh has no Netgen."""
    if has_netgen():
        gmsh.model.mesh.optimize("Netgen")
    else:
        _warn_no_netgen()


def handle_mesh_name(mesh_name: str | Path = "") -> Path:
    if mesh_name == "":
        fd, mesh_name = tempfile.mkstemp(suffix=".msh")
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
    if order < 1:
        raise ValueError(f"The order of the mesh must be at least 1, got {order}")
    if order == 1:
        return

    gmsh.model.mesh.setOrder(order)
    gmsh.model.mesh.optimize("HighOrder")
