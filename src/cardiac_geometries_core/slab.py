import warnings
from pathlib import Path
import numpy as np

from . import utils


def slab(
    mesh_name: str | Path = "",
    lx: float = 20.0,
    ly: float = 7.0,
    lz: float = 3.0,
    dx: float = 1.0,
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
):
    """Create a slab mesh

    The faces are marked X0 (1), X1 (2), Y0 (3), Y1 (4), Z0 (5), Z1 (6) and the volume
    Myocardium (7).

    Parameters
    ----------
    mesh_name : str, optional
        Name of the mesh, by default ""
    lx : float, optional
        Length of the slab in x direction, by default 20.0
    ly : float, optional
        Length of the slab in y direction, by default 7.0
    lz : float, optional
        Length of the slab in z direction, by default 3.0
    dx : float, optional
        Characteristic length of the mesh, by default 1.0
    verbose : bool, optional
        If True, GMSH will print messages to the console, by default False
        (only used with mesh_backend="gmsh")
    order : int, optional
        Order of the mesh elements, by default 1. The numpy backend supports 1 and 2;
        mesh_backend="gmsh" also higher orders.
    cell_type : str, optional
        "tetrahedron" or "hexahedron", by default "tetrahedron"
    mesh_backend : str, optional
        "numpy" (no gmsh needed; the default) or "gmsh". Hexahedra need "numpy".

    Returns
    -------
    Path
        Path to the mesh file
    """
    cell_type, mesh_backend = utils.resolve_mesh_backend(
        cell_type, mesh_backend, default="numpy", tdim=3, order=order
    )
    if mesh_backend == "gmsh":
        return _slab_gmsh(mesh_name, lx, ly, lz, dx, verbose, order)

    from .structured import slab as structured_slab, write_msh

    mesh = structured_slab(lx=lx, ly=ly, lz=lz, dx=dx, cell_type=cell_type, order=order)
    return write_msh(mesh, utils.handle_mesh_name(mesh_name))


@utils.gmsh_session
def _slab_gmsh(
    mesh_name: str | Path,
    lx: float,
    ly: float,
    lz: float,
    dx: float,
    verbose: bool,
    order: int,
) -> Path:
    gmsh = utils.require_gmsh()
    path = utils.handle_mesh_name(mesh_name=mesh_name)
    if not verbose:
        gmsh.option.setNumber("General.Verbosity", 0)

    gmsh.model.add("Slab")
    gmsh.option.setNumber("Mesh.Optimize", 1)
    utils.enable_netgen_optimizer()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", dx)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", dx)

    gmsh.model.occ.addBox(0, 0, 0, lx, ly, lz)
    gmsh.model.occ.synchronize()

    volumes = gmsh.model.getEntities(dim=3)

    myo_marker = 7
    gmsh.model.addPhysicalGroup(volumes[0][0], [volumes[0][1]], myo_marker)
    gmsh.model.setPhysicalName(volumes[0][0], myo_marker, "Myocardium")

    surfaces = gmsh.model.occ.getEntities(dim=2)
    x0, x1, y0, y1, z0, z1 = 1, 2, 3, 4, 5, 6

    for surface in surfaces:
        com = gmsh.model.occ.getCenterOfMass(surface[0], surface[1])

        if np.allclose(com, [0, ly / 2, lz / 2]):
            # X = 0
            gmsh.model.addPhysicalGroup(surface[0], [surface[1]], x0)
            gmsh.model.setPhysicalName(surface[0], x0, "X0")
        elif np.allclose(com, [lx, ly / 2, lz / 2]):
            # X = lx
            gmsh.model.addPhysicalGroup(surface[0], [surface[1]], x1)
            gmsh.model.setPhysicalName(surface[0], x1, "X1")
        elif np.allclose(com, [lx / 2, 0, lz / 2]):
            # Y = 0
            gmsh.model.addPhysicalGroup(surface[0], [surface[1]], y0)
            gmsh.model.setPhysicalName(surface[0], y0, "Y0")
        elif np.allclose(com, [lx / 2, ly, lz / 2]):
            # Y = ly
            gmsh.model.addPhysicalGroup(surface[0], [surface[1]], y1)
            gmsh.model.setPhysicalName(surface[0], y1, "Y1")
        elif np.allclose(com, [lx / 2, ly / 2, 0]):
            # Z = 0
            gmsh.model.addPhysicalGroup(surface[0], [surface[1]], z0)
            gmsh.model.setPhysicalName(surface[0], z0, "Z0")
        elif np.allclose(com, [lx / 2, ly / 2, lz]):
            # Z = lz
            gmsh.model.addPhysicalGroup(surface[0], [surface[1]], z1)
            gmsh.model.setPhysicalName(surface[0], z1, "Z1")

        else:
            print("Wtf!")

    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(3)
    utils.set_order(order)

    gmsh.write(path.as_posix())

    return path


def slab_in_bath(
    mesh_name: str | Path = "",
    lx: float = 1.0,
    ly: float = 0.01,
    lz: float = 0.5,
    bx: float = 0.0,
    by: float = 0.0,
    bz: float = 0.1,
    dx: float = 0.001,
    verbose: bool = False,
    order: int = 1,
):
    """Create slab inside a bath

    .. deprecated:: 2.0
        ``slab_in_bath`` is deprecated and will be removed.

    Parameters
    ----------
    mesh_name : str, optional
        Name of output mesh file, by default ""
    lx : float, optional
        Length of the slab in x direction, by default 1.0
    ly : float, optional
        Length of the slab in y direction, by default 0.01
    lz : float, optional
        Length of the slab in z direction, by default 0.5
    bx : float, optional
        Length of the bath in x direction, by default 0.0
    by : float, optional
        Length of the bath in y direction, by default 0.0
    bz : float, optional
        Length of the bath in z direction, by default 0.1
    dx : float, optional
        Characteristic length of the mesh, by default 0.001
    verbose : bool, optional
        If True, GMSH will print messages to the console, by default False
    order : int, optional
        Order of the mesh elements, by default 1

    Returns
    -------
    Path
        Path to the mesh file
    """
    warnings.warn(
        "slab_in_bath is deprecated and will be removed", DeprecationWarning, stacklevel=2
    )
    return _slab_in_bath(
        mesh_name=mesh_name,
        lx=lx,
        ly=ly,
        lz=lz,
        bx=bx,
        by=by,
        bz=bz,
        dx=dx,
        verbose=verbose,
        order=order,
    )


@utils.gmsh_session
def _slab_in_bath(
    mesh_name: str | Path = "",
    lx: float = 1.0,
    ly: float = 0.01,
    lz: float = 0.5,
    bx: float = 0.0,
    by: float = 0.0,
    bz: float = 0.1,
    dx: float = 0.001,
    verbose: bool = False,
    order: int = 1,
):
    """The gmsh part of :func:`slab_in_bath`."""
    gmsh = utils.require_gmsh()
    path = utils.handle_mesh_name(mesh_name=mesh_name)
    if not verbose:
        gmsh.option.setNumber("General.Verbosity", 0)

    gmsh.model.add("SlabInBath")
    gmsh.option.setNumber("Mesh.Optimize", 1)
    utils.enable_netgen_optimizer()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", dx)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", dx)

    slab_id = gmsh.model.occ.addBox(0, 0, 0, lx, ly, lz)
    bath_id = gmsh.model.occ.addBox(
        -bx,
        -by,
        -bz,
        lx + 2 * bx,
        ly + 2 * by,
        lz + 2 * bz,
    )

    vol = gmsh.model.occ.fragment([(3, slab_id)], [(3, bath_id)])

    # gmsh.model.occ.fragment([(3, vol[0][-1])], [(3, bath_id)])

    gmsh.model.occ.synchronize()

    volumes = gmsh.model.getEntities(dim=3)

    for vol in volumes:
        if np.allclose(
            gmsh.model.occ.getCenterOfMass(vol[0], vol[1]),
            [lx / 2, ly / 2, lz / 2],
        ):
            myo_id = vol[1]
            break

    myo_marker = 13
    gmsh.model.addPhysicalGroup(3, [myo_id], myo_marker)
    gmsh.model.setPhysicalName(3, myo_marker, "Myocardium")

    bath_marker = 14
    bath_ids = [vol[1] for vol in volumes if vol[1] != myo_id]
    gmsh.model.addPhysicalGroup(3, bath_ids, bath_marker)
    gmsh.model.setPhysicalName(3, bath_marker, "Bath")

    surfaces = gmsh.model.occ.getEntities(dim=2)

    x0, x1, y0, y1, z0, z1 = 1, 2, 3, 4, 5, 6
    bx0, bx1, by0, by1, bz0, bz1 = 7, 8, 9, 10, 11, 12

    for surface in surfaces:
        com = gmsh.model.occ.getCenterOfMass(surface[0], surface[1])

        if np.allclose(com, [0, ly / 2, lz / 2]):
            marker = x0
            name = "X0"
        elif np.allclose(com, [lx, ly / 2, lz / 2]):
            marker = x1
            name = "X1"
        elif np.allclose(com, [lx / 2, 0, lz / 2]):
            marker = y0
            name = "y0"
        elif np.allclose(com, [lx / 2, ly, lz / 2]):
            marker = y1
            name = "Y1"
        elif np.allclose(com, [lx / 2, ly / 2, 0]):
            marker = z0
            name = "Z0"
        elif np.allclose(com, [lx / 2, ly / 2, lz]):
            marker = z1
            name = "Z1"
        elif np.allclose(com, [-bx, ly / 2, lz / 2]):
            marker = bx0
            name = "BathX0"
        elif np.allclose(com, [lx + bx, ly / 2, lz / 2]):
            marker = bx1
            name = "BathX1"
        elif np.allclose(com, [lx / 2, -by, lz / 2]):
            marker = by0
            name = "BathY0"
        elif np.allclose(com, [lx / 2, ly + by, lz / 2]):
            marker = by1
            name = "BathY1"
        elif np.allclose(com, [lx / 2, ly / 2, -bz]):
            marker = bz0
            name = "BathZ0"
        elif np.allclose(com, [lx / 2, ly / 2, lz + bz]):
            marker = bz1
            name = "BathZ1"

        else:
            print("Wtf!")
            continue

        print(surface, com, marker, name)
        gmsh.model.addPhysicalGroup(surface[0], [surface[1]], marker)
        gmsh.model.setPhysicalName(surface[0], marker, name)

    gmsh.model.geo.synchronize()

    # gmsh.option.setNumber("Mesh.SaveAll", 1)
    gmsh.model.mesh.generate(3)
    utils.set_order(order)

    gmsh.write(path.as_posix())

    return path
