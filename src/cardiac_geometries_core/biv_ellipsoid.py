import logging

from pathlib import Path

from . import utils

logger = logging.getLogger(__name__)


def _points_on_surface(tag: int) -> list[tuple[float, float, float]]:
    """Points inside a surface (inside its trimming curves), on a grid in its parametric space."""
    gmsh = utils.require_gmsh()
    lower, upper = gmsh.model.getParametrizationBounds(2, tag)
    for n in (5, 15, 45):
        points = []
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                uv = [
                    lower[0] + (upper[0] - lower[0]) * i / (n + 1),
                    lower[1] + (upper[1] - lower[1]) * j / (n + 1),
                ]
                if gmsh.model.isInside(2, tag, uv, parametric=True):
                    points.append(tuple(gmsh.model.getValue(2, tag, uv)))
        if points:
            return points
    raise RuntimeError(f"Found no point inside surface {tag}")


def _level(point, center, radii) -> float:
    """The ellipsoid's level set: 1 on its surface, less than 1 inside it."""
    return sum(((point[i] - center[i]) / radii[i]) ** 2 for i in range(3))


def _classify_point(
    point,
    *,
    base_cut_z,
    length,
    lv_center,
    lv_r_inner,
    lv_r_outer,
    rv_center,
    rv_r_inner,
    rv_r_outer,
    tol: float = 1e-2,
) -> str:
    """The BiV surface a point lies on: the base plane, or the closest of the four ellipsoids."""
    if abs(point[2] - base_cut_z) <= 1e-6 * length:
        return "BASE"
    distance = {
        "LV_ENDOCARDIUM": abs(_level(point, lv_center, lv_r_inner) - 1),
        "RV_ENDOCARDIUM": abs(_level(point, rv_center, rv_r_inner) - 1),
        "LV_OUTER": abs(_level(point, lv_center, lv_r_outer) - 1),
        "RV_EPICARDIUM": abs(_level(point, rv_center, rv_r_outer) - 1),
    }
    category = min(distance, key=lambda k: distance[k])
    if distance[category] > tol:
        raise RuntimeError(f"Point {point} lies on none of the BiV surfaces")
    if category == "LV_OUTER":
        # The LV's outer surface inside the RV is the septum's RV side, outside it the LV epicardium
        inside_rv = _level(point, rv_center, rv_r_outer) < 1
        return "RV_ENDOCARDIUM" if inside_rv else "LV_EPICARDIUM"
    return category


def biv_ellipsoid(
    mesh_name: str | Path = "",
    char_length: float = 0.4,  # cm
    base_cut_z: float = 1.0,
    box_size: float = 20.0,  # Size of the cutting box
    rv_wall_thickness: float = 0.4,  # cm
    lv_wall_thickness: float = 0.5,  # cm
    rv_offset_x: float = 1.0,
    lv_radius_x: float = 2.2,
    lv_radius_y: float = 2.2,
    lv_radius_z: float = 4.5,
    rv_radius_x: float = 3.2,
    rv_radius_y: float = 2.3,
    rv_radius_z: float = 4.3,
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Path:
    """Create an idealized BiV geometry

    Parameters
    ----------
    mesh_name : str | Path, optional
        Path to the mesh, by default ""
    char_length : float, optional
        Characteristic length for mesh generation, by default 0.4
    box_size : float, optional
        Size of the cutting box, by default 20.0
    base_cut_z : float, optional
        Z-coordinate at which to cut the base, by default 1.0
    rv_wall_thickness : float, optional
        Thickness of the right ventricular wall, by default 0.4
    lv_wall_thickness : float, optional
        Thickness of the left ventricular wall, by default 0.5
    rv_offset_x : float, optional
        X-offset of the right ventricle center from the origin, by default 1.0
    lv_radius_x : float, optional
        Radius of the left ventricle in the x-direction, by default 2.2
    lv_radius_y : float, optional
        Radius of the left ventricle in the y-direction, by default 2.2
    lv_radius_z : float, optional
        Radius of the left ventricle in the z-direction, by default 4.5
    rv_radius_x : float, optional
        Radius of the right ventricle in the x-direction, by default 3.2
    rv_radius_y : float, optional
        Radius of the right ventricle in the y-direction, by default 2.3
    rv_radius_z : float, optional
        Radius of the right ventricle in the z-direction, by default 4.3
    verbose : bool, optional
        Whether to print verbose output from gmsh, by default False
        (only used with mesh_backend="gmsh")
    order : int, optional
        Order of the mesh elements, by default 1. The numpy backend supports 1 and 2;
        mesh_backend="gmsh" also higher orders.
    cell_type : str, optional
        "tetrahedron" or "hexahedron", by default "tetrahedron"
    mesh_backend : str, optional
        "gmsh" (unstructured tetrahedra; the default) or "numpy" (structured, no gmsh
        needed). Hexahedra need "numpy". The numpy backend uses ``char_length`` as its cell
        size and ignores ``box_size``; it needs the RV to fit its layout (see
        :func:`cardiac_geometries_core.structured.biv_ellipsoid`).

    Returns
    -------
    Path
        Path to the generated mesh file.

    Raises
    ------
    RuntimeError
        If mesh generation fails.
    ValueError
        With mesh_backend="numpy", if the dimensions are bad or the RV does not fit the layout.
    """
    cell_type, mesh_backend = utils.resolve_mesh_backend(
        cell_type, mesh_backend, default="gmsh", tdim=3, order=order
    )
    if mesh_backend == "gmsh":
        return _biv_ellipsoid_gmsh(
            mesh_name=mesh_name,
            char_length=char_length,
            base_cut_z=base_cut_z,
            box_size=box_size,
            rv_wall_thickness=rv_wall_thickness,
            lv_wall_thickness=lv_wall_thickness,
            rv_offset_x=rv_offset_x,
            lv_radius_x=lv_radius_x,
            lv_radius_y=lv_radius_y,
            lv_radius_z=lv_radius_z,
            rv_radius_x=rv_radius_x,
            rv_radius_y=rv_radius_y,
            rv_radius_z=rv_radius_z,
            verbose=verbose,
            order=order,
        )

    from .structured import biv_ellipsoid as structured_biv_ellipsoid, write_msh

    mesh = structured_biv_ellipsoid(
        char_length=char_length,
        base_cut_z=base_cut_z,
        rv_wall_thickness=rv_wall_thickness,
        lv_wall_thickness=lv_wall_thickness,
        rv_offset_x=rv_offset_x,
        lv_radius_x=lv_radius_x,
        lv_radius_y=lv_radius_y,
        lv_radius_z=lv_radius_z,
        rv_radius_x=rv_radius_x,
        rv_radius_y=rv_radius_y,
        rv_radius_z=rv_radius_z,
        cell_type=cell_type,
        order=order,
    )
    return write_msh(mesh, utils.handle_mesh_name(mesh_name))


@utils.gmsh_session
def _biv_ellipsoid_gmsh(
    mesh_name: str | Path = "",
    char_length: float = 0.4,  # cm
    base_cut_z: float = 1.0,
    box_size: float = 20.0,  # Size of the cutting box
    rv_wall_thickness: float = 0.4,  # cm
    lv_wall_thickness: float = 0.5,  # cm
    rv_offset_x: float = 1.0,
    lv_radius_x: float = 2.2,
    lv_radius_y: float = 2.2,
    lv_radius_z: float = 4.5,
    rv_radius_x: float = 3.2,
    rv_radius_y: float = 2.3,
    rv_radius_z: float = 4.3,
    verbose: bool = False,
    order: int = 1,
):
    """The gmsh path of :func:`biv_ellipsoid` (unchanged from before the numpy backend)."""
    gmsh = utils.require_gmsh()
    path = utils.handle_mesh_name(mesh_name=mesh_name)
    if not verbose:
        gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.model.add("biv")

    rv_center = (rv_offset_x, 0, 0)
    lv_center = (0, 0, 0)

    occ = gmsh.model.occ

    lv_r_inner = (
        lv_radius_x - lv_wall_thickness,
        lv_radius_y - lv_wall_thickness,
        lv_radius_z - lv_wall_thickness,
    )
    lv_r_outer = (lv_radius_x, lv_radius_y, lv_radius_z)
    rv_r_inner = (
        rv_radius_x - rv_wall_thickness,
        rv_radius_y - rv_wall_thickness,
        rv_radius_z - rv_wall_thickness,
    )
    rv_r_outer = (
        rv_radius_x,
        rv_radius_y,
        rv_radius_z,
    )

    # --- 1. Create the Solid Outer Shell ---
    lv_outer = occ.addSphere(lv_center[0], lv_center[1], lv_center[2], 1)
    occ.dilate([(3, lv_outer)], *lv_center, *lv_r_outer)

    rv_outer = occ.addSphere(rv_center[0], rv_center[1], rv_center[2], 1)
    occ.dilate([(3, rv_outer)], *rv_center, *rv_r_outer)

    # Deep intersection fuse (very robust in OCC)
    outer_shell, _ = occ.fuse([(3, lv_outer)], [(3, rv_outer)], removeTool=True, removeObject=True)

    # --- 2. Create the Inner Cavities ---
    lv_inner = occ.addSphere(lv_center[0], lv_center[1], lv_center[2], 1)
    occ.dilate([(3, lv_inner)], *lv_center, *lv_r_inner)

    rv_inner = occ.addSphere(rv_center[0], rv_center[1], rv_center[2], 1)
    occ.dilate([(3, rv_inner)], *rv_center, *rv_r_inner)

    # To ensure the RV cavity doesn't carve into the LV wall (the septum),
    # we trim the RV cavity using an independent LV outer profile.
    lv_carver = occ.addSphere(lv_center[0], lv_center[1], lv_center[2], 1)
    occ.dilate([(3, lv_carver)], *lv_center, *lv_r_outer)

    rv_cavity, _ = occ.cut([(3, rv_inner)], [(3, lv_carver)], removeTool=True, removeObject=True)

    # --- 3. Hollow Out the Myocardium ---
    # Cut both cavities (LV inner and the trimmed RV cavity) from the fused outer shell
    myocardium, _ = occ.cut(
        outer_shell, [(3, lv_inner)] + rv_cavity, removeTool=True, removeObject=True
    )

    # --- 4. Truncate the Base ---
    trunc_box = occ.addBox(-box_size / 2, -box_size / 2, base_cut_z, box_size, box_size, box_size)
    final_model, _ = occ.cut(myocardium, [(3, trunc_box)], removeTool=True, removeObject=True)

    occ.synchronize()

    # Only the surfaces that bound the myocardium are marked
    boundary = {
        tag for _, tag in gmsh.model.getBoundary(final_model, combined=True, oriented=False)
    }
    surfaces = [s for s in gmsh.model.getEntities(dim=2) if s[1] in boundary]

    labels: dict[str, list[int]] = {
        "LV_EPICARDIUM": [],
        "RV_EPICARDIUM": [],
        "LV_ENDOCARDIUM": [],
        "RV_ENDOCARDIUM": [],
        "BASE": [],
    }
    length = max(*lv_r_outer, *rv_r_outer, abs(rv_offset_x))

    for s in surfaces:
        # Classify by the geometry each surface lies on, at points inside the (trimmed) surface
        categories = {
            _classify_point(
                point,
                base_cut_z=base_cut_z,
                length=length,
                lv_center=lv_center,
                lv_r_inner=lv_r_inner,
                lv_r_outer=lv_r_outer,
                rv_center=rv_center,
                rv_r_inner=rv_r_inner,
                rv_r_outer=rv_r_outer,
            )
            for point in _points_on_surface(s[1])
        }
        logger.debug(f"Surface {s[1]} -> {categories}")
        if len(categories) != 1:
            raise RuntimeError(
                f"Surface {s[1]} does not fit one known category (it matches {sorted(categories)})"
            )
        labels[categories.pop()].append(s[1])

    # Define Physical Groups for different surfaces
    epi = gmsh.model.addPhysicalGroup(2, labels["LV_EPICARDIUM"] + labels["RV_EPICARDIUM"])
    gmsh.model.setPhysicalName(2, epi, "EPI")
    base = gmsh.model.addPhysicalGroup(2, labels["BASE"])
    gmsh.model.setPhysicalName(2, base, "BASE")
    lv_endo_fw = gmsh.model.addPhysicalGroup(2, labels["LV_ENDOCARDIUM"])
    gmsh.model.setPhysicalName(2, lv_endo_fw, "LV")
    rv_endo_fw = gmsh.model.addPhysicalGroup(2, labels["RV_ENDOCARDIUM"])
    gmsh.model.setPhysicalName(2, rv_endo_fw, "RV")

    myocardium_group = gmsh.model.add_physical_group(dim=3, tags=[t[1] for t in final_model], tag=1)
    gmsh.model.setPhysicalName(3, myocardium_group, "Myocardium")

    # Set mesh options
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", char_length)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", char_length)

    # Generate the 3D volumetric mesh
    gmsh.model.mesh.generate(3)
    utils.set_order(order)

    # Save the mesh
    gmsh.write(path.as_posix())

    # if "close" not in sys.argv:
    #     logger.debug("Opening Gmsh GUI. Close window to exit.")
    #     gmsh.fltk.run()

    return path
