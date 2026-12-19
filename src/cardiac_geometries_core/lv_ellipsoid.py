import math
from pathlib import Path


from . import utils


def prolate_lv_ellipsoid_flat_base(
    mesh_name: str | Path = "",
    a: float = 25.0,
    nu_epi: float = 0.8,
    nu_endo: float = 0.5,
    quota_base: float = -5.0,
    psize: float = 3.0,
    ndiv: float = 1.0,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Path:
    """Create an LV ellipsoid with flat base
    in prolate spheroidal coordinates

    Parameters
    ----------
    mesh_name : str, optional
        _description_, by default ""
    a : float, optional
        _description_, by default 25.0
    nu_epi : float, optional
        _description_, by default 0.8
    nu_endo : float, optional
        _description_, by default 0.5
    quota_base : float, optional
        _description_, by default -5.0
    psize : float, optional
        _description_, by default 3.0
    ndiv : float, optional
        _description_, by default 1.0
    order : int, optional
        Order of the mesh elements, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron", by default "tetrahedron"
    mesh_backend : str, optional
        "gmsh" (the default) or "numpy", as in :func:`lv_ellipsoid`

    Returns
    -------
    Path
        Path to the generated gmsh file
    """
    r_short_endo = a * math.sinh(nu_endo)
    r_long_endo = a * math.cosh(nu_endo)
    r_short_epi = a * math.sinh(nu_epi)
    r_long_epi = a * math.cosh(nu_epi)
    return lv_ellipsoid_flat_base(
        mesh_name=mesh_name,
        r_short_endo=r_short_endo,
        r_short_epi=r_short_epi,
        r_long_endo=r_long_endo,
        r_long_epi=r_long_epi,
        quota_base=quota_base,
        ndiv=ndiv,
        psize=psize,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


def prolate_lv_ellipsoid(
    mesh_name: str | Path = "",
    a: float = 2.0,
    nu_epi: float = 0.8,
    nu_endo: float = 0.5,
    psize_ref=1.0,
    mu_apex_endo=-math.pi,
    mu_base_endo=-math.acos(5 / 17),
    mu_apex_epi=-math.pi,
    mu_base_epi=-math.acos(5 / 20),
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Path:
    """Create an LV ellipsoid in prolate spheroidal coordinates

    Parameters
    ----------
    mesh_name : str, optional
        _description_, by default ""
    a : float, optional
        _description_, by default 2.0
    nu_epi : float, optional
        _description_, by default 0.8
    nu_endo : float, optional
        _description_, by default 0.5
    psize_ref : float, optional
        _description_, by default 1.0
    mu_apex_endo : _type_, optional
        _description_, by default -math.pi
    mu_base_endo : _type_, optional
        _description_, by default -math.acos(5 / 17)
    mu_apex_epi : _type_, optional
        _description_, by default -math.pi
    mu_base_epi : _type_, optional
        _description_, by default -math.acos(5 / 20)
    order : int, optional
        Order of the mesh elements, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron", by default "tetrahedron"
    mesh_backend : str, optional
        "gmsh" (the default) or "numpy", as in :func:`lv_ellipsoid`

    Returns
    -------
    Path
        Path to the generated gmsh file
    """
    r_short_endo = a * math.sinh(nu_endo)
    r_long_endo = a * math.cosh(nu_endo)
    r_short_epi = a * math.sinh(nu_epi)
    r_long_epi = a * math.cosh(nu_epi)
    return lv_ellipsoid(
        mesh_name=mesh_name,
        r_short_endo=r_short_endo,
        r_short_epi=r_short_epi,
        r_long_endo=r_long_endo,
        r_long_epi=r_long_epi,
        mu_base_endo=mu_base_endo,
        mu_base_epi=mu_base_epi,
        mu_apex_endo=mu_apex_endo,
        mu_apex_epi=mu_apex_epi,
        psize_ref=psize_ref,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


def create_benchmark_geometry_land15(
    mesh_name: str | Path = "",
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
):
    """The LV of the Land et al. 2015 cardiac mechanics benchmark: :func:`lv_ellipsoid_flat_base`
    with its defaults. ``cell_type`` and ``mesh_backend`` as in :func:`lv_ellipsoid`."""
    return lv_ellipsoid_flat_base(
        mesh_name=mesh_name, order=order, cell_type=cell_type, mesh_backend=mesh_backend
    )


def lv_ellipsoid_flat_base(
    mesh_name: str | Path = "",
    r_short_endo: float = 7.0,
    r_short_epi: float = 10.0,
    r_long_endo: float = 17.0,
    r_long_epi: float = 20.0,
    quota_base: float = -5.0,
    psize: float = 3.0,
    ndiv: float = 1.0,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Path:
    """Create an LV ellipsoids with a flat base

    Parameters
    ----------
    mesh_name : str, optional
        Name of the mesh by default ""
    r_short_endo : float, optional
        Shortest radius on the endocardium layer, by default 7.0
    r_short_epi : float, optional
       Shortest radius on the epicardium layer, by default 10.0
    r_long_endo : float, optional
        Longest radius on the endocardium layer, by default 17.0
    r_long_epi : float, optional
        Longest radius on the epicardium layer, by default 20.0
    quota_base : float, optional
        Position of the base relative to the x=0 plane, by default -5.0
    psize : float, optional
        Point size, by default 3.0
    ndiv : float, optional
        Number of divisions, by default 1.0
    order : int, optional
        Order of the mesh elements, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron", by default "tetrahedron"
    mesh_backend : str, optional
        "gmsh" (the default) or "numpy", as in :func:`lv_ellipsoid`

    Returns
    -------
    Path
        Path to file
    """
    mu_base_endo = math.acos(quota_base / r_long_endo)
    mu_base_epi = math.acos(quota_base / r_long_epi)
    mu_apex_endo = mu_apex_epi = 0
    psize_ref = psize / ndiv
    return lv_ellipsoid(
        mesh_name=mesh_name,
        r_short_endo=r_short_endo,
        r_short_epi=r_short_epi,
        r_long_endo=r_long_endo,
        r_long_epi=r_long_epi,
        psize_ref=psize_ref,
        mu_base_endo=mu_base_endo,
        mu_base_epi=mu_base_epi,
        mu_apex_endo=mu_apex_endo,
        mu_apex_epi=mu_apex_epi,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


def lv_ellipsoid(
    mesh_name: str | Path = "",
    r_short_endo=0.025,
    r_short_epi=0.035,
    r_long_endo=0.09,
    r_long_epi=0.097,
    psize_ref=0.005,
    mu_apex_endo=-math.pi,
    mu_base_endo=-math.acos(5 / 17),
    mu_apex_epi=-math.pi,
    mu_base_epi=-math.acos(5 / 20),
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Path:
    """Create general LV ellipsoid

    Parameters
    ----------
    mesh_name : str, optional
        Name of the mesh, by default ""
    r_short_endo : float, optional
        Shortest radius on the endocardium layer, by default 0.025
    r_short_epi : float, optional
       Shortest radius on the epicardium layer, by default 0.035
    r_long_endo : float, optional
        Longest radius on the endocardium layer, by default 0.09
    r_long_epi : float, optional
        Longest radius on the epicardium layer, by default 0.097
    psize_ref : float, optional
        The reference point size (smaller values yield as finer mesh, by default 0.005
    mu_apex_endo : float, optional
        Angle for the endocardial apex, by default -math.pi
    mu_base_endo : float, optional
        Angle for the endocardial base, by default -math.acos(5 / 17)
    mu_apex_epi : float, optional
        Angle for the epicardial apex, by default -math.pi
    mu_base_epi : float, optional
        Angle for the epicardial apex, by default -math.acos(5 / 20)
    verbose : bool, optional
        If True, GMSH will print messages to the console, by default True
        (only used with mesh_backend="gmsh")
    order : int, optional
        Order of the mesh elements, by default 1. The numpy backend supports 1 and 2;
        mesh_backend="gmsh" also higher orders.
    cell_type : str, optional
        "tetrahedron" or "hexahedron", by default "tetrahedron"
    mesh_backend : str, optional
        "gmsh" (unstructured tetrahedra; the default) or "numpy" (structured, no gmsh
        needed). Hexahedra need "numpy". The numpy backend needs both apexes on the axis
        (sin(mu_apex) = 0) or both off it.

    An apex off the axis leaves the wall open there: that surface is marked APEX (2, 9).

    Returns
    -------
    Path
        Path to the generated gmsh file
    """
    cell_type, mesh_backend = utils.resolve_mesh_backend(
        cell_type, mesh_backend, default="gmsh", tdim=3, order=order
    )
    if mesh_backend == "gmsh":
        return _lv_ellipsoid_gmsh(
            mesh_name,
            r_short_endo,
            r_short_epi,
            r_long_endo,
            r_long_epi,
            psize_ref,
            mu_apex_endo,
            mu_base_endo,
            mu_apex_epi,
            mu_base_epi,
            verbose,
            order,
        )

    from .structured import lv_ellipsoid as structured_lv_ellipsoid, write_msh

    mesh = structured_lv_ellipsoid(
        r_short_endo=r_short_endo,
        r_short_epi=r_short_epi,
        r_long_endo=r_long_endo,
        r_long_epi=r_long_epi,
        psize_ref=psize_ref,
        mu_apex_endo=mu_apex_endo,
        mu_base_endo=mu_base_endo,
        mu_apex_epi=mu_apex_epi,
        mu_base_epi=mu_base_epi,
        cell_type=cell_type,
        order=order,
    )
    return write_msh(mesh, utils.handle_mesh_name(mesh_name))


@utils.gmsh_session
def _lv_ellipsoid_gmsh(
    mesh_name: str | Path,
    r_short_endo: float,
    r_short_epi: float,
    r_long_endo: float,
    r_long_epi: float,
    psize_ref: float,
    mu_apex_endo: float,
    mu_base_endo: float,
    mu_apex_epi: float,
    mu_base_epi: float,
    verbose: bool,
    order: int,
) -> Path:
    gmsh = utils.require_gmsh()

    path = utils.handle_mesh_name(mesh_name=mesh_name)

    gmsh.model.add("LV")
    if not verbose:
        gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.option.setNumber("Geometry.CopyMeshingMethod", 1)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    utils.enable_netgen_optimizer()

    def ellipsoid_point(mu, theta, r_long, r_short, psize):
        return gmsh.model.geo.addPoint(
            r_long * math.cos(mu),
            r_short * math.sin(mu) * math.cos(theta),
            r_short * math.sin(mu) * math.sin(theta),
            psize,
        )

    center = gmsh.model.geo.addPoint(0.0, 0.0, 0.0)

    apex_endo = ellipsoid_point(
        mu=mu_apex_endo,
        theta=0.0,
        r_short=r_short_endo,
        r_long=r_long_endo,
        psize=psize_ref / 2.0,
    )

    base_endo = ellipsoid_point(
        mu=mu_base_endo,
        theta=0.0,
        r_short=r_short_endo,
        r_long=r_long_endo,
        psize=psize_ref,
    )

    apex_epi = ellipsoid_point(
        mu=mu_apex_epi,
        theta=0.0,
        r_short=r_short_epi,
        r_long=r_long_epi,
        psize=psize_ref / 2.0,
    )

    base_epi = ellipsoid_point(
        mu=mu_base_epi,
        theta=0.0,
        r_short=r_short_epi,
        r_long=r_long_epi,
        psize=psize_ref,
    )

    apex = gmsh.model.geo.addLine(apex_endo, apex_epi)
    base = gmsh.model.geo.addLine(base_endo, base_epi)

    def major_axis_point(apex_point, mu_apex, r_long):
        # gmsh's ellipse arc takes its major axis through this point: the apex when it is on
        # the axis (as before; no new point, so the mesh is unchanged), else a point on it.
        if abs(math.sin(mu_apex)) < 1e-12:
            return apex_point
        return gmsh.model.geo.addPoint(r_long, 0.0, 0.0)

    endo = gmsh.model.geo.add_ellipse_arc(
        apex_endo, center, major_axis_point(apex_endo, mu_apex_endo, r_long_endo), base_endo
    )
    epi = gmsh.model.geo.add_ellipse_arc(
        apex_epi, center, major_axis_point(apex_epi, mu_apex_epi, r_long_epi), base_epi
    )

    ll1 = gmsh.model.geo.addCurveLoop([apex, epi, -base, -endo])

    s1 = gmsh.model.geo.addPlaneSurface([ll1])

    sendoringlist = []
    sepiringlist = []
    sendolist = []
    sepilist = []
    sbaselist = []
    vlist = []

    sapexlist = []

    out = [(2, s1)]
    for _ in range(4):
        out = gmsh.model.geo.revolve(
            [out[0]],
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            math.pi / 2,
        )

        # out: the rotated surface, the volume, then a surface per curve of the loop
        # [apex, epi, -base, -endo]. The apex line revolves into a surface only off the
        # axis; on the axis gmsh leaves it out.
        sides = out[2:]
        if len(sides) == 4:
            sapexlist.append(sides.pop(0)[1])
        sepilist.append(sides[0][1])
        sbaselist.append(sides[1][1])
        sendolist.append(sides[2][1])
        vlist.append(out[1][1])

        gmsh.model.geo.synchronize()
        bnd = gmsh.model.getBoundary([out[0]])

        sendoringlist.append(bnd[1][1])
        sepiringlist.append(bnd[3][1])

    phys_apex_endo = gmsh.model.addPhysicalGroup(0, [apex_endo])
    gmsh.model.setPhysicalName(0, phys_apex_endo, "ENDOPT")

    phys_apex_epi = gmsh.model.addPhysicalGroup(0, [apex_epi])
    gmsh.model.setPhysicalName(0, phys_apex_epi, "EPIPT")

    phys_epiring = gmsh.model.addPhysicalGroup(1, sepiringlist)
    gmsh.model.setPhysicalName(1, phys_epiring, "EPIRING")

    phys_endoring = gmsh.model.addPhysicalGroup(1, sendoringlist)
    gmsh.model.setPhysicalName(1, phys_endoring, "ENDORING")

    phys_base = gmsh.model.addPhysicalGroup(2, sbaselist)
    gmsh.model.setPhysicalName(2, phys_base, "BASE")

    phys_endo = gmsh.model.addPhysicalGroup(2, sendolist)
    gmsh.model.setPhysicalName(2, phys_endo, "ENDO")

    phys_epi = gmsh.model.addPhysicalGroup(2, sepilist)
    gmsh.model.setPhysicalName(2, phys_epi, "EPI")

    phys_myo = gmsh.model.addPhysicalGroup(3, vlist)
    gmsh.model.setPhysicalName(3, phys_myo, "MYOCARDIUM")

    if sapexlist:  # the open apex (after the other groups, so their ids don't move)
        phys_apex = gmsh.model.addPhysicalGroup(2, sapexlist, tag=9)
        gmsh.model.setPhysicalName(2, phys_apex, "APEX")

    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(3)
    utils.set_order(order)

    gmsh.write(path.as_posix())

    return path


def lv_ellipsoid_2D(
    mesh_name: str | Path = "",
    r_short_endo: float = 7.0,
    r_short_epi: float = 10.0,
    r_long_endo: float = 17.0,
    r_long_epi: float = 20.0,
    psize_ref=3.0,
    mu_apex_endo=-math.pi,
    mu_base_endo=-math.acos(5 / 17),
    mu_apex_epi=-math.pi,
    mu_base_epi=-math.acos(5 / 20),
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Path:
    """Create the half cross-section of the general LV ellipsoid, in the plane z = 0

    Parameters
    ----------
    mesh_name : str, optional
        Name of the mesh, by default ""
    r_short_endo : float, optional
        Shortest radius on the endocardium layer, by default 7.0
    r_short_epi : float, optional
       Shortest radius on the epicardium layer, by default 10.0
    r_long_endo : float, optional
        Longest radius on the endocardium layer, by default 17.0
    r_long_epi : float, optional
        Longest radius on the epicardium layer, by default 20.0
    psize_ref : float, optional
        The reference point size (smaller values yield as finer mesh, by default 3.0
    mu_apex_endo : float, optional
        Angle for the endocardial apex, by default -math.pi
    mu_base_endo : float, optional
        Angle for the endocardial base, by default -math.acos(5 / 17)
    mu_apex_epi : float, optional
        Angle for the epicardial apex, by default -math.pi
    mu_base_epi : float, optional
        Angle for the epicardial apex, by default -math.acos(5 / 20)
    verbose : bool, optional
        If True, GMSH will print messages to the console, by default False
        (only used with mesh_backend="gmsh")
    order : int, optional
        Order of the mesh elements, by default 1. The numpy backend supports 1 and 2;
        mesh_backend="gmsh" also higher orders.
    cell_type : str, optional
        "tetrahedron" (or "triangle") or "hexahedron" (or "quadrilateral"), by default
        "tetrahedron"
    mesh_backend : str, optional
        "gmsh" (unstructured triangles; the default) or "numpy" (structured, no gmsh
        needed). Quadrilaterals need "numpy".

    Returns
    -------
    Path
        Path to the generated gmsh file
    """
    cell_type, mesh_backend = utils.resolve_mesh_backend(
        cell_type, mesh_backend, default="gmsh", tdim=2, order=order
    )
    if mesh_backend == "gmsh":
        return _lv_ellipsoid_2D_gmsh(
            mesh_name,
            r_short_endo,
            r_short_epi,
            r_long_endo,
            r_long_epi,
            psize_ref,
            mu_apex_endo,
            mu_base_endo,
            mu_apex_epi,
            mu_base_epi,
            verbose,
            order,
        )

    from .structured import lv_ellipsoid_2D as structured_lv_ellipsoid_2D, write_msh

    mesh = structured_lv_ellipsoid_2D(
        r_short_endo=r_short_endo,
        r_short_epi=r_short_epi,
        r_long_endo=r_long_endo,
        r_long_epi=r_long_epi,
        psize_ref=psize_ref,
        mu_apex_endo=mu_apex_endo,
        mu_base_endo=mu_base_endo,
        mu_apex_epi=mu_apex_epi,
        mu_base_epi=mu_base_epi,
        cell_type=cell_type,
        order=order,
    )
    return write_msh(mesh, utils.handle_mesh_name(mesh_name))


@utils.gmsh_session
def _lv_ellipsoid_2D_gmsh(
    mesh_name: str | Path,
    r_short_endo: float,
    r_short_epi: float,
    r_long_endo: float,
    r_long_epi: float,
    psize_ref: float,
    mu_apex_endo: float,
    mu_base_endo: float,
    mu_apex_epi: float,
    mu_base_epi: float,
    verbose: bool,
    order: int,
) -> Path:
    gmsh = utils.require_gmsh()
    path = utils.handle_mesh_name(mesh_name=mesh_name)

    gmsh.model.add("LV2D")
    if not verbose:
        gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.option.setNumber("Geometry.CopyMeshingMethod", 1)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    utils.enable_netgen_optimizer()

    def ellipsoid_point(mu, theta, r_long, r_short, psize):
        return gmsh.model.geo.addPoint(
            r_long * math.cos(mu),
            r_short * math.sin(mu) * math.cos(theta),
            r_short * math.sin(mu) * math.sin(theta),
            psize,
        )

    center = gmsh.model.geo.addPoint(0.0, 0.0, 0.0)

    apex_endo = ellipsoid_point(
        mu=mu_apex_endo,
        theta=0.0,
        r_short=r_short_endo,
        r_long=r_long_endo,
        psize=psize_ref / 2.0,
    )

    base_endo = ellipsoid_point(
        mu=mu_base_endo,
        theta=0.0,
        r_short=r_short_endo,
        r_long=r_long_endo,
        psize=psize_ref,
    )

    apex_epi = ellipsoid_point(
        mu=mu_apex_epi,
        theta=0.0,
        r_short=r_short_epi,
        r_long=r_long_epi,
        psize=psize_ref / 2.0,
    )

    base_epi = ellipsoid_point(
        mu=mu_base_epi,
        theta=0.0,
        r_short=r_short_epi,
        r_long=r_long_epi,
        psize=psize_ref,
    )

    apex = gmsh.model.geo.addLine(apex_endo, apex_epi)
    base = gmsh.model.geo.addLine(base_endo, base_epi)
    endo = gmsh.model.geo.add_ellipse_arc(apex_endo, center, apex_endo, base_endo)
    epi = gmsh.model.geo.add_ellipse_arc(apex_epi, center, apex_epi, base_epi)

    ll1 = gmsh.model.geo.addCurveLoop([apex, epi, -base, -endo])

    s1 = gmsh.model.geo.addPlaneSurface([ll1])

    gmsh.model.geo.synchronize()

    phys_apex_endo = gmsh.model.addPhysicalGroup(0, [apex_endo])
    gmsh.model.setPhysicalName(0, phys_apex_endo, "ENDOPT")

    phys_apex_epi = gmsh.model.addPhysicalGroup(0, [apex_epi])
    gmsh.model.setPhysicalName(0, phys_apex_epi, "EPIPT")

    phys_apex = gmsh.model.addPhysicalGroup(1, [apex])
    gmsh.model.setPhysicalName(1, phys_apex, "APEX")

    phys_myo = gmsh.model.addPhysicalGroup(2, [s1])
    gmsh.model.setPhysicalName(2, phys_myo, "MYOCARDIUM")

    phys_endo = gmsh.model.addPhysicalGroup(1, [endo])
    gmsh.model.setPhysicalName(1, phys_endo, "ENDO")

    phys_epi = gmsh.model.addPhysicalGroup(1, [epi])
    gmsh.model.setPhysicalName(1, phys_epi, "EPI")

    phys_base = gmsh.model.addPhysicalGroup(1, [base])
    gmsh.model.setPhysicalName(1, phys_base, "BASE")

    phys_endoring = gmsh.model.addPhysicalGroup(0, [base_endo])
    gmsh.model.setPhysicalName(0, phys_endoring, "ENDORING")

    phys_epiring = gmsh.model.addPhysicalGroup(0, [base_epi])
    gmsh.model.setPhysicalName(0, phys_epiring, "EPIRING")

    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(2)
    utils.set_order(order)

    gmsh.write(path.as_posix())

    return path
