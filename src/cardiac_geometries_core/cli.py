import functools
import math
import typing
import logging
import warnings
from importlib.metadata import metadata
from pathlib import Path

import rich_click as click


meta = metadata("cardiac-geometries-core")
__version__ = meta["Version"]
__author__ = meta["Author-email"]
__license__ = meta["license-expression"]
__email__ = meta["Author-email"]
__program_name__ = meta["Name"]


# The options every generator command that picks a cell type and a backend shares.
# Use them as decorators, and pass `cell_type` and `mesh_backend` on to the generator.
# On the command line the cell type is short (tet or hex); the generator gets the full name.
CLI_CELL_TYPES = {"tet": "tetrahedron", "hex": "hexahedron"}
cell_type_option = click.option(
    "--cell-type",
    default="tet",
    type=click.Choice(list(CLI_CELL_TYPES)),
    callback=lambda ctx, param, value: CLI_CELL_TYPES[value],
    help=(
        "Cell type of the mesh: tet (tetrahedra) or hex (hexahedra). Hexahedra need the numpy "
        "backend. For the 2D command (lv-ellipsoid-2d), tet gives triangles and hex gives "
        "quadrilaterals."
    ),
    show_default=True,
)
mesh_backend_option = click.option(
    "--mesh-backend",
    default=None,
    type=click.Choice(["numpy", "gmsh"]),
    help=(
        "Which backend to use: numpy (structured, no gmsh needed) or gmsh. "
        "Default: numpy for the slab and the cylinders, gmsh for the LV and the BiV; numpy "
        "whenever --cell-type is hex."
    ),
)


def clean_errors(func):
    """Show a ValueError from the generator (a bad cell type, mesh_backend or order) as a usage
    error, and a missing gmsh as an error saying how to install it (and, where the numpy backend
    can make the mesh, to pass --mesh-backend numpy), not a traceback. Apply it directly above the
    command's `def`, below the options."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        from .utils import GmshNotInstalledError, gmsh_missing_message

        try:
            return func(*args, **kwargs)
        except ValueError as e:
            raise click.UsageError(str(e)) from e
        except GmshNotInstalledError as e:
            alternative = "--mesh-backend numpy" if e.numpy_alternative else None
            raise click.ClickException(gmsh_missing_message(alternative)) from e

    return wrapper


@click.group()
@click.version_option(__version__, prog_name="cardiac_geometries_code")
def app():
    """
    Cardiac Geometries - A library for creating meshes of
    cardiac geometries
    """
    pass


@click.command(help="Create LV ellipsoidal geometry")
@click.argument(
    "outname",
    default="lv_ellipsoid.msh",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--r-short-endo",
    default=7.0,
    type=float,
    help="Shortest radius on the endocardium layer",
    show_default=True,
)
@click.option(
    "--r-short-epi",
    default=10.0,
    type=float,
    help="Shortest radius on the epicardium layer",
    show_default=True,
)
@click.option(
    "--r-long-endo",
    default=17.0,
    type=float,
    help="Longest radius on the endocardium layer",
    show_default=True,
)
@click.option(
    "--r-long-epi",
    default=20.0,
    type=float,
    help="Longest radius on the epicardium layer",
    show_default=True,
)
@click.option(
    "--psize-ref",
    default=3.0,
    type=float,
    help="The reference point size (smaller values yield as finer mesh",
    show_default=True,
)
@click.option(
    "--mu-apex-endo",
    default=-math.pi,
    type=float,
    help="Angle for the endocardial apex",
    show_default=True,
)
@click.option(
    "--mu-base-endo",
    default=-math.acos(5 / 17),
    type=float,
    help="Angle for the endocardial base",
    show_default=True,
)
@click.option(
    "--mu-apex-epi",
    default=-math.pi,
    type=float,
    help="Angle for the epicardial apex",
    show_default=True,
)
@click.option(
    "--mu-base-epi",
    default=-math.acos(5 / 20),
    type=float,
    help="Angle for the epicardial base",
    show_default=True,
)
@click.option(
    "--verbose/--no-verbose",
    default=False,
    help="Whether to print GMSH messages to the console",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements (the numpy backend supports 1 and 2, gmsh also higher)",
    show_default=True,
)
@cell_type_option
@mesh_backend_option
@clean_errors
def lv_ellipsoid(
    outname: Path,
    r_short_endo: float = 7.0,
    r_short_epi: float = 10.0,
    r_long_endo: float = 17.0,
    r_long_epi: float = 20.0,
    psize_ref: float = 3,
    mu_apex_endo: float = -math.pi,
    mu_base_endo: float = -math.acos(5 / 17),
    mu_apex_epi: float = -math.pi,
    mu_base_epi: float = -math.acos(5 / 20),
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: typing.Optional[str] = None,
):
    from .lv_ellipsoid import lv_ellipsoid

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    lv_ellipsoid(
        mesh_name=outname,
        r_short_endo=r_short_endo,
        r_short_epi=r_short_epi,
        r_long_endo=r_long_endo,
        r_long_epi=r_long_epi,
        mu_base_endo=mu_base_endo,
        mu_base_epi=mu_base_epi,
        mu_apex_endo=mu_apex_endo,
        mu_apex_epi=mu_apex_epi,
        psize_ref=psize_ref,
        verbose=verbose,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


@click.command(help="Create 2D axisymmetric LV ellipsoidal geometry")
@click.argument(
    "outname",
    default="lv_ellipsoid.msh",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--r-short-endo",
    default=7.0,
    type=float,
    help="Shortest radius on the endocardium layer",
    show_default=True,
)
@click.option(
    "--r-short-epi",
    default=10.0,
    type=float,
    help="Shortest radius on the epicardium layer",
    show_default=True,
)
@click.option(
    "--r-long-endo",
    default=17.0,
    type=float,
    help="Longest radius on the endocardium layer",
    show_default=True,
)
@click.option(
    "--r-long-epi",
    default=20.0,
    type=float,
    help="Longest radius on the epicardium layer",
    show_default=True,
)
@click.option(
    "--psize-ref",
    default=1.0,
    type=float,
    help="The reference point size (smaller values yield as finer mesh",
    show_default=True,
)
@click.option(
    "--mu-apex-endo",
    default=-math.pi,
    type=float,
    help="Angle for the endocardial apex",
    show_default=True,
)
@click.option(
    "--mu-base-endo",
    default=-math.acos(5 / 17),
    type=float,
    help="Angle for the endocardial base",
    show_default=True,
)
@click.option(
    "--mu-apex-epi",
    default=-math.pi,
    type=float,
    help="Angle for the epicardial apex",
    show_default=True,
)
@click.option(
    "--mu-base-epi",
    default=-math.acos(5 / 20),
    type=float,
    help="Angle for the epicardial base",
    show_default=True,
)
@click.option(
    "--verbose/--no-verbose",
    default=False,
    help="Whether to print GMSH messages to the console",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements (the numpy backend supports 1 and 2, gmsh also higher)",
    show_default=True,
)
@cell_type_option
@mesh_backend_option
@clean_errors
def lv_ellipsoid_2D(
    outname: Path,
    r_short_endo: float = 7.0,
    r_short_epi: float = 10.0,
    r_long_endo: float = 17.0,
    r_long_epi: float = 20.0,
    psize_ref: float = 1,
    mu_apex_endo: float = -math.pi,
    mu_base_endo: float = -math.acos(5 / 17),
    mu_apex_epi: float = -math.pi,
    mu_base_epi: float = -math.acos(5 / 20),
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: typing.Optional[str] = None,
):
    from .lv_ellipsoid import lv_ellipsoid_2D

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    lv_ellipsoid_2D(
        mesh_name=outname,
        r_short_endo=r_short_endo,
        r_short_epi=r_short_epi,
        r_long_endo=r_long_endo,
        r_long_epi=r_long_epi,
        mu_base_endo=mu_base_endo,
        mu_base_epi=mu_base_epi,
        mu_apex_endo=mu_apex_endo,
        mu_apex_epi=mu_apex_epi,
        psize_ref=psize_ref,
        verbose=verbose,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


@click.command(help="Create BiV ellipsoidal geometry")
@click.argument(
    "outname",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--char-length",
    default=0.5,
    type=float,
    help="Characteristic length of mesh",
    show_default=True,
)
@click.option(
    "--base-cut-z",
    default=1.0,
    type=float,
    help="Z-coordinate of the base cut",
    show_default=True,
)
@click.option(
    "--box-size",
    default=20.0,
    type=float,
    help="Size of the cutting box",
    show_default=True,
)
@click.option(
    "--rv-wall-thickness",
    default=0.3,
    type=float,
    help="Thickness of the right ventricle wall",
    show_default=True,
)
@click.option(
    "--lv-wall-thickness",
    default=0.5,
    type=float,
    help="Thickness of the left ventricle wall",
    show_default=True,
)
@click.option(
    "--rv-offset-x",
    default=1.0,
    type=float,
    help="X-offset of the right ventricle",
    show_default=True,
)
@click.option(
    "--lv-radius-x",
    default=2.2,
    type=float,
    help="X-radius of the left ventricle",
    show_default=True,
)
@click.option(
    "--lv-radius-y",
    default=2.2,
    type=float,
    help="Y-radius of the left ventricle",
    show_default=True,
)
@click.option(
    "--lv-radius-z",
    default=4.5,
    type=float,
    help="Z-radius of the left ventricle",
    show_default=True,
)
@click.option(
    "--rv-radius-x",
    default=3.2,
    type=float,
    help="X-radius of the right ventricle",
    show_default=True,
)
@click.option(
    "--rv-radius-y",
    default=2.3,
    type=float,
    help="Y-radius of the right ventricle",
    show_default=True,
)
@click.option(
    "--rv-radius-z",
    default=4.3,
    type=float,
    help="Z-radius of the right ventricle",
    show_default=True,
)
@click.option(
    "--verbose/--no-verbose",
    default=False,
    help="Whether to print GMSH messages to the console",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements",
    show_default=True,
)
@cell_type_option
@mesh_backend_option
@clean_errors
def biv_ellipsoid(
    outname: Path,
    char_length: float = 0.4,  # cm
    base_cut_z: float = 2.5,
    box_size: float = 15.0,  # Size of the cutting box
    rv_wall_thickness: float = 0.4,  # cm
    lv_wall_thickness: float = 0.5,  # cm
    rv_offset_x: float = 1.4,
    lv_radius_x: float = 2.0,
    lv_radius_y: float = 1.8,
    lv_radius_z: float = 4.0,
    rv_radius_x: float = 3.8,
    rv_radius_y: float = 2.6,
    rv_radius_z: float = 4.0,
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: typing.Optional[str] = None,
):
    from .biv_ellipsoid import biv_ellipsoid

    loglevel = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=loglevel, format="%(message)s")

    biv_ellipsoid(
        mesh_name=outname,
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
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


@click.command(help="Create a slab geometry")
@click.argument(
    "outname",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--lx",
    default=20.0,
    type=float,
    help="Length of slab in the x-direction",
    show_default=True,
)
@click.option(
    "--ly",
    default=7.0,
    type=float,
    help="Length of slab in the y-direction",
    show_default=True,
)
@click.option(
    "--lz",
    default=1.0,
    type=float,
    help="Length of slab in the z-direction",
    show_default=True,
)
@click.option(
    "--dx",
    default=1.0,
    type=float,
    help="Element size",
    show_default=True,
)
@click.option(
    "--verbose/--no-verbose",
    default=False,
    help="Whether to have more verbose output",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements (the numpy backend supports 1 and 2, gmsh also higher)",
    show_default=True,
)
@cell_type_option
@mesh_backend_option
@clean_errors
def slab(
    outname: Path,
    lx: float = 20.0,
    ly: float = 7.0,
    lz: float = 3.0,
    dx: float = 1.0,
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: typing.Optional[str] = None,
):
    from .slab import slab

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    slab(
        mesh_name=outname,
        lx=lx,
        ly=ly,
        lz=lz,
        dx=dx,
        verbose=verbose,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


@click.command(help="Create a slab in a bath geometry")
@click.argument(
    "outname",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--lx",
    default=1.0,
    type=float,
    help="Length of slab in the x-direction",
    show_default=True,
)
@click.option(
    "--ly",
    default=0.01,
    type=float,
    help="Length of slab in the y-direction",
    show_default=True,
)
@click.option(
    "--lz",
    default=0.5,
    type=float,
    help="Length of slab in the z-direction",
    show_default=True,
)
@click.option(
    "--bx",
    default=0.0,
    type=float,
    help="Thickness of bath in the x-direction",
    show_default=True,
)
@click.option(
    "--by",
    default=0.0,
    type=float,
    help="Thickness of bath in the y-direction",
    show_default=True,
)
@click.option(
    "--bz",
    default=0.1,
    type=float,
    help="Thickness of bath in the z-direction",
    show_default=True,
)
@click.option(
    "--dx",
    default=0.01,
    type=float,
    help="Element size",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements",
    show_default=True,
)
@clean_errors
def slab_in_bath(
    outname: Path,
    lx: float = 1.0,
    ly: float = 0.01,
    lz: float = 0.5,
    bx: float = 0.0,
    by: float = 0.0,
    bz: float = 0.1,
    dx: float = 0.01,
    verbose: bool = False,
    order: int = 1,
):
    from .slab import slab_in_bath

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")
    # Python hides DeprecationWarning raised outside __main__, so say it on the console too.
    click.echo("slab_in_bath is deprecated and will be removed", err=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # said above
        slab_in_bath(
            mesh_name=outname,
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


@click.command(help="Create a cylinder geometry")
@click.argument(
    "outname",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--ri",
    default=10.0,
    type=float,
    help="Inner radius of the cylinder",
    show_default=True,
)
@click.option(
    "--ro",
    default=15.0,
    type=float,
    help="Outer radius of the cylinder",
    show_default=True,
)
@click.option(
    "--height",
    default=40.0,
    type=float,
    help="Height of the cylinder",
    show_default=True,
)
@click.option(
    "--floor-thickness",
    default=0.0,
    type=float,
    help="Thickness of the floor (bottom face) of the cylinder",
    show_default=True,
)
@click.option(
    "--roof-thickness",
    default=0.0,
    type=float,
    help="Thickness of the roof (top face) of the cylinder",
    show_default=True,
)
@click.option(
    "--char-length",
    default=5.0,
    type=float,
    help="Characteristic length of mesh",
    show_default=True,
)
@click.option(
    "--verbose/--no-verbose",
    default=False,
    help="Whether to print GMSH messages to the console",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements (the numpy backend supports 1 and 2, gmsh also higher)",
    show_default=True,
)
@cell_type_option
@mesh_backend_option
@clean_errors
def cylinder(
    outname: Path,
    ri: float = 10.0,
    ro: float = 15.0,
    height: float = 40.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    char_length: float = 5.0,
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: typing.Optional[str] = None,
):
    from .cylinder import cylinder

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    cylinder(
        mesh_name=outname,
        inner_radius=ri,
        outer_radius=ro,
        height=height,
        floor_thickness=floor_thickness,
        roof_thickness=roof_thickness,
        char_length=char_length,
        verbose=verbose,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


@click.command(help="Create a racetrack cylinder geometry")
@click.argument(
    "outname",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--ri",
    default=13.0,
    type=float,
    help="Inner radius of the cylinder",
    show_default=True,
)
@click.option(
    "--ro",
    default=20.0,
    type=float,
    help="Outer radius of the cylinder",
    show_default=True,
)
@click.option(
    "--height",
    default=40.0,
    type=float,
    help="Height of the cylinder",
    show_default=True,
)
@click.option(
    "--inner-flat-face-distance",
    "-if",
    default=10.0,
    type=float,
    help=(
        "The distance of the inner flat face from the center (along the x-axis)."
        "This value must be less than inner_radius. Default is 5.0."
    ),
    show_default=True,
)
@click.option(
    "--outer-flat-face-distance",
    "-of",
    default=17.0,
    type=float,
    help=(
        "The distance of the outer flat face from the center (along the x-axis)."
        "This value must be less than outer_radius. Default is 15.0."
    ),
    show_default=True,
)
@click.option(
    "--char-length",
    default=10.0,
    type=float,
    help="Characteristic length of mesh",
    show_default=True,
)
@click.option(
    "--verbose/--no-verbose",
    default=False,
    help="Whether to print GMSH messages to the console",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements (the numpy backend supports 1 and 2, gmsh also higher)",
    show_default=True,
)
@cell_type_option
@mesh_backend_option
@clean_errors
def cylinder_racetrack(
    outname: Path,
    ri: float = 13.0,
    ro: float = 20.0,
    height: float = 40.0,
    inner_flat_face_distance: float = 10.0,
    outer_flat_face_distance: float = 17.0,
    char_length: float = 10.0,
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: typing.Optional[str] = None,
):
    from .cylinder import cylinder_racetrack

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    cylinder_racetrack(
        mesh_name=outname,
        inner_radius=ri,
        outer_radius=ro,
        height=height,
        inner_flat_face_distance=inner_flat_face_distance,
        outer_flat_face_distance=outer_flat_face_distance,
        char_length=char_length,
        verbose=verbose,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


@click.command(help="Create a D-shaped cylinder geometry")
@click.argument(
    "outname",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--ri",
    default=10.0,
    type=float,
    help="Inner radius of the cylinder",
    show_default=True,
)
@click.option(
    "--ro",
    default=20.0,
    type=float,
    help="Outer radius of the cylinder",
    show_default=True,
)
@click.option(
    "--height",
    default=40.0,
    type=float,
    help="Height of the cylinder",
    show_default=True,
)
@click.option(
    "--inner-flat-face-distance",
    "-if",
    default=5.0,
    type=float,
    help=(
        "The distance of the inner flat face from the center (along the x-axis)."
        "This value must be less than inner_radius. Default is 5.0."
    ),
    show_default=True,
)
@click.option(
    "--outer-flat-face-distance",
    "-of",
    default=15.0,
    type=float,
    help=(
        "The distance of the outer flat face from the center (along the x-axis)."
        "This value must be less than outer_radius. Default is 15.0."
    ),
    show_default=True,
)
@click.option(
    "--floor-thickness",
    default=0.0,
    type=float,
    help="Thickness of the floor (bottom face) of the cylinder",
    show_default=True,
)
@click.option(
    "--roof-thickness",
    default=0.0,
    type=float,
    help="Thickness of the roof (top face) of the cylinder",
    show_default=True,
)
@click.option(
    "--char-length",
    default=10.0,
    type=float,
    help="Characteristic length of mesh",
    show_default=True,
)
@click.option(
    "--verbose/--no-verbose",
    default=False,
    help="Whether to print GMSH messages to the console",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements (the numpy backend supports 1 and 2, gmsh also higher)",
    show_default=True,
)
@cell_type_option
@mesh_backend_option
@clean_errors
def cylinder_D_shaped(
    outname: Path,
    ri: float = 10.0,
    ro: float = 20.0,
    height: float = 40.0,
    inner_flat_face_distance: float = 5.0,
    outer_flat_face_distance: float = 15.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    char_length: float = 10.0,
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: typing.Optional[str] = None,
):
    from .cylinder import cylinder_D_shaped

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    cylinder_D_shaped(
        mesh_name=outname,
        inner_radius=ri,
        outer_radius=ro,
        height=height,
        inner_flat_face_distance=inner_flat_face_distance,
        outer_flat_face_distance=outer_flat_face_distance,
        floor_thickness=floor_thickness,
        roof_thickness=roof_thickness,
        char_length=char_length,
        verbose=verbose,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


@click.command(help="Create a cut cylinder geometry")
@click.argument(
    "outname",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--mode",
    help="Mode of cut: 'd_shaped' or 'racetrack'",
    default="racetrack",
    type=click.Choice(["d_shaped", "racetrack"], case_sensitive=False),
    show_default=True,
)
@click.option(
    "--ri",
    default=13.0,
    type=float,
    help="Inner radius of the cylinder",
    show_default=True,
)
@click.option(
    "--ro",
    default=20.0,
    type=float,
    help="Outer radius of the cylinder",
    show_default=True,
)
@click.option(
    "--height",
    default=40.0,
    type=float,
    help="Height of the cylinder",
    show_default=True,
)
@click.option(
    "--inner-flat-face-distance",
    "-if",
    default=10.0,
    type=float,
    help=(
        "The distance of the inner flat face from the center (along the x-axis)."
        "This value must be less than inner_radius. Default is 5.0."
    ),
    show_default=True,
)
@click.option(
    "--outer-flat-face-distance",
    "-of",
    default=17.0,
    type=float,
    help=(
        "The distance of the outer flat face from the center (along the x-axis)."
        "This value must be less than outer_radius. Default is 15.0."
    ),
    show_default=True,
)
@click.option(
    "--floor-thickness",
    default=0.0,
    type=float,
    help="Thickness of the floor (bottom face) of the cylinder",
    show_default=True,
)
@click.option(
    "--roof-thickness",
    default=0.0,
    type=float,
    help="Thickness of the roof (top face) of the cylinder",
    show_default=True,
)
@click.option(
    "--char-length",
    default=10.0,
    type=float,
    help="Characteristic length of mesh",
    show_default=True,
)
@click.option(
    "--verbose/--no-verbose",
    default=False,
    help="Whether to print GMSH messages to the console",
    show_default=True,
)
@click.option(
    "--fillet-radius",
    default=None,
    type=float,
    help="Radius of fillet to apply to the cut edges",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements (the numpy backend supports 1 and 2, gmsh also higher)",
    show_default=True,
)
@cell_type_option
@mesh_backend_option
@clean_errors
def cylinder_cut(
    outname: Path,
    ri: float = 13.0,
    ro: float = 20.0,
    height: float = 40.0,
    inner_flat_face_distance: float = 10.0,
    outer_flat_face_distance: float = 17.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    char_length: float = 10.0,
    verbose: bool = False,
    mode: typing.Literal["racetrack", "d_shaped"] = "racetrack",
    fillet_radius: float | None = None,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: typing.Optional[str] = None,
):
    from .cylinder import cylinder_cut

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    cylinder_cut(
        mesh_name=outname,
        inner_radius=ri,
        outer_radius=ro,
        height=height,
        inner_flat_face_distance=inner_flat_face_distance,
        outer_flat_face_distance=outer_flat_face_distance,
        floor_thickness=floor_thickness,
        roof_thickness=roof_thickness,
        char_length=char_length,
        verbose=verbose,
        mode=mode,
        fillet_radius=fillet_radius,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


@click.command(help="Create an elliptical cylinder geometry")
@click.argument(
    "outname",
    required=True,
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        writable=True,
        readable=True,
        resolve_path=True,
    ),
)
@click.option(
    "--rix",
    default=13.0,
    type=float,
    help="Inner radius of the cylinder along the x-axis",
    show_default=True,
)
@click.option(
    "--riy",
    default=13.0,
    type=float,
    help="Inner radius of the cylinder along the x-axis",
    show_default=True,
)
@click.option(
    "--rox",
    default=20.0,
    type=float,
    help="Outer radius of the cylinder along the x-axis",
    show_default=True,
)
@click.option(
    "--roy",
    default=20.0,
    type=float,
    help="Outer radius of the cylinder along the y-axis",
    show_default=True,
)
@click.option(
    "--height",
    default=40.0,
    type=float,
    help="Height of the cylinder",
    show_default=True,
)
@click.option(
    "--floor-thickness",
    default=0.0,
    type=float,
    help="Thickness of the floor (bottom face) of the cylinder",
    show_default=True,
)
@click.option(
    "--roof-thickness",
    default=0.0,
    type=float,
    help="Thickness of the roof (top face) of the cylinder",
    show_default=True,
)
@click.option(
    "--char-length",
    default=10.0,
    type=float,
    help="Characteristic length of mesh",
    show_default=True,
)
@click.option(
    "--verbose/--no-verbose",
    default=False,
    help="Whether to print GMSH messages to the console",
    show_default=True,
)
@click.option(
    "--order",
    default=1,
    type=int,
    help="Order of the mesh elements (the numpy backend supports 1 and 2, gmsh also higher)",
    show_default=True,
)
@cell_type_option
@mesh_backend_option
@clean_errors
def cylinder_elliptical(
    outname: Path,
    rix: float = 15.0,
    riy: float = 15.0,
    rox: float = 20.0,
    roy: float = 20.0,
    height: float = 40.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    char_length: float = 10.0,
    verbose: bool = False,
    order: int = 1,
    cell_type: str = "tetrahedron",
    mesh_backend: typing.Optional[str] = None,
):
    from .cylinder import cylinder_elliptical

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    cylinder_elliptical(
        mesh_name=outname,
        inner_radius_x=rix,
        inner_radius_y=riy,
        outer_radius_x=rox,
        outer_radius_y=roy,
        height=height,
        floor_thickness=floor_thickness,
        roof_thickness=roof_thickness,
        char_length=char_length,
        verbose=verbose,
        order=order,
        cell_type=cell_type,
        mesh_backend=mesh_backend,
    )


app.add_command(lv_ellipsoid)
app.add_command(lv_ellipsoid_2D)
app.add_command(biv_ellipsoid)
app.add_command(slab)
app.add_command(slab_in_bath)
app.add_command(cylinder)
app.add_command(cylinder_racetrack)
app.add_command(cylinder_D_shaped)
app.add_command(cylinder_cut)
app.add_command(cylinder_elliptical)
