"""The package works without gmsh, and a gmsh path says how to install it."""

import os
import re
import subprocess
import sys

BLOCK_GMSH = 'import sys; sys.modules["gmsh"] = None\n'
# Python 3.13+ colours tracebacks when FORCE_COLOR is set; the tests read them as plain text
ENV = {**os.environ, "PYTHON_COLORS": "0"}


def run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", BLOCK_GMSH + code],
        capture_output=True,
        text=True,
        timeout=120,
        env=ENV,
    )


def test_import_without_gmsh():
    res = run("import cardiac_geometries_core, cardiac_geometries_core.cli")
    assert res.returncode == 0, res.stderr


def test_gmsh_path_without_gmsh_raises():
    # slab_in_bath has no numpy backend: the message says only how to install gmsh
    res = run(
        "import warnings, cardiac_geometries_core as cgc\n"
        "warnings.simplefilter('ignore', DeprecationWarning)\n"
        "cgc.slab_in_bath('x.msh')"
    )
    assert res.returncode != 0
    assert "GmshNotInstalledError" in res.stderr
    assert 'pip install "cardiac-geometries-core[gmsh]"' in res.stderr
    assert "mesh_backend" not in res.stderr


def test_gmsh_backend_without_gmsh_suggests_numpy():
    # the LV's default backend is gmsh; the numpy backend can make it too
    res = run("import cardiac_geometries_core as cgc; cgc.lv_ellipsoid('x.msh')")
    assert res.returncode != 0
    assert 'pip install "cardiac-geometries-core[gmsh]"' in res.stderr
    assert 'or use mesh_backend="numpy"' in res.stderr


def test_gmsh_backend_without_gmsh_order_3_does_not_suggest_numpy():
    # the numpy backend makes orders 1 and 2 only
    res = run("import cardiac_geometries_core as cgc; cgc.lv_ellipsoid('x.msh', order=3)")
    assert res.returncode != 0
    assert 'pip install "cardiac-geometries-core[gmsh]"' in res.stderr
    assert 'mesh_backend="numpy"' not in res.stderr


def test_gmsh_not_installed_error_is_an_import_error():
    from cardiac_geometries_core.utils import GmshNotInstalledError

    assert issubclass(GmshNotInstalledError, ImportError)


def test_cli_help_without_gmsh():
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            BLOCK_GMSH + "import runpy, sys; sys.argv = ['geo', '--help']; "
            "runpy.run_module('cardiac_geometries_core', run_name='__main__')",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr


def run_cli(*args: str) -> subprocess.CompletedProcess:
    """Run `geo *args` without gmsh, with a wide terminal so rich-click doesn't wrap the error."""
    return subprocess.run(
        [
            sys.executable,
            "-c",
            BLOCK_GMSH + f"import runpy, sys; sys.argv = ['geo', *{list(args)!r}]; "
            "runpy.run_module('cardiac_geometries_core', run_name='__main__')",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={**ENV, "COLUMNS": "300"},
    )


def error_text(stderr: str) -> str:
    """The error's text without rich-click's colours, box and line breaks (CI forces colours)."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", stderr)
    return " ".join(plain.replace("│", " ").split())


def test_cli_gmsh_command_without_gmsh_is_a_clean_error(tmp_path):
    res = run_cli("lv-ellipsoid", str(tmp_path / "out.msh"))
    assert res.returncode != 0
    assert "Traceback" not in res.stderr
    text = error_text(res.stderr)
    assert "This needs gmsh, which is not installed" in text
    assert 'pip install "cardiac-geometries-core[gmsh]"' in text
    assert "or use --mesh-backend numpy" in text  # the CLI spelling, not mesh_backend="numpy"


def test_cli_gmsh_only_command_without_gmsh_is_a_clean_error(tmp_path):
    res = run_cli("slab-in-bath", str(tmp_path / "out.msh"))
    assert res.returncode != 0
    assert "Traceback" not in res.stderr
    text = error_text(res.stderr)
    assert 'pip install "cardiac-geometries-core[gmsh]"' in text
    assert "--mesh-backend" not in text  # slab_in_bath has no numpy backend


def test_slab_in_bath_warns_before_needing_gmsh():
    res = run(
        "import warnings, cardiac_geometries_core as cgc\n"
        "warnings.simplefilter('error', DeprecationWarning)\n"
        "cgc.slab_in_bath('x.msh')"
    )
    assert res.returncode != 0
    assert "DeprecationWarning: slab_in_bath is deprecated" in res.stderr


def test_biv_without_gmsh_suggests_numpy():
    # the BiV's default backend is gmsh; the numpy backend can make it too
    res = run("import cardiac_geometries_core as cgc; cgc.biv_ellipsoid('x.msh')")
    assert res.returncode != 0
    assert 'or use mesh_backend="numpy"' in res.stderr


def test_biv_numpy_without_gmsh(tmp_path):
    path = (tmp_path / "biv.msh").as_posix()
    res = run(
        "import cardiac_geometries_core as cgc; "
        f"cgc.biv_ellipsoid({path!r}, cell_type='hexahedron')"
    )
    assert res.returncode == 0, res.stderr


def test_biv_numpy_without_scipy(tmp_path):
    # the package depends on numpy only: the BiV layout must not need scipy
    path = (tmp_path / "biv.msh").as_posix()
    res = run(
        'sys.modules["scipy"] = None\n'
        "import cardiac_geometries_core as cgc; "
        f"cgc.biv_ellipsoid({path!r}, cell_type='hexahedron')"
    )
    assert res.returncode == 0, res.stderr
