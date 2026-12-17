"""The package works without gmsh, and a gmsh path says how to install it."""

import subprocess
import sys

BLOCK_GMSH = 'import sys; sys.modules["gmsh"] = None\n'


def run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", BLOCK_GMSH + code], capture_output=True, text=True, timeout=120
    )


def test_import_without_gmsh():
    res = run("import cardiac_geometries_core, cardiac_geometries_core.cli")
    assert res.returncode == 0, res.stderr


def test_gmsh_path_without_gmsh_raises():
    res = run("import cardiac_geometries_core as cgc; cgc.biv_ellipsoid('x.msh')")
    assert res.returncode != 0
    assert "ImportError" in res.stderr
    assert "pip install cardiac-geometries-core[gmsh]" in res.stderr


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
