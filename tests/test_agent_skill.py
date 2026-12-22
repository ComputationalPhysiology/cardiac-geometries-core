"""The agent skill in plugins/cardiac-geometries-core: manifests, portability, and that everything
the skill names exists (functions, their keyword arguments and argument values, `geo` commands and
options, marker names and tags, the defaults it quotes), and that the numbers it quotes are what
the package produces. Names in other packages (gmsh, meshio, dolfinx) are not checked."""

from __future__ import annotations

import ast
import contextlib
import functools
import importlib
import inspect
import io
import json
import re
import textwrap
import typing
import warnings
from pathlib import Path
from typing import Any

import click
import numpy as np
import pytest

try:
    import gmsh
except ImportError:
    gmsh = None

# The checks that run gmsh need it; the checks of the skill's text, names and options do not, so
# they also run in the job without gmsh.
needs_gmsh = pytest.mark.skipif(gmsh is None, reason="These cases run gmsh, which is not installed")

import cardiac_geometries_core
from cardiac_geometries_core import cli

# Every test here checks the agent skill: deselect them all with `pytest -m "not agent_skill"`.
pytestmark = pytest.mark.agent_skill

ROOT = Path(__file__).resolve().parents[1]
REPO = "cardiac-geometries-core"
OWNER = "ComputationalPhysiology"
SKILL_NAME = "cardiac-geometries-core-meshing"
IMPORT_NAME = "cardiac_geometries_core"
CLI_PROG = "geo"
FORBIDDEN_TOOL_NAMES = (
    "AskUserQuestion",
    "TodoWrite",
    "Skill tool",
    "Agent tool",
    "subagent_type",
    "Bash tool",
    "Read tool",
)
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
FUNCTIONS: dict[str, Any] = {
    n: getattr(cardiac_geometries_core, n) for n in cardiac_geometries_core.__all__
}
# Heads of dotted names in code: the package as the skill writes it.
NAMESPACE: dict[str, Any] = {
    "cardiac_geometries_core": cardiac_geometries_core,
    "cgc": cardiac_geometries_core,
}
# Small sizes that make each geometry in well under a second, for the marker check.
COARSE: dict[str, dict[str, Any]] = {
    "lv_ellipsoid": {"psize_ref": 0.02},
    "lv_ellipsoid_flat_base": {"psize": 6.0},
    "prolate_lv_ellipsoid_flat_base": {"psize": 10.0},
    "prolate_lv_ellipsoid": {},
    "create_benchmark_geometry_land15": {},
    "lv_ellipsoid_2D": {},
    "biv_ellipsoid": {"char_length": 0.8},
    "slab": {"dx": 3.0, "mesh_backend": "gmsh"},
    "slab_in_bath": {"dx": 0.05, "bx": 0.1, "by": 0.1},
    "cylinder": {"verbose": False},
    "cylinder_racetrack": {"verbose": False},
    "cylinder_D_shaped": {"verbose": False},
    "cylinder_cut": {"verbose": False, "char_length": 10.0},
    "cylinder_elliptical": {"verbose": False},
}
# Names from gmsh, meshio, dolfinx and the shell that the skill writes as inline code.
EXTERNAL_NAMES = {
    "read_from_msh",
    "cell_data",
    "field_data",
    "General.BuildOptions",
    "python-gmsh",
    "python3-gmsh",
    "minSICN",
    "libGLU.so.1",
    "x86_64",
    "aarch64",
    "dolfinx.mesh.create_box",
    "cell_tags",
    "facet_tags",
    "physical_groups",
}
# Shorthand the skill uses in formulas (x = r_long cos(mu_base)), and the BiV markers before 1.4.
OTHER_NAMES = {"r_long", "r_short", "mu_base", "LV_ENDO", "RV_ENDO"}


def _marketplace() -> dict:
    return json.loads(MARKETPLACE.read_text(encoding="utf-8"))


def _plugin_dir() -> Path:
    (entry,) = _marketplace()["plugins"]
    return (ROOT / entry["source"]).resolve()


def _skill_dir() -> Path:
    return _plugin_dir() / "skills" / SKILL_NAME


def _skill_files() -> list[Path]:
    return sorted(_skill_dir().glob("*.md"))


def _skill_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in _skill_files())


def _read(filename: str) -> str:
    return (_skill_dir() / filename).read_text(encoding="utf-8")


def _python_blocks(text: str) -> list[str]:
    return [textwrap.dedent(b) for b in re.findall(r"```python\n(.*?)```", text, flags=re.S)]


def _without_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def _prose(text: str) -> str:
    return re.sub(r"```.*?```", "", _without_comments(text), flags=re.S)


def _inline_code(text: str) -> list[str]:
    # Inline code may wrap onto the next line in the Markdown source.
    return [" ".join(s.split()) for s in re.findall(r"`([^`]+)`", _prose(text))]


def _code_spans(text: str) -> list[str]:
    """Fenced code blocks and inline code: where the skill names API, commands and paths."""
    return re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S) + _inline_code(text)


def _frontmatter(text: str) -> dict[str, str]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    block = text.split("---\n", 2)[1]
    out = {}
    for line in block.splitlines():
        if line.strip():
            key, _, value = line.partition(":")
            out[key.strip()] = value.strip()
    return out


def _table_rows(text: str, header: str) -> list[list[str]]:
    """The body rows of the Markdown table whose header row starts with `header`, as cells."""
    lines = _prose(text).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def _group(pattern: str, text: str) -> str:
    """The first group of the pattern's first match in the text; fails the test without one."""
    m = re.search(pattern, text)
    assert m, f"{pattern!r} not found in {text[:80]!r}"
    return m.group(1)


def _says(filename: str, number: str) -> None:
    """The number is in the file's prose or code, not only in a `verified` comment (which may
    quote more digits and so hide a changed number)."""
    text = " ".join(_without_comments(_read(filename)).split())  # a number may wrap a line
    assert number in text, f"{filename} should quote {number}"


# The quoted counts are from one platform; the same gmsh gives counts about 1% off on another
# (Linux arm64 and x86_64), so they are compared to within this fraction
COUNT_TOLERANCE = 0.05


def _close(measured: int, quoted: int) -> bool:
    return abs(measured - quoted) <= COUNT_TOLERANCE * quoted


def _count(cell: str) -> int:
    return int(_group(r"([\d,]+)", cell).replace(",", ""))


def _quoted_elements(geometry: str, size: str) -> int:
    """The element count meshes.md's size table quotes for the row whose geometry cell starts with
    `geometry` (empty geometry cells continue the row above) and whose size cell starts with
    `size`."""
    current = ""
    for row in _table_rows(_read("meshes.md"), "| Geometry | Size |"):
        current = row[0] or current
        if current.startswith(geometry) and " ".join(row[1].split()).startswith(size):
            return _count(row[2])
    raise AssertionError(f"meshes.md's table has no row {geometry} / {size}")


def _section(filename: str, heading: str) -> str:
    """The prose of the section under the `## ` heading that starts with `heading`."""
    text = _prose(_read(filename))
    start = text.index("## " + heading)
    end = text.find("\n## ", start + 1)
    return " ".join(text[start : end if end >= 0 else None].split())


def _quiet(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Call a geometry function without the lines some of them print."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.filterwarnings("ignore", "slab_in_bath is deprecated", DeprecationWarning)
        return func(*args, **kwargs)


def _command(name: str) -> click.Command:
    return cli.app.commands[name.replace("_", "-").lower()]


# --- Manifests and portability ---------------------------------------------------------------


def test_skill_uses_this_checkout():
    """The names below are checked against the package this file sits next to. With a
    non-editable install or another worktree's editable install they are checked against that
    copy instead, so say so rather than fail."""
    here = Path(cardiac_geometries_core.__file__).resolve().parent
    if here != ROOT / "src" / IMPORT_NAME:
        pytest.skip(f"{IMPORT_NAME} is imported from {here}, not this checkout")


def test_marketplace_manifest():
    data = _marketplace()
    assert data["name"] == REPO
    assert data["owner"]["name"]
    (entry,) = data["plugins"]
    assert entry["name"] == REPO
    assert entry["source"] == f"./plugins/{REPO}"
    assert (_plugin_dir() / ".claude-plugin" / "plugin.json").is_file()


def test_plugin_manifest_has_no_version():
    """Without a version, plugin installs follow the repository's commits; a version would hold
    users on it until someone remembers to change it at release."""
    plugin = json.loads(
        (_plugin_dir() / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
    )
    assert plugin["name"] == REPO
    assert "version" not in plugin
    (entry,) = _marketplace()["plugins"]
    assert "version" not in entry


def test_skill_frontmatter_is_portable_and_small():
    text = _read("SKILL.md")
    meta = _frontmatter(text)
    assert set(meta) <= {"name", "description", "license", "metadata"}, set(meta)
    assert meta["name"] == SKILL_NAME
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", meta["name"]) and len(meta["name"]) <= 64
    assert 0 < len(meta["description"]) <= 1024
    assert len(text.splitlines()) < 500
    assert (_skill_dir() / "gotchas.md").is_file()


def test_skill_portable_wording():
    """No agent-specific tool names, and no slash commands, in the skill's instructions."""
    text = _skill_text()
    hits = [name for name in FORBIDDEN_TOOL_NAMES if name in text]
    hits += re.findall(r"(?<![\w/.:-])/(?:plugin|skills?|mcp|agents)\b", _prose(text))
    assert not hits, f"agent-specific names in the skill: {hits}"


def test_skill_relative_links_resolve():
    for path in _skill_files():
        for target in re.findall(
            r"\]\(([^)\s#]+)(?:#[^)]*)?\)", _prose(path.read_text(encoding="utf-8"))
        ):
            if re.match(r"[a-z]+:", target):
                continue
            assert (path.parent / target).exists(), f"{path.name}: broken link {target}"


def test_skill_repo_paths_exist():
    """Every link to a file in this repository on GitHub, and every backticked path into it
    (`src/...`, `tests/...`), points to a file that exists."""
    text = _skill_text()
    paths = set(re.findall(rf"github\.com/{OWNER}/{REPO}/(?:blob|tree)/main/([^)\s>#`]+)", text))
    for span in _code_spans(text):
        paths |= set(re.findall(r"(?<![\w/.-])((?:src|tests)/[\w./-]*\w)", span))
    missing = sorted(p for p in paths if not (ROOT / p.rstrip("/")).exists())
    assert not missing, f"files that do not exist: {missing}"


# --- Names -----------------------------------------------------------------------------------


def _resolve(dotted: str) -> Any:
    head, *rest = dotted.split(".")
    obj: Any = NAMESPACE[head]
    for attr in rest:
        obj = getattr(obj, attr)
    return obj


def test_skill_package_names_resolve():
    """Every dotted name the skill writes in code (`cgc.lv_ellipsoid`,
    `cardiac_geometries_core.slab`) exists, and every bare name of a geometry function it writes as
    inline code (`biv_ellipsoid`) is one."""
    text = _skill_text()
    heads = "|".join(sorted(NAMESPACE, key=len, reverse=True))
    pattern = rf"(?<![\w/.-])((?:{heads})(?:\.[A-Za-z_]\w*)+)"
    names = {n for span in _code_spans(text) for n in re.findall(pattern, span)}
    assert names, f"the skill should name {IMPORT_NAME} functions"
    bad = []
    for name in sorted(names):
        try:
            _resolve(name)
        except AttributeError:
            bad.append(name)
    # `lv_ellipsoid_x`, `cylinder_y`, `slab_z`: names shaped like the package's functions
    shaped = r"(?:lv|prolate|biv|slab|cylinder|create_benchmark)\w*"
    bare = {s for s in _inline_code(text) if re.fullmatch(shaped, s) and "_" in s}
    bad += sorted(n for n in bare if n not in FUNCTIONS and n not in _known_names())
    assert not bad, f"unknown {IMPORT_NAME} names: {bad}"


def _cli_options(cmd: click.Command) -> set[str]:
    return {o for p in cmd.params for o in (*p.opts, *p.secondary_opts)} | {"--help"}


def _invocations(text: str) -> list[list[str]]:
    """Token lists after `geo` in every command line the skill shows (also after
    `docker run ... image`, whose entry point is `geo`)."""
    out = []
    for span in _code_spans(text):
        for line in span.splitlines():
            line = line.split(" #", 1)[0].strip()
            m = re.search(rf"(?:^|[\s;&|(]){CLI_PROG}((?:\s+\S+)*)", line)
            if not m:
                m = re.search(r"cardiac-geometries-core:[\w.]+((?:\s+\S+)*)", line)
            if m:
                out.append(m.group(1).split())
    return out


def test_skill_cli_invocations_exist():
    calls = _invocations(_skill_text())
    assert calls, f"the skill should show {CLI_PROG} commands"
    bad = []
    for tokens in calls:
        cmd: click.Command = cli.app
        for tok in tokens:
            if tok.startswith("<") or tok in {"...", "…", "\\"}:
                continue
            if tok.startswith("--"):
                opt = tok.split("=", 1)[0]
                if opt not in _cli_options(cmd):
                    bad.append(f"{' '.join(tokens)}: {opt}")
            elif not tok.startswith("-") and isinstance(cmd, click.Group):
                if tok not in cmd.commands:
                    bad.append(f"{' '.join(tokens)}: no command {tok}")
                    break
                cmd = cmd.commands[tok]
    every = set().union(*(_cli_options(c) for c in cli.app.commands.values()))
    inline = {s for s in _inline_code(_skill_text()) if re.fullmatch(r"--[\w-]+", s)}
    bad += sorted(f"{o}: not an option of any {CLI_PROG} command" for o in inline - every)
    assert not bad, f"unknown CLI commands/options: {bad}"


class _Checker(ast.NodeVisitor):
    """Check calls into the package against signatures: keyword arguments, the number of
    positional arguments, and `Literal` argument values (`cylinder_cut(mode=...)`)."""

    def __init__(self) -> None:
        self.env: dict[str, Any] = {**NAMESPACE, **FUNCTIONS}
        self.problems: list[str] = []
        self.calls = 0

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.module.split(".")[0] == IMPORT_NAME:
            module = importlib.import_module(node.module)
            for alias in node.names:
                try:
                    self.env[alias.asname or alias.name] = getattr(module, alias.name)
                except AttributeError:
                    self.problems.append(f"from {node.module} import {alias.name}: no such name")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] == IMPORT_NAME:
                self.env[alias.asname or IMPORT_NAME] = cardiac_geometries_core

    def _lookup(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Name):
            return self.env.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self._lookup(node.value)
            if base is cardiac_geometries_core:
                if not hasattr(base, node.attr):
                    self.problems.append(f"{ast.unparse(node)}: no such function")
                    return None
                return getattr(base, node.attr)
        return None

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        target = self._lookup(node.func)
        if not inspect.isfunction(target) or not target.__module__.startswith(IMPORT_NAME):
            return
        self.calls += 1
        params = inspect.signature(target).parameters
        hints = typing.get_type_hints(target)
        call = ast.unparse(node)
        if len(node.args) > len(params):
            self.problems.append(f"{call}: too many positional arguments")
        given = list(zip(params, node.args)) + [(kw.arg, kw.value) for kw in node.keywords]
        for name, value in given:
            if name is None:
                continue
            if name not in params:
                self.problems.append(f"{call}: no keyword argument {name!r}")
                continue
            hint = hints.get(name)
            if typing.get_origin(hint) is typing.Literal and isinstance(value, ast.Constant):
                if value.value not in typing.get_args(hint):
                    self.problems.append(f"{call}: {name} cannot be {value.value!r}")


def test_skill_python_uses_existing_api():
    """Every import, function, keyword argument and `Literal` argument value the skill's Python
    (fenced blocks, and inline calls such as `slab(dx=0.5)`) uses exists."""
    problems = []
    calls = 0
    sources = [
        (f"{p.name} blocks", _python_blocks(p.read_text(encoding="utf-8"))) for p in _skill_files()
    ]
    sources += [(s, [s]) for s in _inline_code(_skill_text()) if re.search(r"\w\(", s)]
    for label, codes in sources:
        checker = _Checker()
        for code in codes:
            try:
                tree = ast.parse(code)
            except SyntaxError:
                if label.endswith("blocks"):
                    raise
                continue
            checker.visit(tree)
        problems += [f"{p}  [in: {label[:60]}]" for p in checker.problems]
        calls += checker.calls
    assert calls, f"the skill should show calls into {IMPORT_NAME}"
    assert not problems, "\n".join(problems)


# Rows of the marker table for a variant of a geometry: the words in the row's first cell, and
# the arguments that make it.
VARIANTS: dict[str, dict[str, Any]] = {
    "floor and roof": {"floor_thickness": 2.0, "roof_thickness": 2.0},
    "floor only": {"floor_thickness": 2.0},
    "no side margins": {"bx": 0.0, "by": 0.0},
    "apex off the axis": {"mu_apex_endo": -2.8, "mu_apex_epi": -2.9},
}


@functools.lru_cache(maxsize=None)
def _markers(name: str, variant: str = "") -> frozenset[tuple[str, int]]:
    """The physical groups (name, tag) the geometry function writes, at a coarse size."""
    kwargs = {**COARSE[name], **VARIANTS.get(variant, {})}
    path = _quiet(FUNCTIONS[name], Path(_marker_dir()) / f"{name}{variant}.msh", **kwargs)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.open(str(path))
        return frozenset(
            (gmsh.model.getPhysicalName(dim, tag), tag)
            for dim, tag in gmsh.model.getPhysicalGroups()
        )
    finally:
        gmsh.finalize()


@functools.lru_cache(maxsize=None)
def _marker_dir() -> str:
    import tempfile

    return tempfile.mkdtemp(prefix="cgc-skill-")


def _known_names() -> set[str]:
    """Functions, their keyword arguments and `Literal` values, CLI commands and option names, and
    marker names."""
    names = set(FUNCTIONS)
    for func in FUNCTIONS.values():
        params = inspect.signature(func).parameters
        names |= set(params) | {p.default for p in params.values() if isinstance(p.default, str)}
        for hint in typing.get_type_hints(func).values():
            if typing.get_origin(hint) is typing.Literal:
                names |= {str(v) for v in typing.get_args(hint)}
    for name, cmd in cli.app.commands.items():
        names.add(name)
        names |= {o.lstrip("-") for o in _cli_options(cmd)} | {p.name for p in cmd.params if p.name}
    return names


@needs_gmsh
def test_skill_marker_table():
    """geometries.md's marker table gives, for every geometry function (and the variants it
    lists), exactly the markers (name and tag) the function writes."""
    rows = _table_rows(_read("geometries.md"), "| Function | Markers")
    table = {}
    for cells in rows:
        func = _group(r"^`(\w+)`", cells[0])
        variant = next((v for v in VARIANTS if v in cells[0]), "")
        pairs = re.findall(r"`(\w+)` (\d+)", " ".join(cells[1:]))
        table[func, variant] = frozenset((n, int(t)) for n, t in pairs)
    assert {f for f, _ in table} == set(FUNCTIONS), {f for f, _ in table} ^ set(FUNCTIONS)
    assert {v for _, v in table} == {"", *VARIANTS}, "every variant should have a row"
    wrong = {k: sorted(table[k] ^ _markers(*k)) for k in table if table[k] != _markers(*k)}
    assert not wrong, f"markers in the table that differ from the mesh: {wrong}"


def _table_marker_names() -> set[str]:
    """The marker names in geometries.md's marker table (`test_skill_marker_table` checks the
    table against the meshes)."""
    rows = _table_rows(_read("geometries.md"), "| Function | Markers")
    return {n for cells in rows for n, _ in re.findall(r"`(\w+)` (\d+)", " ".join(cells[1:]))}


def test_skill_prose_names_exist():
    """Every identifier-like name the skill writes as inline code with an underscore or a digit
    (`psize_ref`, `r_long_epi`, `X0`, `BathZ1`) is a function, keyword argument, `Literal` value,
    CLI command or option, marker name, a name its own blocks define, or a known name of gmsh,
    meshio or dolfinx. Quoted names (`"racetrack"`, `"ENDO"`, `"y0"`) likewise."""
    markers = _table_marker_names()
    bound = set()
    for block in _python_blocks(_skill_text()):
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node, ast.FunctionDef):
                bound.add(node.name)
    allowed = _known_names() | markers | bound | EXTERNAL_NAMES | OTHER_NAMES
    spans = _inline_code(_skill_text())
    bare = {s for s in spans if re.fullmatch(r"[A-Za-z][\w.-]*", s) and re.search(r"[_\d]", s)}
    bare = {s for s in bare if not re.fullmatch(r"[\d.]+|v?\d[\w.]*", s)}  # numbers, versions
    quoted = {m for s in spans for m in re.findall(r"^\"(\w+)\"$", s)}
    missing = sorted(n for n in bare if n not in allowed and n.rstrip(".") not in allowed)
    missing += sorted(f'"{n}"' for n in quoted if n not in allowed)
    assert bare and quoted, "the skill should name arguments and markers"
    assert not missing, f"unknown names: {missing}"
    unused = sorted(n for n in EXTERNAL_NAMES if n not in "\n".join(spans))
    assert not unused, f"no longer used by the skill, remove from EXTERNAL_NAMES: {unused}"


# `geo` options named differently from the Python argument they set.
CLI_RENAMES = {
    "ri": "inner_radius",
    "ro": "outer_radius",
    "rix": "inner_radius_x",
    "riy": "inner_radius_y",
    "rox": "outer_radius_x",
    "roy": "outer_radius_y",
}


def _value(cell: str) -> float | None:
    """A number in a table cell; `None` for the Python default `None`."""
    cell = cell.strip("` ")
    return None if cell == "None" else float(cell)


def _same(a: float | None, b: float | None) -> bool:
    return a is None and b is None or (a is not None and b is not None and bool(np.isclose(a, b)))


def test_skill_defaults_table():
    """geometries.md's table of defaults gives the Python and `geo` defaults it quotes correctly,
    and lists every argument whose default differs between the two."""
    rows = _table_rows(_read("geometries.md"), "| Function | Argument | Python | `geo` |")
    seen, bad = set(), []
    for func_cell, arg_cell, py_cell, cli_cell in rows:
        func = _group(r"^`(\w+)`", func_cell)
        arg = _group(r"^`(\w+)`", arg_cell)
        opt = re.search(r"`(--[\w-]+)`", arg_cell)
        option = opt.group(1) if opt else "--" + arg.replace("_", "-")
        (param,) = [p for p in _command(func).params if option in p.opts]
        assert CLI_RENAMES.get(param.name, param.name) == arg, f"{option} does not set {arg}"
        default = inspect.signature(FUNCTIONS[func]).parameters[arg].default
        if not _same(_value(py_cell), default):
            bad.append(f"{func}.{arg}: Python default {default}, table {py_cell}")
        if not _same(_value(cli_cell), param.default):
            bad.append(f"{func} {option}: geo default {param.default}, table {cli_cell}")
        seen.add((func, arg))
    for func, f in FUNCTIONS.items():
        if func.replace("_", "-").lower() not in cli.app.commands:
            continue
        params = inspect.signature(f).parameters
        for p in _command(func).params:
            arg = CLI_RENAMES.get(p.name or "", p.name or "")
            if arg not in params or arg == "verbose" or not isinstance(p.default, (int, float)):
                continue
            if not _same(p.default, params[arg].default) and (func, arg) not in seen:
                bad.append(f"{func}.{arg}: defaults differ but the table does not say so")
    assert rows and not bad, "\n".join(bad)


# --- Behaviour and numbers the skill quotes --------------------------------------------------


def _gmsh_version_quoted() -> str:
    return _group(r"gmsh (\d+\.\d+\.\d+)", _without_comments(_read("meshes.md")))


def _mesh_stats(path: Path) -> tuple[int, int]:
    """(number of top-dimension elements, number of boundary triangles without a marker)."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.open(str(path))
        _, _, nodes = gmsh.model.mesh.getElements(3)
        tets = np.concatenate([n.reshape(-1, 4) for n in nodes])
        faces = np.sort(
            np.concatenate(
                [tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]
            ),
            axis=1,
        )
        unique, count = np.unique(faces, axis=0, return_counts=True)
        boundary = {tuple(f) for f in unique[count == 1]}
        marked = set()
        for dim, tag in gmsh.model.getPhysicalGroups(2):
            for entity in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
                _, _, tri = gmsh.model.mesh.getElements(2, entity)
                marked |= {tuple(sorted(t)) for t in tri[0].reshape(-1, 3)}
        return len(tets), len(boundary - marked)
    finally:
        gmsh.finalize()


def test_skill_geometry_numbers(tmp_path):
    """Positions that follow from the geometry, not the mesh: where each LV ellipsoid puts its
    apex and base, and the slant of `lv_ellipsoid`'s base with its Python defaults."""
    d = {k: p.default for k, p in inspect.signature(FUNCTIONS["lv_ellipsoid"]).parameters.items()}
    epi = d["r_long_epi"] * np.cos(d["mu_base_epi"])
    endo = d["r_long_endo"] * np.cos(d["mu_base_endo"])
    _says("gotchas.md", f"x {epi:.4f} to {endo:.4f}")
    flat = inspect.signature(FUNCTIONS["lv_ellipsoid_flat_base"]).parameters
    _says("geometries.md", f"x = {flat['quota_base'].default:g}")
    biv = inspect.signature(FUNCTIONS["biv_ellipsoid"]).parameters
    _says("geometries.md", f"z = {-biv['lv_radius_z'].default:g}")


@needs_gmsh
def test_skill_behaviour_claims(tmp_path):
    """Behaviour gotchas.md describes for 1.7 and later. When the package changes one of these,
    this fails: update the skill for both the old and the new behaviour."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("mine")
        models = gmsh.model.list()
        _quiet(cardiac_geometries_core.slab, tmp_path / "a.msh", dx=3.0, mesh_backend="gmsh")
        assert gmsh.isInitialized(), "a geometry call ends the caller's gmsh session again"
        assert gmsh.model.list() == models and gmsh.model.getCurrent() == "mine"
        assert gmsh.option.getNumber("General.Verbosity") == 0
    finally:
        gmsh.finalize()

    path = _quiet(cardiac_geometries_core.slab, tmp_path / "b.vtk", dx=3.0, mesh_backend="gmsh")
    assert path.suffix == ".msh"

    with pytest.raises(ValueError, match="inner_radius"):
        cardiac_geometries_core.cylinder(tmp_path / "c.msh", inner_radius=20, outer_radius=15)
    path = cardiac_geometries_core.cylinder(
        tmp_path / "c.msh", inner_radius=20, outer_radius=15, verbose=False, mesh_backend="gmsh"
    )
    gmsh.initialize()
    gmsh.open(str(path))
    assert not len(gmsh.model.mesh.getElements(3)[1]), "inverted radii no longer give an empty mesh"
    gmsh.finalize()

    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.warns(DeprecationWarning, match="slab_in_bath"):
        cardiac_geometries_core.slab_in_bath(tmp_path / "d.msh", dx=0.05)
    lines = out.getvalue().count("\n")
    assert lines >= 10, "slab_in_bath no longer prints its surfaces"
    _says("gotchas.md", f"prints {lines} lines")
    assert ("y0", 3) in _markers("slab_in_bath"), "slab_in_bath's marker y0 was renamed"

    # base_cut_z=0 raised before 1.7; it meshes now
    _quiet(cardiac_geometries_core.biv_ellipsoid, tmp_path / "e.msh", base_cut_z=0.0)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("meshing failed")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(gmsh.model.mesh, "generate", fail)
        with pytest.raises(RuntimeError, match="meshing failed"):
            _quiet(cardiac_geometries_core.slab, tmp_path / "f.msh", dx=3.0, mesh_backend="gmsh")
    assert not gmsh.isInitialized(), "a failed call leaves gmsh initialized again"
    lv = dict(r_short_endo=7.0, r_short_epi=10.0, r_long_endo=17.0, r_long_epi=20.0, psize_ref=3.0)
    cardiac_geometries_core.lv_ellipsoid(tmp_path / "g.msh", **lv)


def _outward(path: Path, name: str) -> tuple[int, int]:
    """(triangles of the marker that point out of the volume, triangles of the marker)."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.open(str(path))
        tags, x, _ = gmsh.model.mesh.getNodes()
        x = x.reshape(-1, 3)[np.argsort(tags)]
        _, _, nodes = gmsh.model.mesh.getElements(3)
        tets = np.concatenate([n.reshape(-1, 4) for n in nodes]) - 1
        owner = {
            tuple(sorted(f)): t for t in tets for f in (t[:3], t[[0, 1, 3]], t[[0, 2, 3]], t[1:])
        }
        (tag,) = [
            t
            for d, t in gmsh.model.getPhysicalGroups(2)
            if gmsh.model.getPhysicalName(d, t) == name
        ]
        out = total = 0
        for entity in gmsh.model.getEntitiesForPhysicalGroup(2, tag):
            for a, b, c in gmsh.model.mesh.getElements(2, entity)[2][0].reshape(-1, 3) - 1:
                centre = x[owner[tuple(sorted((a, b, c)))]].mean(axis=0)
                out += np.dot(np.cross(x[b] - x[a], x[c] - x[a]), x[a] - centre) > 0
                total += 1
        return out, total
    finally:
        gmsh.finalize()


def _group_x_range(path: Path, name: str) -> float:
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.open(str(path))
        (d, tag) = [
            (d, t)
            for d, t in gmsh.model.getPhysicalGroups()
            if gmsh.model.getPhysicalName(d, t) == name
        ][0]
        x = gmsh.model.mesh.getNodesForPhysicalGroup(d, tag)[1].reshape(-1, 3)
        return float(np.ptp(x[:, 0]))
    finally:
        gmsh.finalize()


@needs_gmsh
def test_skill_lv_and_biv_claims(tmp_path):
    """The LV's ring markers run along the ventricle, the surface triangles' orientation differs
    between the two LV functions, and an RV offset just below the default, which dropped the `LV`
    marker before 1.7, now marks every surface. When the package changes one of these, this
    fails: update the skill."""
    lv = dict(r_short_endo=7.0, r_short_epi=10.0, r_long_endo=17.0, r_long_epi=20.0)
    angled = cardiac_geometries_core.lv_ellipsoid(tmp_path / "a.msh", psize_ref=3.0, **lv)
    flat = cardiac_geometries_core.lv_ellipsoid_flat_base(tmp_path / "f.msh", **lv)
    assert _group_x_range(flat, "EPIRING") > 20, "EPIRING is now the base ring"
    assert _group_x_range(flat, "ENDORING") > 20, "ENDORING is now the base ring"
    assert _outward(angled, "ENDO")[0] == 0, "lv_ellipsoid's triangles now point out"
    structured = cardiac_geometries_core.lv_ellipsoid_flat_base(
        tmp_path / "n.msh", mesh_backend="numpy"
    )
    for name in ("ENDORING", "EPIRING"):
        assert _group_x_range(structured, name) < 1e-9, f"numpy {name} is no longer the base ring"
    for name in ("ENDO", "EPI", "BASE"):
        out, total = _outward(structured, name)
        assert out == total > 0, f"numpy LV's {name} no longer all points out"
    out, total = _outward(flat, "ENDO")
    assert out == total, "lv_ellipsoid_flat_base's triangles no longer all point out"
    assert (
        _outward(
            cardiac_geometries_core.cylinder(
                tmp_path / "c.msh", verbose=False, mesh_backend="gmsh"
            ),
            "INSIDE",
        )[0]
        == 0
    )
    numpy_cylinder = cardiac_geometries_core.cylinder(tmp_path / "n.msh", floor_thickness=3.0)
    for name in ("INSIDE", "OUTSIDE", "TOP", "BOTTOM", "INSIDE_BOTTOM"):
        out, total = _outward(numpy_cylinder, name)
        assert out == total > 0, f"numpy cylinder's {name} no longer all points out"
    for offset in (0.99, 0.5):
        biv = _quiet(cardiac_geometries_core.biv_ellipsoid, tmp_path / "b.msh", rv_offset_x=offset)
        gmsh.initialize()
        gmsh.open(str(biv))
        names = {gmsh.model.getPhysicalName(d, t) for d, t in gmsh.model.getPhysicalGroups()}
        gmsh.finalize()
        assert {"EPI", "BASE", "LV", "RV"} <= names, f"rv_offset_x={offset} drops a marker again"
        assert _mesh_stats(biv)[1] == 0, f"rv_offset_x={offset} leaves triangles unmarked again"


@needs_gmsh
def test_skill_mesh_numbers(tmp_path):
    """Element counts meshes.md quotes, and the unmarked boundary triangles gotchas.md quotes for
    slab_in_bath, to within COUNT_TOLERANCE. Meshes differ between gmsh versions, so this runs only
    with the version the skill names."""
    quoted = _gmsh_version_quoted()
    if not gmsh.__version__.startswith(quoted):
        pytest.skip(f"the skill quotes gmsh {quoted}, this is gmsh {gmsh.__version__}")
    bad = []

    def check(geometry: str, size: str, path: Path) -> None:
        n, _ = _mesh_stats(path)
        expected = _quoted_elements(geometry, size)
        if not _close(n, expected):
            bad.append(f"{geometry} {size}: meshes.md quotes {expected:,} tets, made {n:,}")

    lv = dict(r_short_endo=7.0, r_short_epi=10.0, r_long_endo=17.0, r_long_epi=20.0)
    for psize in (3, 2, 1):
        path = cardiac_geometries_core.lv_ellipsoid(tmp_path / "lv.msh", psize_ref=psize, **lv)
        check("`lv_ellipsoid`, radii 7/10/17/20", f"`psize_ref` {psize}", path)
    for dx in (1, 0.5):
        path = _quiet(
            cardiac_geometries_core.slab, tmp_path / "slab.msh", dx=dx, mesh_backend="gmsh"
        )
        check("`slab` 20 × 7 × 3", f"`dx` {dx}", path)
    path = _quiet(cardiac_geometries_core.biv_ellipsoid, tmp_path / "biv.msh")
    check("`biv_ellipsoid`, defaults", "`char_length` 0.4", path)

    path = _quiet(cardiac_geometries_core.slab_in_bath, tmp_path / "s.msh", dx=0.05)
    _, unmarked = _mesh_stats(path)
    boundary = _boundary_triangles(path)
    section = _section("gotchas.md", "`slab_in_bath` with its Python defaults")
    q_unmarked, q_boundary = (
        int(x) for x in re.search(r"(\d+) of (\d+) boundary triangles", section).groups()
    )
    if not (_close(unmarked, q_unmarked) and _close(boundary, q_boundary)):
        bad.append(
            f"slab_in_bath: gotchas.md quotes {q_unmarked} of {q_boundary} unmarked, "
            f"made {unmarked} of {boundary}"
        )
    assert not bad, "\n".join(bad)


def _boundary_triangles(path: Path) -> int:
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.open(str(path))
        _, _, nodes = gmsh.model.mesh.getElements(3)
        tets = np.concatenate([n.reshape(-1, 4) for n in nodes])
        faces = np.sort(
            np.concatenate(
                [tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]
            ),
            axis=1,
        )
        _, count = np.unique(faces, axis=0, return_counts=True)
        return int((count == 1).sum())
    finally:
        gmsh.finalize()
