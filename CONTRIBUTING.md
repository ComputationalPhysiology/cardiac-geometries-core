# Contributing

## Agent skill

`plugins/cardiac-geometries-core/skills/cardiac-geometries-core-meshing/` is an
[agent skill](https://agentskills.io) for users of the package, published through
`.claude-plugin/marketplace.json`. It names functions, keyword arguments, `geo` commands and
options, markers, defaults and numbers from the package, so it can go stale when the code changes.
`tests/test_agent_skill.py` checks that every name it uses exists, that its marker table and its
table of defaults match what the functions and the `geo` commands do, that the behaviour it warns
about is still there, and, when gmsh is the version the skill names, that the element counts it
quotes are what the package produces.

When you change the package:

- **when you add a feature, describe it in the skill in the same pull request**: a choice in
  `SKILL.md`, the details in the reference file it belongs to, and pitfalls in `gotchas.md`. The
  test cannot tell that a new feature is missing, so that part is up to you and the reviewer;
- when a change affects how the packages work together, check the "Related skills" section here and
  in the related repositories;
- run `python -m pytest tests/test_agent_skill.py` and update the skill where it fails (when a
  gotcha the test checks is fixed, say in the skill which release fixed it);
- when a change moves a number in a `<!-- verified: ... -->` comment that the test does not
  recompute (run times, the larger meshes), rerun what the comment describes and update the number;
- with another gmsh, update the counts in `meshes.md` and the version it names together;
- `plugin.json` has no version on purpose: installs follow the repository's commits, so a release
  needs no change to it.

## Building the docs

The docs are a [jupyter-book](https://jupyterbook.org) (version 1). The pages in
`docs/gallery/` are Python files that run when the docs are built: they make coarse meshes
with every generator and embed interactive pyvista views of them. Building the docs therefore
needs gmsh (with OpenCASCADE) and an offscreen OpenGL library (OSMesa).

To build them as CI does, in the same container, run from the repository root

```
scripts/build_docs.sh
```

Without Docker, use an environment that has gmsh and OSMesa (on Debian/Ubuntu
`apt-get install libosmesa6 libgl1`), then

```
python3 -m pip install -e ".[docs]"
jupyter-book build -W --keep-going .
```

and open `_build/html/index.html`. Executed pages are cached and only re-run when the page
itself changes, so after changing a generator run `jupyter-book clean .` first.
