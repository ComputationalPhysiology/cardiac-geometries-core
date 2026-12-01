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

- run `python -m pytest tests/test_agent_skill.py` and update the skill where it fails (when a
  gotcha the test checks is fixed, say in the skill which release fixed it);
- when a change moves a number in a `<!-- verified: ... -->` comment that the test does not
  recompute (run times, the larger meshes), rerun what the comment describes and update the number;
- with another gmsh, update the counts in `meshes.md` and the version it names together;
- `plugin.json` has no version on purpose: installs follow the repository's commits, so a release
  needs no change to it.
