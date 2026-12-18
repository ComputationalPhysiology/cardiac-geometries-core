"""The public quality checks: facet orientation and Jacobian determinants."""

import dataclasses

import pytest

from cardiac_geometries_core import structured
from cardiac_geometries_core.structured import check_facets_outward, jacobian_determinants


@pytest.mark.parametrize("order", [1, 2])
def test_jacobian_determinants_give_the_slab_volume(order):
    mesh = structured.slab(lx=2.0, ly=3.0, lz=0.5, dx=0.5, cell_type="hexahedron", order=order)
    det, w = jacobian_determinants(mesh)
    assert det.shape == (len(mesh.cells), len(w)) and det.min() > 0
    assert (det * w).sum() == pytest.approx(3.0)


@pytest.mark.parametrize("order", [1, 2])
def test_jacobian_determinants_tetrahedra_volume(order):
    mesh = structured.slab(lx=2.0, ly=3.0, lz=0.5, dx=0.5, cell_type="tetrahedron", order=order)
    det, w = jacobian_determinants(mesh)
    assert det.min() > 0
    assert (det * w).sum() == pytest.approx(3.0)


@pytest.mark.parametrize("cell_type", ["quadrilateral", "triangle"])
@pytest.mark.parametrize("order", [1, 2])
def test_jacobian_determinants_2d_are_positive(cell_type, order):
    mesh = structured.lv_ellipsoid_2D(cell_type=cell_type, order=order)
    det, w = jacobian_determinants(mesh)
    assert det.min() > 0
    assert (det * w).sum() > 0


def test_inverted_hexahedron_has_negative_determinant():
    mesh = structured.slab(lx=1.0, ly=1.0, lz=1.0, dx=1.0, cell_type="hexahedron")
    flipped = dataclasses.replace(mesh, cells=mesh.cells[:, [4, 5, 6, 7, 0, 1, 2, 3]])
    assert jacobian_determinants(flipped)[0].max() < 0


def test_check_facets_outward_passes_and_names_a_reversed_group():
    mesh = structured.slab(lx=1.0, ly=1.0, lz=1.0, dx=0.5, cell_type="hexahedron")
    check_facets_outward(mesh)
    i, g = next((i, g) for i, g in enumerate(mesh.groups) if g.dim == 2)
    bad = dataclasses.replace(g, entities=g.entities[:, [0, 3, 2, 1]])
    broken = dataclasses.replace(mesh, groups=mesh.groups[:i] + (bad,) + mesh.groups[i + 1 :])
    with pytest.raises(ValueError, match=f"{g.name}: {len(g.entities)} of {len(g.entities)}"):
        check_facets_outward(broken)


def test_check_facets_outward_needs_facet_groups():
    mesh = structured.slab(lx=1.0, ly=1.0, lz=1.0, dx=1.0, cell_type="hexahedron")
    bare = dataclasses.replace(mesh, groups=tuple(g for g in mesh.groups if g.dim != 2))
    with pytest.raises(ValueError, match="no facet groups"):
        check_facets_outward(bare)


def test_public_exports():
    for name in [
        "Block",
        "assemble",
        "check_conforming",
        "check_facets_outward",
        "corner_scaled_jacobians",
        "jacobian_determinants",
        "scaled_jacobians",
    ]:
        assert name in structured.__all__ and hasattr(structured, name)
