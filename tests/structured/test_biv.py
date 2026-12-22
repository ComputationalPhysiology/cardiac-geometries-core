"""The BiV layout: ellipsoid helpers, edge tracing, biv_surface_blocks and biv_ellipsoid."""

import numpy as np
import pytest

from cardiac_geometries_core.structured import biv

LV_EPI = ((0.0, 0.0, 0.0), (2.2, 2.2, 4.5))
RV_IN = ((1.0, 0.0, 0.0), (2.8, 1.9, 3.9))
RV_OUT = ((1.0, 0.0, 0.0), (3.2, 2.3, 4.3))


def test_ellipsoid_ray_exit():
    ray = biv.ellipsoid_ray((1.0, 0.0, 0.0), (2.0, 1.0, 1.0))
    d = ray(np.array([[1.0, 0, 0], [5.0, 0, 0]]), np.array([[1.0, 0, 0], [0, 0, 1.0]]))
    assert d[0] == pytest.approx(2.0)
    assert np.isnan(d[1])


def test_ellipsoid_map_base_and_apex():
    m = biv.ellipsoid_map(*LV_EPI, base_z=1.0)
    th = np.linspace(0, 2 * np.pi, 9)
    assert np.allclose(m(np.ones_like(th), th)[:, 2], 1.0)
    assert np.allclose(m(np.zeros(1), np.zeros(1)), [[0, 0, -4.5]])


@pytest.mark.parametrize("rv, t_min", [(RV_IN, 0.28), (RV_OUT, 0.17)], ids=["cavity", "wall"])
def test_trace_edge_on_ellipsoids(rv, t_min):
    epi = biv.ellipsoid_map(*LV_EPI, base_z=1.0)
    edge = biv.trace_edge(epi, biv.ellipsoid_level(*rv), theta0=0.0)
    s = np.linspace(0, 1, 201)
    tt = edge(s)
    assert np.allclose(tt[[0, -1], 0], 1.0)  # ends on the base
    assert tt[0, 1] > 0 > tt[-1, 1]  # larger theta first
    assert np.abs(biv.ellipsoid_level(*rv)(epi(tt[:, 0], tt[:, 1]))).max() < 1e-6
    assert tt[:, 0].min() == pytest.approx(t_min, abs=0.02)  # the spike's values


def test_trace_edge_enclosing_apex_raises():
    epi = biv.ellipsoid_map(*LV_EPI, base_z=1.0)
    with pytest.raises(ValueError, match="encloses the apex"):
        biv.trace_edge(epi, biv.ellipsoid_level((1.0, 0, 0), (2.5, 3.0, 5.0)), theta0=0.0)
