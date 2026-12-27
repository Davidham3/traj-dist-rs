"""Analytical public-API regressions for spherical short arcs (KI-17)."""

import math

import pytest
import traj_dist_rs as td

RADIUS = 6_378_137.0


def _detour(length, x, y):
    def deg(metres):
        return math.degrees(metres / RADIUS)

    base = [[0.0, 0.0], [deg(length), 0.0]]
    return base, [base[0], [deg(x), deg(y)], base[1]]


@pytest.mark.parametrize("name,divisor", [("hausdorff", 1), ("sspd", 6)])
def test_short_arc_clamps_exterior_foot(name, divisor):
    length, x, y = 0.1, -0.005, 0.05
    a, b = _detour(length, x, y)
    # Right triangle on the equator: the nearest point is the start vertex.
    h = (
        math.sin(y / (2 * RADIUS)) ** 2
        + math.cos(y / RADIUS) * math.sin(x / (2 * RADIUS)) ** 2
    )
    expected = 2 * RADIUS * math.asin(math.sqrt(h)) / divisor
    assert getattr(td, name)(a, b, distance_type="spherical") == pytest.approx(
        expected, rel=0, abs=1e-12
    )
    metric = getattr(td.Metric, name)(distance_type="spherical")
    assert td.pdist([a, b], metric, parallel=False)[0] == pytest.approx(
        expected, rel=0, abs=1e-12
    )


@pytest.mark.parametrize("name,divisor", [("hausdorff", 1), ("sspd", 6)])
def test_arc_resolves_nearly_normal_probe(name, divisor):
    latitude = 89.9999995
    a = [[0.0, 0.0], [10.0, 0.0]]
    b = [a[0], [5.0, latitude], a[1]]
    # The foot lies on the equator at 5 degrees longitude.
    expected = RADIUS * math.radians(latitude) / divisor
    assert getattr(td, name)(a, b, distance_type="spherical") == pytest.approx(
        expected, rel=0, abs=1e-6
    )


@pytest.mark.parametrize("full", [False, True])
def test_short_arc_edwp_inserts_at_interior_foot(full):
    a, b = _detour(1.0, 0.5, 0.05)
    # Zero-cost shared endpoints, followed by a meridian projection of the apex;
    # the two coverage weights sum to one.
    result = td.edwp(a, b, distance_type="spherical", use_full_matrix=full)
    assert result.distance == pytest.approx(0.05, rel=0, abs=1e-12)
