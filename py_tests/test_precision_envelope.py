"""Precision envelope of the euclidean segment kernel.

Two things live here. The endpoint-coincidence tests pin an rc.7 fix: an identical pair
now returns exactly `0` for the two segment-based measures too. The snap-band tests pin
inherited behaviour that the documentation commits to in
``mk_docs/docs/known_limitations.md`` ("Numerical notes"); it is not an rc.7 change, so
touching it means a CHANGELOG entry, not a docstring.
"""

import math

import pytest
import traj_dist_rs

# One long segment on the x axis. `WIDTH` is the width of the snap band described below.
L = 1_000_000.0
WIDTH = L * 1e-5  # 10 m
SEGMENT = [[0.0, 0.0], [L, 0.0]]

# The shape whose euclidean sspd measured 1.0467283057891835e-16 before the rc.7
# endpoint guard, and the same shape scaled up to where overflow makes the artifact read
# four orders of magnitude larger.
SKEW = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
SKEW_HUGE = [[x * 1e155, y * 1e155] for x, y in SKEW]


def kernel_answer(off, perp=0.0):
    """The value the point-to-segment kernel gives for a single point.

    ``t1`` contains all of ``SEGMENT`` and repeats the probe point twice. That makes
    spd(t2 -> t1) exactly 0 and leaves spd(t1 -> t2) as the mean of four copies of the
    kernel answer, so sspd - which averages the two directions - is kernel / 4.

    The probe is never a vertex of ``SEGMENT``, so the endpoint guard does not apply and
    this measures the interior branch.
    """
    point = [off, perp]
    t1 = [[0.0, 0.0], [L, 0.0], point, list(point)]
    return traj_dist_rs.sspd(t1, SEGMENT, distance_type="euclidean") * 4


class TestEndpointCoincidence:
    """A point that IS one of a segment's endpoints scores exactly 0.

    The projection parameter is `dot / (seg_len * seg_len)`, and for the segment's own end
    vertex it rounds to `1.0 - 1 ulp` often enough to take the interior branch, whose
    perpendicular residual is ~1e-15 of the coordinate scale. traj-dist has no guard and
    still returns that residual, so these assertions are a deliberate divergence.
    """

    @pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8, 1e155, 1e200, 1e300])
    @pytest.mark.parametrize("name", ["sspd", "hausdorff"])
    def test_segment_measures_are_exact_zero_for_identical_input(self, name, scale):
        traj = [[x * scale, y * scale] for x, y in SKEW]

        assert getattr(traj_dist_rs, name)(traj, traj, distance_type="euclidean") == 0.0

    @pytest.mark.parametrize("name", ["sspd", "hausdorff"])
    def test_segment_measures_are_exact_zero_in_spherical_too(self, name):
        assert getattr(traj_dist_rs, name)(SKEW, SKEW, distance_type="spherical") == 0.0

    def test_every_algorithm_is_exact_zero(self):
        """All ten measures, at a scale where `dx*dx + dy*dy` overflows."""
        calls = {
            "sspd": lambda: traj_dist_rs.sspd(
                SKEW_HUGE, SKEW_HUGE, distance_type="euclidean"
            ),
            "hausdorff": lambda: traj_dist_rs.hausdorff(
                SKEW_HUGE, SKEW_HUGE, distance_type="euclidean"
            ),
            "dtw": lambda: (
                traj_dist_rs.dtw(
                    SKEW_HUGE, SKEW_HUGE, distance_type="euclidean"
                ).distance
            ),
            "edwp": lambda: (
                traj_dist_rs.edwp(
                    SKEW_HUGE, SKEW_HUGE, distance_type="euclidean"
                ).distance
            ),
            "discrete_frechet": lambda: (
                traj_dist_rs.discrete_frechet(
                    SKEW_HUGE, SKEW_HUGE, distance_type="euclidean"
                ).distance
            ),
            "frechet": lambda: traj_dist_rs.frechet(SKEW_HUGE, SKEW_HUGE),
            "lcss": lambda: (
                traj_dist_rs.lcss(
                    SKEW_HUGE, SKEW_HUGE, eps=1.0, distance_type="euclidean"
                ).distance
            ),
            "edr": lambda: (
                traj_dist_rs.edr(
                    SKEW_HUGE, SKEW_HUGE, eps=1.0, distance_type="euclidean"
                ).distance
            ),
            "erp": lambda: (
                traj_dist_rs.erp(
                    SKEW_HUGE, SKEW_HUGE, distance_type="euclidean", g=[0.0, 0.0]
                ).distance
            ),
            "erp_compat_traj_dist": lambda: (
                traj_dist_rs.erp_compat_traj_dist(
                    SKEW_HUGE, SKEW_HUGE, distance_type="euclidean", g=[0.0, 0.0]
                ).distance
            ),
        }
        for name, call in calls.items():
            assert call() == 0.0, (
                f"{name} is no longer exact for identical input at 1e155"
            )

    def test_coincidence_guard_does_not_swallow_invalid_coordinates(self):
        nan = [[float("nan"), 1.0], [2.0, 2.0]]
        for fn in (traj_dist_rs.sspd, traj_dist_rs.hausdorff):
            with pytest.raises(traj_dist_rs.TrajDistError, match="NonFiniteCoordinate"):
                fn(nan, SKEW, distance_type="euclidean")

    def test_non_vertex_on_path_point_is_still_scored(self):
        """The guard is bit-equality, not "close to a vertex": an on-path point that is
        not a vertex keeps the band error below, so exactness is not proximity."""
        assert kernel_answer(5.0) == pytest.approx(5.0, rel=1e-12)


class TestEndpointSnapBand:
    """Inside the first 1e-5 of a segment the kernel scores the distance to the
    segment's *start* instead of the perpendicular distance.

    traj-dist does the same (`u < 1e-5` where this library uses `t <= 1e-5`). The
    approximation is inherited deliberately: removing it would move every SSPD and
    Hausdorff number, so it is pinned here rather than fixed.
    """

    @pytest.mark.parametrize("off", [1.0, 5.0, 9.999, WIDTH])
    def test_inside_the_band_scores_the_distance_to_the_segment_start(self, off):
        """A point that lies exactly ON the path is reported `off` metres away."""
        assert math.isclose(kernel_answer(off), off, rel_tol=1e-12)

    def test_past_the_band_the_error_collapses(self):
        """One micrometre outside the band, the same query returns the residual."""
        inside = kernel_answer(WIDTH)
        past = kernel_answer(WIDTH + 0.001)

        assert past < 1e-9, f"expected the perpendicular residual, got {past}"
        # The cliff is the point: 10 m of error becomes nothing at all.
        assert inside > 1e6 * max(past, 1e-300)

    @pytest.mark.parametrize("perp", [1.0, 10.0, 1000.0])
    def test_snapped_value_is_the_distance_to_the_start_endpoint(self, perp):
        """The band returns `hypot(perp, off)` where the truth is `perp`, so the error
        is `off` only for a point near the line and decays as `off**2 / (2 * perp)`."""
        off = 5.0

        assert math.isclose(
            kernel_answer(off, perp), math.hypot(perp, off), rel_tol=1e-12
        )

    def test_error_bound_is_the_band_width(self):
        """Worst case over the band: a point on the path, at the widest offset."""
        worst = max(kernel_answer(off) for off in (1.0, 5.0, WIDTH))

        assert worst <= WIDTH * 1.000001  # never worse than 1e-5 * segment_length
