"""Contracts first tested in 1.0.0-rc.7, updated for 2.0 validation.

Each test pins a behaviour that changed in rc.7, so a later refactor cannot
silently restore the previous answer:

- Near-antipodal spherical coordinates no longer produce NaN: the Haversine
  argument is clamped. Those coordinates are finite and in range, so the old
  NaN was a wrong answer, not an undefined-input case.
- The ``*_with_matrix`` entry points reject a matrix with non-finite or negative
  cells, instead of letting the DP reduction (``f64::min``/``f64::max`` return the
  non-NaN operand) turn one bad cell into a plausible distance.
- ``pdist`` / ``cdist`` pre-flight their output buffer and accept any iterable.
- ``is_frechet_distance_at_most`` rejects a NaN threshold rather than answering
  ``False``.
- Degenerate shapes: one-point EDwP is invalid, stationary EDwP returns its
  point distance, spherical Hausdorff supports one point, and ERP requires g.
"""

import math
import sys

import numpy as np
import pytest
import traj_dist_rs

F64_MAX = sys.float_info.max
EARTH_RADIUS = 6378137.0
HALF_CIRCUMFERENCE = math.pi * EARTH_RADIUS

# (lon, lat) pairs with |lat| >= 80 whose antipode sits at delta-lon = 180. This is
# the band where the Haversine argument rounds to 1.0000000000000002 in double
# arithmetic, so sqrt(1 - a) became NaN before the clamp.
NEAR_ANTIPODE = [(0.0, -80.0), (0.0, -87.5), (12.3, -83.4)]

# Antipodal distance is compared to 1e-7 relative (about 2 m on the 20 000 km baseline),
# not 1e-12. Near a = 1 the kernel's `2*atan2(sqrt(a), sqrt(1 - a))` amplifies the
# argument's rounding: an error e in a moves the distance by about R*e/sqrt(1 - a), so once
# 1 - a is down at 1e-12 the answer is only good to millimetres, and it saturates at pi*R
# below that. Measured against a closed form for the same geometry, the worst deviation is
# 2 cm (~1e-9 relative); see the table in
# mk_docs/docs/known_limitations.md ("Numerical notes"). A tighter bound would grade the
# last bits of one particular formula, and would also fail on pairs that legitimately sit
# inside that saturation plateau.
ANTIPODE_REL_TOL = 1e-7


def haversine(lon1, lat1, lon2, lat2):
    """Great-circle distance computed here, so the tests do not grade the library
    against itself."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS * math.asin(math.sqrt(min(1.0, a)))


class TestSphericalClamp:
    """The Haversine argument exceeds 1 in double arithmetic near the antipode."""

    @pytest.mark.parametrize("lon1,lat1", NEAR_ANTIPODE)
    def test_one_point_pairs_return_the_real_distance(self, lon1, lat1):
        a = [[lon1, lat1]]
        b = [[180.0, -lat1]]
        expected = haversine(lon1, lat1, 180.0, -lat1)

        # DTW over a single cell is that cell's distance: a good probe for the kernel
        # itself. Before the clamp, an argument that rounded above 1 made this NaN.
        dtw = traj_dist_rs.dtw(a, b, distance_type="spherical").distance
        assert math.isfinite(dtw), "the clamp must keep finite input finite"
        assert math.isclose(dtw, expected, rel_tol=ANTIPODE_REL_TOL), (
            f"expected {expected}, got {dtw}"
        )
        assert traj_dist_rs.hausdorff(a, b, distance_type="spherical") != F64_MAX

    @pytest.mark.parametrize("lon1,lat1", [(0.0, -80.0), (0.0, -87.5)])
    def test_exactly_antipodal_pair_is_a_half_circumference(self, lon1, lat1):
        """(0, -87.5) and (180, 87.5) are antipodes, so the answer is pinned by
        geometry rather than by a second implementation of the same formula."""
        a = [[lon1, lat1], [lon1, lat1]]
        b = [[180.0, -lat1], [180.0, -lat1]]

        assert math.isclose(
            traj_dist_rs.sspd(a, b, distance_type="spherical"),
            HALF_CIRCUMFERENCE,
            rel_tol=ANTIPODE_REL_TOL,
        )
        assert math.isclose(
            traj_dist_rs.hausdorff(a, b, distance_type="spherical"),
            HALF_CIRCUMFERENCE,
            rel_tol=ANTIPODE_REL_TOL,
        )

    def test_dtw_accumulates_instead_of_normalising(self):
        """Two cells, so twice the half circumference. Pinned because DTW here is
        the accumulated cost: reading it as "the distance" of a 2x2 near-antipodal
        pair overstates it by the number of matched cells."""
        a = [[0.0, -87.5], [0.0, -87.5]]
        b = [[180.0, 87.5], [180.0, 87.5]]

        dtw = traj_dist_rs.dtw(a, b, distance_type="spherical").distance

        assert math.isclose(dtw, 2 * HALF_CIRCUMFERENCE, rel_tol=ANTIPODE_REL_TOL)

    @pytest.mark.parametrize("lon1,lat1", NEAR_ANTIPODE)
    def test_no_algorithm_returns_a_sentinel_or_nan(self, lon1, lat1):
        a = [[lon1, lat1], [lon1, lat1]]
        b = [[180.0, -lat1], [180.0, -lat1]]

        calls = {
            # The sentinel means "not computable"; this input is computable.
            "hausdorff": lambda: traj_dist_rs.hausdorff(
                a, b, distance_type="spherical"
            ),
            "sspd": lambda: traj_dist_rs.sspd(a, b, distance_type="spherical"),
            "dtw": lambda: traj_dist_rs.dtw(a, b, distance_type="spherical").distance,
            # The two ERP entry points are the only ones that take a gap point.
            "erp": lambda: (
                traj_dist_rs.erp(a, b, distance_type="spherical", g=[0.0, 0.0]).distance
            ),
            "erp_compat_traj_dist": lambda: (
                traj_dist_rs.erp_compat_traj_dist(
                    a, b, distance_type="spherical", g=[0.0, 0.0]
                ).distance
            ),
        }
        for name, call in calls.items():
            value = call()
            assert not math.isnan(value), f"{name} returned NaN for finite input"
        assert traj_dist_rs.hausdorff(a, b, distance_type="spherical") != F64_MAX

    def test_antipodal_points_do_not_match_at_one_metre(self):
        """A real distance near 2e7 m exceeds eps in both match predicates."""
        a = [[0.0, -87.5], [0.0, -87.5]]
        b = [[180.0, 87.5], [180.0, 87.5]]

        assert (
            traj_dist_rs.lcss(a, b, eps=1.0, distance_type="spherical").distance == 1.0
        )
        assert (
            traj_dist_rs.edr(a, b, eps=1.0, distance_type="spherical").distance == 2.0
        )

    def test_batch_path_carries_the_fixed_value(self):
        """The NaN used to leak into the distance matrix itself."""
        a = [[0.0, -87.5], [0.0, -87.5]]
        b = [[180.0, 87.5], [180.0, 87.5]]
        metric = traj_dist_rs.Metric.dtw(distance_type="spherical")

        out = traj_dist_rs.pdist([a, b, a], metric=metric, parallel=False)

        assert not np.isnan(out).any(), f"NaN in pdist output: {out}"
        assert math.isclose(out[0], 2 * HALF_CIRCUMFERENCE, rel_tol=ANTIPODE_REL_TOL)

    def test_clamping_does_not_hide_invalid_coordinates(self):
        good = [[0.0, 0.0], [1.0, 1.0]]
        for bad in (float("nan"), float("inf")):
            invalid = [[bad, 1.0], [3.0, 4.0]]
            for fn in (traj_dist_rs.dtw, traj_dist_rs.sspd, traj_dist_rs.hausdorff):
                with pytest.raises(
                    traj_dist_rs.TrajDistError, match="NonFiniteCoordinate"
                ):
                    fn(invalid, good, distance_type="spherical")


class TestMatrixValidation:
    """The precomputed-matrix surface used to have no non-finite policy at all."""

    # label -> (value, substring the error must contain)
    HOSTILE = {
        "NaN": (float("nan"), ": NaN"),
        "inf": (float("inf"), ": inf"),
        "-inf": (float("-inf"), ": -inf"),
        "negative": (-1.0, ": -1"),
    }

    @pytest.mark.parametrize("label,bad_and_match", HOSTILE.items())
    @pytest.mark.parametrize(
        ("fn", "kwargs"),
        [
            ("dtw_with_matrix", {}),
            ("edr_with_matrix", {"eps": 0.5}),
            ("edr_compat_traj_dist_with_matrix", {"eps": 0.5}),
            ("lcss_with_matrix", {"eps": 0.5}),
            ("discrete_frechet_with_matrix", {}),
        ],
    )
    def test_rejected(self, label, bad_and_match, fn, kwargs):
        bad, expected = bad_and_match
        matrix = np.array([[0.0, 1.0], [2.0, bad]])

        with pytest.raises(traj_dist_rs.TrajDistError, match=expected):
            getattr(traj_dist_rs, fn)(matrix, **kwargs)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
    def test_erp_with_matrix_rejects_before_checking_the_gap_arrays(self, bad):
        """The matrix is checked first, so a caller with two problems gets told
        about the one that changes the number."""
        matrix = np.array([[0.0, 1.0], [2.0, bad]])

        with pytest.raises(traj_dist_rs.TrajDistError, match="flat index 3"):
            traj_dist_rs.erp_with_matrix(matrix, np.zeros(1), np.zeros(2))

    def test_clean_matrix_still_works(self):
        """The scan must not reject anything it used to accept."""
        matrix = np.array([[1.0, 2.0], [3.0, 0.5]])

        assert traj_dist_rs.dtw_with_matrix(matrix).distance == 1.5

    def test_index_of_the_offending_cell_is_reported(self):
        matrix = np.array([[1.0, 2.0], [3.0, float("nan")]])

        with pytest.raises(traj_dist_rs.TrajDistError, match="flat index 3"):
            traj_dist_rs.dtw_with_matrix(matrix)


class TestBatchContract:
    """Allocation pre-flight and the stub/runtime gap."""

    def test_huge_batch_is_a_valueerror_not_an_abort(self):
        """540k trajectories would ask for 1.16 TB. An allocation failure aborts
        the interpreter, which ``except Exception`` cannot catch, so the binding must
        refuse up front."""
        n = 540_000
        assert n * (n - 1) // 2 == 145_799_730_000  # cells; 1.16 TiB at 8 bytes each
        trajectories = [[[0.0, 0.0], [1.0, 1.0]]] * n
        metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")

        with pytest.raises(
            traj_dist_rs.TrajDistError, match="above the MAX_DP_MATRIX_BYTES limit"
        ):
            traj_dist_rs.pdist(trajectories, metric=metric, parallel=False)

    def test_cdist_output_is_also_pre_flighted(self):
        metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")
        one = [[0.0, 0.0], [1.0, 1.0]]
        trajectories_a = [one] * 100_000
        trajectories_b = [one] * 100_000  # 1e10 cells = 74.5 GiB

        with pytest.raises(traj_dist_rs.TrajDistError, match="cdist result"):
            traj_dist_rs.cdist(
                trajectories_a, trajectories_b, metric=metric, parallel=False
            )

    @pytest.mark.parametrize(
        "kind", ["list", "tuple", "generator", "numpy_object_array"]
    )
    def test_any_iterable_is_accepted(self, kind):
        """The stub advertises ``typing.Sequence``; a tuple used to type-check and
        then fail with "'tuple' object cannot be converted to 'PyList'"."""
        t1 = [[0.0, 0.0], [1.0, 1.0]]
        t2 = [[0.0, 1.0], [1.0, 0.0]]
        metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")
        expected = traj_dist_rs.pdist([t1, t2], metric=metric)

        if kind == "list":
            arg = [t1, t2]
        elif kind == "tuple":
            arg = (t1, t2)
        elif kind == "generator":
            arg = (t for t in (t1, t2))
        else:
            arg = np.empty(2, dtype=object)
            arg[0], arg[1] = t1, t2

        np.testing.assert_allclose(traj_dist_rs.pdist(arg, metric=metric), expected)

    def test_cdist_accepts_tuples(self):
        t1 = [[0.0, 0.0], [1.0, 1.0]]
        t2 = [[0.0, 1.0], [1.0, 0.0]]
        metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")

        np.testing.assert_allclose(
            traj_dist_rs.cdist((t1,), (t2,), metric=metric),
            traj_dist_rs.cdist([t1], [t2], metric=metric),
        )

    def test_non_iterable_is_a_typeerror(self):
        metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")

        with pytest.raises(TypeError, match="iterable"):
            traj_dist_rs.pdist(42, metric=metric)

    def test_length_checks_survive(self):
        metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")

        with pytest.raises(traj_dist_rs.TrajDistError, match="at least 2 trajectories"):
            traj_dist_rs.pdist(([[0.0, 0.0], [1.0, 1.0]],), metric=metric)
        with pytest.raises(traj_dist_rs.TrajDistError, match="second collection"):
            traj_dist_rs.cdist(([[0.0, 0.0], [1.0, 1.0]],), (), metric=metric)


class TestFrechetEps:
    """The only threshold-taking entry point that used to accept NaN silently."""

    P = [[0.0, 0.0], [10.0, 0.0]]
    Q = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]]

    def test_nan_rejected(self):
        with pytest.raises(traj_dist_rs.TrajDistError, match="NaN"):
            traj_dist_rs.is_frechet_distance_at_most(self.P, self.Q, float("nan"))

    @pytest.mark.parametrize(
        "eps,value", [(float("inf"), True), (-1.0, False), (0.0, False)]
    )
    def test_other_thresholds_still_answer(self, eps, value):
        """Only NaN is a caller bug. An infinite or negative threshold is a
        well-formed question with a well-formed answer, so it is still answered:
        rejecting those would be a gratuitous breaking change."""
        assert traj_dist_rs.is_frechet_distance_at_most(self.P, self.Q, eps) is value


class TestDegenerateShapes:
    """The three fixes that were already in flight when rc.7 opened."""

    def test_edwp_distinguishes_singletons_from_stationary_curves(self):
        point = [[1.0, 2.0]]
        stationary = [[5.0, 5.0]] * 2
        for left, right in ((point, point), (point, stationary)):
            with pytest.raises(traj_dist_rs.TrajDistError, match="TooFewPoints"):
                traj_dist_rs.edwp(left, right, distance_type="euclidean")

        result = traj_dist_rs.edwp(
            [point[0]] * 2, stationary, distance_type="euclidean", use_full_matrix=True
        )
        assert result.distance == 5.0
        assert result.matrix is None

    def test_edwp_identical_with_segments_is_still_exactly_zero(self):
        """The guard must not catch a pair that does have usable segments."""
        traj = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]

        assert traj_dist_rs.edwp(traj, traj, distance_type="euclidean").distance == 0.0

    def test_spherical_hausdorff_one_point_is_a_real_distance(self):
        """A one-point trajectory used to hit the spherical sentinel: the kernel
        asked a segment question of a trajectory with no segments."""
        a = [[0.0, 0.0]]
        b = [[1.0, 1.0]]

        got = traj_dist_rs.hausdorff(a, b, distance_type="spherical")

        assert got != F64_MAX
        # Not an antipodal pair, so the ordinary 1e-9 holds.
        assert math.isclose(got, haversine(0.0, 0.0, 1.0, 1.0), rel_tol=1e-9)

    def test_frechet_invalid_curves_report_the_offending_side(self):
        for bad in (float("nan"), float("inf")):
            invalid = [[bad, 1.0], [3.0, 4.0]]
            for left, right, issue in (
                ([], invalid, "FirstInput.*Empty"),
                (invalid, [], "FirstInput.*NonFiniteCoordinate"),
                ([[0.0, 0.0]], invalid, "SecondInput.*NonFiniteCoordinate"),
            ):
                with pytest.raises(traj_dist_rs.TrajDistError, match=issue):
                    traj_dist_rs.frechet(left, right)

    def test_erp_rejects_none_gap_for_both_variants(self):
        t1 = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]]
        t2 = [[1.0, 1.0], [3.0, 1.0]]
        for fn in (traj_dist_rs.erp, traj_dist_rs.erp_compat_traj_dist):
            with pytest.raises(TypeError):
                fn(t1, t2, g=None, distance_type="euclidean")

    def test_metric_erp_still_requires_g(self):
        with pytest.raises(TypeError):
            traj_dist_rs.Metric.erp(None, distance_type="euclidean")
