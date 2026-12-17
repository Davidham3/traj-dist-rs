"""Contract tests added for 1.0.0-rc.7.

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
- Degenerate shapes: EDwP with no usable segment returns the sentinel, spherical
  Hausdorff with a one-point trajectory returns a real distance, ``g=None``
  resolves per ERP entry point.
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
        dtw = traj_dist_rs.dtw(a, b, "spherical").distance
        assert math.isfinite(dtw), "the clamp must keep finite input finite"
        assert math.isclose(dtw, expected, rel_tol=ANTIPODE_REL_TOL), (
            f"expected {expected}, got {dtw}"
        )
        assert traj_dist_rs.hausdorff(a, b, "spherical") != F64_MAX

    @pytest.mark.parametrize("lon1,lat1", [(0.0, -80.0), (0.0, -87.5)])
    def test_exactly_antipodal_pair_is_a_half_circumference(self, lon1, lat1):
        """(0, -87.5) and (180, 87.5) are antipodes, so the answer is pinned by
        geometry rather than by a second implementation of the same formula."""
        a = [[lon1, lat1], [lon1, lat1]]
        b = [[180.0, -lat1], [180.0, -lat1]]

        assert math.isclose(
            traj_dist_rs.sspd(a, b, "spherical"),
            HALF_CIRCUMFERENCE,
            rel_tol=ANTIPODE_REL_TOL,
        )
        assert math.isclose(
            traj_dist_rs.hausdorff(a, b, "spherical"),
            HALF_CIRCUMFERENCE,
            rel_tol=ANTIPODE_REL_TOL,
        )

    def test_dtw_accumulates_instead_of_normalising(self):
        """Two cells, so twice the half circumference. Pinned because DTW here is
        the accumulated cost: reading it as "the distance" of a 2x2 near-antipodal
        pair overstates it by the number of matched cells."""
        a = [[0.0, -87.5], [0.0, -87.5]]
        b = [[180.0, 87.5], [180.0, 87.5]]

        dtw = traj_dist_rs.dtw(a, b, "spherical").distance

        assert math.isclose(dtw, 2 * HALF_CIRCUMFERENCE, rel_tol=ANTIPODE_REL_TOL)

    @pytest.mark.parametrize("lon1,lat1", NEAR_ANTIPODE)
    def test_no_algorithm_returns_a_sentinel_or_nan(self, lon1, lat1):
        a = [[lon1, lat1], [lon1, lat1]]
        b = [[180.0, -lat1], [180.0, -lat1]]

        calls = {
            # The sentinel means "not computable"; this input is computable.
            "hausdorff": lambda: traj_dist_rs.hausdorff(a, b, "spherical"),
            "sspd": lambda: traj_dist_rs.sspd(a, b, "spherical"),
            "dtw": lambda: traj_dist_rs.dtw(a, b, "spherical").distance,
            # The two ERP entry points are the only ones that take a gap point.
            "erp_standard": lambda: (
                traj_dist_rs.erp_standard(a, b, "spherical", [0.0, 0.0]).distance
            ),
            "erp_compat_traj_dist": lambda: (
                traj_dist_rs.erp_compat_traj_dist(
                    a, b, "spherical", [0.0, 0.0]
                ).distance
            ),
        }
        for name, call in calls.items():
            value = call()
            assert not math.isnan(value), f"{name} returned NaN for finite input"
        assert traj_dist_rs.hausdorff(a, b, "spherical") != F64_MAX

    def test_normalised_family_saturates_for_the_right_reason(self):
        """``1.0`` is the same number as before the clamp, but it is now derived
        from a real distance (2e7 m >> eps) instead of from a NaN cell that no
        reduction accepted."""
        a = [[0.0, -87.5], [0.0, -87.5]]
        b = [[180.0, 87.5], [180.0, 87.5]]

        assert traj_dist_rs.lcss(a, b, eps=1.0, dist_type="spherical").distance == 1.0
        assert traj_dist_rs.edr(a, b, eps=1.0, dist_type="spherical").distance == 1.0

    def test_batch_path_carries_the_fixed_value(self):
        """The NaN used to leak into the distance matrix itself."""
        a = [[0.0, -87.5], [0.0, -87.5]]
        b = [[180.0, 87.5], [180.0, 87.5]]
        metric = traj_dist_rs.Metric.dtw(type_d="spherical")

        out = traj_dist_rs.pdist([a, b, a], metric=metric, parallel=False)

        assert not np.isnan(out).any(), f"NaN in pdist output: {out}"
        assert math.isclose(out[0], 2 * HALF_CIRCUMFERENCE, rel_tol=ANTIPODE_REL_TOL)

    def test_non_finite_coordinates_still_follow_the_policy(self):
        """Clamping must not swallow the documented NaN / Infinity policy."""
        good = [[0.0, 0.0], [1.0, 1.0]]
        nan_traj = [[float("nan"), 1.0], [3.0, 4.0]]
        inf_traj = [[float("inf"), 1.0], [3.0, 4.0]]

        assert math.isnan(traj_dist_rs.dtw(nan_traj, good, "spherical").distance)
        assert math.isnan(traj_dist_rs.sspd(nan_traj, good, "spherical"))
        assert math.isinf(traj_dist_rs.dtw(inf_traj, good, "spherical").distance)
        assert traj_dist_rs.hausdorff(inf_traj, good, "spherical") == math.inf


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
            ("discret_frechet_with_matrix", {}),
        ],
    )
    def test_rejected(self, label, bad_and_match, fn, kwargs):
        bad, expected = bad_and_match
        matrix = np.array([[0.0, 1.0], [2.0, bad]])

        with pytest.raises(ValueError, match=expected):
            getattr(traj_dist_rs, fn)(matrix, **kwargs)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
    def test_erp_with_matrix_rejects_before_checking_the_gap_arrays(self, bad):
        """The matrix is checked first, so a caller with two problems gets told
        about the one that changes the number."""
        matrix = np.array([[0.0, 1.0], [2.0, bad]])

        with pytest.raises(ValueError, match="invalid distance at flat index"):
            traj_dist_rs.erp_standard_with_matrix(matrix, np.zeros(2), np.zeros(2))

    def test_clean_matrix_still_works(self):
        """The scan must not reject anything it used to accept."""
        matrix = np.array([[1.0, 2.0], [3.0, 0.5]])

        assert traj_dist_rs.dtw_with_matrix(matrix).distance == 1.5

    def test_index_of_the_offending_cell_is_reported(self):
        matrix = np.array([[1.0, 2.0], [3.0, float("nan")]])

        with pytest.raises(ValueError, match="flat index 3"):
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
        metric = traj_dist_rs.Metric.sspd(type_d="euclidean")

        with pytest.raises(ValueError, match="above the MAX_DP_MATRIX_BYTES limit"):
            traj_dist_rs.pdist(trajectories, metric=metric, parallel=False)

    def test_cdist_output_is_also_pre_flighted(self):
        metric = traj_dist_rs.Metric.sspd(type_d="euclidean")
        one = [[0.0, 0.0], [1.0, 1.0]]
        trajectories_a = [one] * 100_000
        trajectories_b = [one] * 100_000  # 1e10 cells = 74.5 GiB

        with pytest.raises(ValueError, match="cdist result"):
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
        metric = traj_dist_rs.Metric.sspd(type_d="euclidean")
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
        metric = traj_dist_rs.Metric.sspd(type_d="euclidean")

        np.testing.assert_allclose(
            traj_dist_rs.cdist((t1,), (t2,), metric=metric),
            traj_dist_rs.cdist([t1], [t2], metric=metric),
        )

    def test_non_iterable_is_a_valueerror(self):
        metric = traj_dist_rs.Metric.sspd(type_d="euclidean")

        with pytest.raises(ValueError, match="iterable"):
            traj_dist_rs.pdist(42, metric=metric)

    def test_length_checks_survive(self):
        metric = traj_dist_rs.Metric.sspd(type_d="euclidean")

        with pytest.raises(ValueError, match="at least 2 trajectories"):
            traj_dist_rs.pdist(([[0.0, 0.0], [1.0, 1.0]],), metric=metric)
        with pytest.raises(ValueError, match="second collection"):
            traj_dist_rs.cdist(([[0.0, 0.0], [1.0, 1.0]],), (), metric=metric)


class TestFrechetEps:
    """The only threshold-taking entry point that used to accept NaN silently."""

    P = [[0.0, 0.0], [10.0, 0.0]]
    Q = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]]

    def test_nan_rejected(self):
        with pytest.raises(ValueError, match="NaN"):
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

    def test_edwp_without_a_usable_segment_is_the_sentinel(self):
        """A pair whose combined length is zero used to return 0.0, i.e.
        "identical". EDwP scores are normalised by that combined length."""
        point = [[1.0, 2.0]]
        duplicate = [[5.0, 5.0], [5.0, 5.0]]

        for left, right in ((point, point), (duplicate, duplicate), (point, duplicate)):
            result = traj_dist_rs.edwp(left, right)
            assert result.distance == F64_MAX, (
                f"{left} vs {right} did not return the sentinel"
            )
            assert result.matrix is None

    def test_edwp_identical_with_segments_is_still_exactly_zero(self):
        """The guard must not catch a pair that does have usable segments."""
        traj = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]

        assert traj_dist_rs.edwp(traj, traj).distance == 0.0

    def test_spherical_hausdorff_one_point_is_a_real_distance(self):
        """A one-point trajectory used to hit the spherical sentinel: the kernel
        asked a segment question of a trajectory with no segments."""
        a = [[0.0, 0.0]]
        b = [[1.0, 1.0]]

        got = traj_dist_rs.hausdorff(a, b, "spherical")

        assert got != F64_MAX
        # Not an antipodal pair, so the ordinary 1e-9 holds.
        assert math.isclose(got, haversine(0.0, 0.0, 1.0, 1.0), rel_tol=1e-9)

    def test_frechet_empty_curve_outranks_non_finite_coordinates(self):
        """Documented carve-out: frechet answers the empty-curve sentinel
        before it examines the other curve, so empty + NaN (or empty + Inf)
        returns f64::MAX, not NaN. Every other algorithm screens for NaN
        first and answers NaN for the same combination."""
        nan_traj = [[float("nan"), 1.0], [3.0, 4.0]]
        inf_traj = [[float("inf"), 1.0], [3.0, 4.0]]

        assert traj_dist_rs.frechet([], nan_traj) == F64_MAX
        assert traj_dist_rs.frechet(nan_traj, []) == F64_MAX
        assert traj_dist_rs.frechet([], inf_traj) == F64_MAX
        # The other side of the carve-out: with both curves non-empty, the
        # NaN rule still dominates for frechet like everywhere else.
        assert math.isnan(traj_dist_rs.frechet([[0.0, 0.0]], nan_traj))

    def test_erp_g_none_resolves_per_entry_point(self):
        """The runtime accepted ``g=None`` while the stub said it could not."""
        t1 = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]]
        t2 = [[1.0, 1.0], [3.0, 1.0]]
        centroid = np.array(t1 + t2).mean(axis=0).tolist()

        assert (
            traj_dist_rs.erp_compat_traj_dist(t1, t2, "euclidean", None).distance
            == traj_dist_rs.erp_compat_traj_dist(
                t1, t2, "euclidean", [0.0, 0.0]
            ).distance
        )
        assert (
            traj_dist_rs.erp_standard(t1, t2, "euclidean", None).distance
            == traj_dist_rs.erp_standard(t1, t2, "euclidean", centroid).distance
        )
        # ... and the two defaults really do differ, or the assertions above are vacuous.
        assert (
            traj_dist_rs.erp_standard(t1, t2, "euclidean", None).distance
            != traj_dist_rs.erp_standard(t1, t2, "euclidean", [0.0, 0.0]).distance
        )

    def test_metric_erp_still_requires_g(self):
        with pytest.raises(TypeError):
            traj_dist_rs.Metric.erp(None)
