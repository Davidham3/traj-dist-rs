"""
Tests for EDwP (Edit Distance with Projections) algorithm
"""

import math

import pytest
import traj_dist_rs
from test_framework import F64_MAX, BaseDistanceTest


class TestEDwPMatrixConsistency(BaseDistanceTest):
    """Test that EDwP produces consistent results with and without matrix"""

    @property
    def algorithm_name(self) -> str:
        return "edwp"

    def test_edwp_matrix_consistency(self):
        """Test that EDwP produces same distance with and without matrix"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

        # Without matrix
        result_no_matrix = traj_dist_rs.edwp(traj1, traj2, False)
        assert result_no_matrix.matrix is None

        # With matrix
        result_with_matrix = traj_dist_rs.edwp(traj1, traj2, True)
        assert result_with_matrix.matrix is not None
        assert len(result_with_matrix.matrix) == len(traj1) * len(traj2)

        # Distances should be the same
        assert abs(result_no_matrix.distance - result_with_matrix.distance) < 1e-6


class TestEDwPVsPythonReference(BaseDistanceTest):
    """Test that Rust EDwP implementation matches Python reference"""

    @property
    def algorithm_name(self) -> str:
        return "edwp"

    def test_edwp_accuracy(self, edwp_test_data):
        """Test EDwP accuracy against Python reference implementation"""
        self._test_accuracy(edwp_test_data, "euclidean", tolerance=1.5e-8)

    def test_edwp_identical(self):
        """Test EDwP with identical trajectories"""
        self._check_identical_trajectories("euclidean", tolerance=1e-6)

    def test_edwp_empty(self):
        """Test EDwP with empty trajectories"""
        self._check_empty_trajectory("euclidean")

    def test_edwp_single_point(self):
        """Test EDwP with single point trajectories

        A one-point trajectory contributes no segment, so EDwP returns the exact
        f64::MAX sentinel rather than a distance (rc.7; it used to be 0.0).
        """
        result = traj_dist_rs.edwp([[0.0, 0.0]], [[1.0, 1.0]])
        assert result.distance == F64_MAX

    def test_edwp_symmetry(self):
        """Test EDwP symmetry property"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

        dist1 = traj_dist_rs.edwp(traj1, traj2, False)
        dist2 = traj_dist_rs.edwp(traj2, traj1, False)

        # EDwP should be symmetric
        assert abs(dist1.distance - dist2.distance) < 1e-6


class TestEDwPBoundaryCases(BaseDistanceTest):
    """Test EDwP boundary cases"""

    @property
    def algorithm_name(self) -> str:
        return "edwp"

    def test_edwp_zero_coordinates(self):
        """Test EDwP with zero coordinates"""
        traj1 = [[0.0, 0.0], [0.0, 0.0]]
        traj2 = [[1.0, 1.0], [1.0, 1.0]]

        dist = traj_dist_rs.edwp(traj1, traj2, False)
        assert dist.distance > 0
        assert math.isfinite(dist.distance)

    def test_edwp_negative_coordinates(self):
        """Test EDwP with negative coordinates"""
        traj1 = [[-1.0, -1.0], [-2.0, -2.0]]
        traj2 = [[-3.0, -3.0], [-4.0, -4.0]]

        dist = traj_dist_rs.edwp(traj1, traj2, False)
        assert dist.distance > 0
        assert math.isfinite(dist.distance)

    def test_edwp_large_coordinates(self):
        """Test EDwP with large coordinates"""
        traj1 = [[1e6, 1e6], [1e6 + 1.0, 1e6 + 1.0]]
        traj2 = [[1e6 + 10.0, 1e6 + 10.0], [1e6 + 11.0, 1e6 + 11.0]]

        dist = traj_dist_rs.edwp(traj1, traj2, False)
        assert dist.distance > 0
        assert math.isfinite(dist.distance)

    def test_edwp_small_coordinates(self):
        """Test EDwP with small coordinates"""
        traj1 = [[1e-6, 1e-6], [2e-6, 2e-6]]
        traj2 = [[3e-6, 3e-6], [4e-6, 4e-6]]

        dist = traj_dist_rs.edwp(traj1, traj2, False)
        assert dist.distance > 0
        assert math.isfinite(dist.distance)


class TestEDwPDegenerateSentinel(BaseDistanceTest):
    """EDwP returns the f64::MAX sentinel when total_length would be 0

    Every DP score is normalised by the combined length of both trajectories.
    When neither side contributes a segment (single-point and/or all-duplicate-
    point trajectories) that length is exactly 0.0, and the divisions used to
    produce 0.0 / NaN — 0.0 reports two *different* trajectories as identical.
    The contract is the exact f64::MAX sentinel, the same one SSPD uses for
    "segment-based measure with no segments".
    """

    @property
    def algorithm_name(self) -> str:
        return "edwp"

    @pytest.mark.parametrize(
        "traj1,traj2",
        [
            ([[1.0, 2.0]], [[4.0, 6.0]]),  # two different single points
            ([[1.0, 2.0]], [[1.0, 2.0]]),  # identical single points
            ([[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]),
            ([[1.0, 1.0], [1.0, 1.0]], [[2.0, 2.0], [2.0, 2.0]]),
            ([[3.0, 4.0]] * 5, [[3.0, 4.0]] * 3),
        ],
    )
    def test_edwp_zero_total_length_sentinel(self, traj1, traj2):
        """Zero total length returns the exact sentinel, in both DP modes"""
        for use_full_matrix in (False, True):
            result = traj_dist_rs.edwp(traj1, traj2, use_full_matrix)
            assert result.distance == F64_MAX, (
                f"EDwP with zero total length should return the exact f64::MAX "
                f"sentinel (use_full_matrix={use_full_matrix}), "
                f"got {result.distance}"
            )
            # The sentinel short-circuits, so no matrix is built.
            assert result.matrix is None

    def test_edwp_distinct_single_points_not_zero(self):
        """Regression: two different single points must not report distance 0"""
        result = traj_dist_rs.edwp([[1, 2]], [[4, 6]])
        assert result.distance != 0.0

    def test_edwp_one_sided_segment_is_not_guarded(self):
        """Only one side contributes a segment: total_length > 0, no guard

        Pins that the guard fires on total_length == 0 only, not on "either
        trajectory has one point". A one-point vs a curve still has no valid
        DP path, so it keeps returning the sentinel from inside the DP.
        """
        result = traj_dist_rs.edwp([[1.0, 2.0]], [[4.0, 6.0], [7.0, 8.0]])
        assert result.distance == F64_MAX

    def test_edwp_normal_input_still_finite(self):
        """The guard must not swallow ordinary two-segment trajectories"""
        result = traj_dist_rs.edwp([[0.0, 0.0], [1.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]])
        assert 0.0 < result.distance < F64_MAX
        assert math.isfinite(result.distance)


class TestEDwPSpherical(BaseDistanceTest):
    """Spherical EDwP (1.1.0): every DP kernel runs on great-circle geometry

    traj-dist has no spherical EDwP and TrajCL is Euclidean-only, so the
    branch has no external baseline; it is pinned by properties, the
    equinoctial agreement with the Euclidean branch scaled by the shared
    radius, and the degenerate contract being branch-independent.
    """

    # Small extent near the equator: haversine degenerates to planar
    # distance times the shared R (6378137.0), so both branches must agree.
    G1 = [[0.000, 0.000], [0.010, 0.005], [0.020, 0.000], [0.030, 0.004]]
    G2 = [[0.001, 0.001], [0.011, 0.006], [0.021, 0.001], [0.032, 0.003]]
    DEG2M = math.pi / 180.0 * 6378137.0

    @property
    def algorithm_name(self) -> str:
        return "edwp"

    def test_spherical_back_compat_default(self):
        """edwp(t1, t2) keeps the Euclidean behaviour bit-for-bit"""
        default = traj_dist_rs.edwp(self.G1, self.G2)
        explicit = traj_dist_rs.edwp(self.G1, self.G2, dist_type="euclidean")
        assert default.distance == explicit.distance

    def test_spherical_identical_is_zero(self):
        assert (
            traj_dist_rs.edwp(self.G1, self.G1, dist_type="spherical").distance == 0.0
        )

    def test_spherical_symmetry(self):
        fwd = traj_dist_rs.edwp(self.G1, self.G2, dist_type="spherical").distance
        bwd = traj_dist_rs.edwp(self.G2, self.G1, dist_type="spherical").distance
        assert abs(fwd - bwd) / fwd < 1e-9
        assert fwd > 0.0 and math.isfinite(fwd)

    def test_spherical_matches_scaled_euclidean_on_small_extent(self):
        """Equator, sub-kilometre extent: spherical ≈ euclidean * deg2m"""
        euc = traj_dist_rs.edwp(self.G1, self.G2).distance
        sph = traj_dist_rs.edwp(self.G1, self.G2, dist_type="spherical").distance
        assert abs(sph - euc * self.DEG2M) / (euc * self.DEG2M) < 1e-5

    def test_spherical_full_matrix(self):
        roll = traj_dist_rs.edwp(self.G1, self.G2, dist_type="spherical")
        assert roll.matrix is None
        full = traj_dist_rs.edwp(self.G1, self.G2, True, dist_type="spherical")
        n = len(self.G1) * len(self.G2)
        assert full.matrix is not None and len(full.matrix) == n
        assert full.distance == roll.distance
        assert full.matrix[n - 1] == roll.distance

    def test_spherical_degenerate_contract(self):
        """The sentinel / NaN / Infinity contract mirrors the Euclidean branch"""
        ok = self.G1
        one = [[0.01, 0.01]]
        dup = [[0.01, 0.01], [0.01, 0.01]]
        nan = [[float("nan"), 0.0], [0.01, 0.01]]
        inf = [[float("inf"), 0.0], [0.01, 0.01]]

        # Empty side: early sentinel, no matrix (same as Euclidean).
        r = traj_dist_rs.edwp(ok, [], True, dist_type="spherical")
        assert r.distance == F64_MAX and r.matrix is None

        # One-point side against a real trajectory: DP runs (combined length
        # > 0) but has no valid path; sentinel inside the matrix, like Euclidean.
        r = traj_dist_rs.edwp(ok, one, True, dist_type="spherical")
        assert r.distance == F64_MAX
        assert r.matrix is not None and r.matrix[len(r.matrix) - 1] == F64_MAX

        # Two sides without any segment: sentinel, no matrix.
        r = traj_dist_rs.edwp(one, dup, dist_type="spherical")
        assert r.distance == F64_MAX and r.matrix is None

        # All-duplicate points against a real trajectory still measures
        # (the other side contributes segments), like Euclidean.
        dup_score = traj_dist_rs.edwp(ok, dup, dist_type="spherical").distance
        assert 0.0 < dup_score < F64_MAX and math.isfinite(dup_score)

        assert math.isnan(traj_dist_rs.edwp(nan, ok, dist_type="spherical").distance)
        assert traj_dist_rs.edwp(inf, ok, dist_type="spherical").distance == float(
            "inf"
        )

    def test_spherical_rejects_bad_dist_type(self):
        with pytest.raises(ValueError, match="Invalid distance type"):
            traj_dist_rs.edwp(self.G1, self.G2, dist_type="geodesic")

    def test_metric_and_batch_spherical(self):
        """Metric.edwp(type_d='spherical') agrees with the single-pair function"""
        single = traj_dist_rs.edwp(self.G1, self.G2, dist_type="spherical").distance
        metric = traj_dist_rs.Metric.edwp(type_d="spherical")
        pair = traj_dist_rs.pdist([self.G1, self.G2, self.G1], metric=metric)
        # pdist pair order: (0,1), (0,2), (1,2)
        assert pair[0] == pytest.approx(single, rel=1e-12)
        assert pair[1] == 0.0  # G1 vs G1
        assert pair[2] == pytest.approx(single, rel=1e-9)  # G2 vs G1 (symmetric)
        matrix = traj_dist_rs.cdist([self.G1], [self.G2], metric=metric)
        assert matrix[0][0] == pytest.approx(single, rel=1e-12)

    def test_metric_edwp_default_stays_euclidean(self):
        """Metric.edwp() keeps the Euclidean default (back-compat)"""
        euc = traj_dist_rs.edwp(self.G1, self.G2).distance
        pair = traj_dist_rs.pdist([self.G1, self.G2], metric=traj_dist_rs.Metric.edwp())
        assert pair[0] == pytest.approx(euc, rel=1e-12)
