"""
Tests for EDwP (Edit Distance with Projections) algorithm
"""

import math

import numpy as np
import pytest
import traj_dist_rs
from test_framework import F64_MAX, BaseDistanceTest


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize(
    "first,second,expected",
    [
        ([[-180.0, 0.0], [180.0, 0.0]], [[0.0, 0.0]] * 2, math.pi * 6_378_137.0),
        ([[-180.0, 0.0], [180.0, 0.0]], [[180.0, 0.0]] * 2, 0.0),
        ([[30.0, 90.0], [-120.0, 90.0]], [[180.0, 90.0]] * 2, 0.0),
    ],
)
def test_spherical_edwp_stationary_positions(first, second, expected, full):
    result = traj_dist_rs.edwp(
        first, second, distance_type="spherical", use_full_matrix=full
    )
    assert result.distance == expected
    assert result.matrix is None


def test_edwp_stationary_arrays_do_not_need_a_dp_budget():
    first = np.zeros((10_000, 2))
    second = np.full_like(first, (3.0, 4.0))
    result = traj_dist_rs.edwp(
        first, second, distance_type="euclidean", use_full_matrix=True
    )
    assert result.distance == 5.0
    assert result.matrix is None


def test_edwp_moving_arrays_still_need_a_dp_budget():
    first = np.zeros((10_000, 2))
    second = np.full_like(first, (3.0, 4.0))
    second[-1, 0] = 4.0
    with pytest.raises(traj_dist_rs.TrajDistError, match="above the .* byte limit"):
        traj_dist_rs.edwp(
            first, second, distance_type="euclidean", use_full_matrix=True
        )


def test_edwp_checks_coordinates_before_skipping_or_budgeting_dp():
    first = np.zeros((10_000, 2))
    second = np.zeros_like(first)
    second[-1, 1] = 91.0
    with pytest.raises(
        traj_dist_rs.TrajDistError, match="SecondInput.*LatitudeOutOfRange"
    ):
        traj_dist_rs.edwp(
            first, second, distance_type="spherical", use_full_matrix=True
        )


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
        result_no_matrix = traj_dist_rs.edwp(
            traj1, traj2, distance_type="euclidean", use_full_matrix=False
        )
        assert result_no_matrix.matrix is None

        # With matrix
        result_with_matrix = traj_dist_rs.edwp(
            traj1, traj2, distance_type="euclidean", use_full_matrix=True
        )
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
        self._check_single_point_rejected([[0.0, 0.0]], [[1.0, 1.0]])

    @staticmethod
    def _check_single_point_rejected(left, right):
        with pytest.raises(traj_dist_rs.TrajDistError, match="TooFewPoints"):
            traj_dist_rs.edwp(left, right, distance_type="euclidean")

    def test_edwp_symmetry(self):
        """Test EDwP symmetry property"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

        dist1 = traj_dist_rs.edwp(
            traj1, traj2, distance_type="euclidean", use_full_matrix=False
        )
        dist2 = traj_dist_rs.edwp(
            traj2, traj1, distance_type="euclidean", use_full_matrix=False
        )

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

        dist = traj_dist_rs.edwp(
            traj1, traj2, distance_type="euclidean", use_full_matrix=False
        )
        assert dist.distance > 0
        assert math.isfinite(dist.distance)

    def test_edwp_negative_coordinates(self):
        """Test EDwP with negative coordinates"""
        traj1 = [[-1.0, -1.0], [-2.0, -2.0]]
        traj2 = [[-3.0, -3.0], [-4.0, -4.0]]

        dist = traj_dist_rs.edwp(
            traj1, traj2, distance_type="euclidean", use_full_matrix=False
        )
        assert dist.distance > 0
        assert math.isfinite(dist.distance)

    def test_edwp_large_coordinates(self):
        """Test EDwP with large coordinates"""
        traj1 = [[1e6, 1e6], [1e6 + 1.0, 1e6 + 1.0]]
        traj2 = [[1e6 + 10.0, 1e6 + 10.0], [1e6 + 11.0, 1e6 + 11.0]]

        dist = traj_dist_rs.edwp(
            traj1, traj2, distance_type="euclidean", use_full_matrix=False
        )
        assert dist.distance > 0
        assert math.isfinite(dist.distance)

    def test_edwp_small_coordinates(self):
        """Test EDwP with small coordinates"""
        traj1 = [[1e-6, 1e-6], [2e-6, 2e-6]]
        traj2 = [[3e-6, 3e-6], [4e-6, 4e-6]]

        dist = traj_dist_rs.edwp(
            traj1, traj2, distance_type="euclidean", use_full_matrix=False
        )
        assert dist.distance > 0
        assert math.isfinite(dist.distance)


class TestEDwPDegenerateTrajectories(BaseDistanceTest):
    @property
    def algorithm_name(self) -> str:
        return "edwp"

    @pytest.mark.parametrize(
        "traj1,traj2,expected",
        [
            ([[1.0, 2.0]], [[4.0, 6.0]], None),
            ([[1.0, 2.0]], [[1.0, 2.0]], None),
            ([[1.0, 1.0]] * 2, [[1.0, 1.0]] * 2, 0.0),
            ([[1.0, 1.0]] * 2, [[2.0, 2.0]] * 2, math.sqrt(2)),
            ([[3.0, 4.0]] * 5, [[3.0, 4.0]] * 3, 0.0),
        ],
    )
    def test_edwp_zero_total_length(self, traj1, traj2, expected):
        for use_full_matrix in (False, True):
            if expected is None:
                with pytest.raises(traj_dist_rs.TrajDistError, match="TooFewPoints"):
                    traj_dist_rs.edwp(
                        traj1,
                        traj2,
                        distance_type="euclidean",
                        use_full_matrix=use_full_matrix,
                    )
            else:
                result = traj_dist_rs.edwp(
                    traj1,
                    traj2,
                    distance_type="euclidean",
                    use_full_matrix=use_full_matrix,
                )
                assert result.distance == pytest.approx(expected)
                assert result.matrix is None

    def test_edwp_distinct_single_points_do_not_produce_a_distance(self):
        with pytest.raises(
            traj_dist_rs.TrajDistError, match="FirstInput.*TooFewPoints"
        ):
            traj_dist_rs.edwp([[1, 2]], [[4, 6]], distance_type="euclidean")

    def test_edwp_rejects_one_sided_segment(self):
        point = [[1.0, 2.0]]
        curve = [[4.0, 6.0], [7.0, 8.0]]
        for left, right, location in (
            (point, curve, "FirstInput"),
            (curve, point, "SecondInput"),
        ):
            with pytest.raises(
                traj_dist_rs.TrajDistError, match=f"{location}.*TooFewPoints"
            ):
                traj_dist_rs.edwp(left, right, distance_type="euclidean")

    def test_edwp_normal_input_still_finite(self):
        """The guard must not swallow ordinary two-segment trajectories"""
        result = traj_dist_rs.edwp(
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
            distance_type="euclidean",
        )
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

    def test_edwp_requires_an_explicit_model(self):
        with pytest.raises(TypeError):
            traj_dist_rs.edwp(self.G1, self.G2)

    def test_spherical_identical_is_zero(self):
        assert (
            traj_dist_rs.edwp(self.G1, self.G1, distance_type="spherical").distance
            == 0.0
        )

    def test_spherical_symmetry(self):
        fwd = traj_dist_rs.edwp(self.G1, self.G2, distance_type="spherical").distance
        bwd = traj_dist_rs.edwp(self.G2, self.G1, distance_type="spherical").distance
        assert abs(fwd - bwd) / fwd < 1e-9
        assert fwd > 0.0 and math.isfinite(fwd)

    def test_spherical_matches_scaled_euclidean_on_small_extent(self):
        """Equator, sub-kilometre extent: spherical ≈ euclidean * deg2m"""
        euc = traj_dist_rs.edwp(self.G1, self.G2, distance_type="euclidean").distance
        sph = traj_dist_rs.edwp(self.G1, self.G2, distance_type="spherical").distance
        assert abs(sph - euc * self.DEG2M) / (euc * self.DEG2M) < 1e-5

    def test_spherical_full_matrix(self):
        roll = traj_dist_rs.edwp(self.G1, self.G2, distance_type="spherical")
        assert roll.matrix is None
        full = traj_dist_rs.edwp(
            self.G1, self.G2, use_full_matrix=True, distance_type="spherical"
        )
        n = len(self.G1) * len(self.G2)
        assert full.matrix is not None and len(full.matrix) == n
        assert full.distance == roll.distance
        assert full.matrix[n - 1] == roll.distance

    def test_spherical_degenerate_contract(self):
        duplicate = [[0.01, 0.01]] * 2
        for invalid, issue in (
            ([], "Empty"),
            ([[0.01, 0.01]], "TooFewPoints"),
            ([[float("nan"), 0.0], [0.01, 0.01]], "NonFiniteCoordinate"),
            ([[float("inf"), 0.0], [0.01, 0.01]], "NonFiniteCoordinate"),
        ):
            with pytest.raises(traj_dist_rs.TrajDistError, match=issue):
                traj_dist_rs.edwp(
                    self.G1, invalid, distance_type="spherical", use_full_matrix=True
                )

        result = traj_dist_rs.edwp(
            duplicate, duplicate, distance_type="spherical", use_full_matrix=True
        )
        assert result.distance == 0.0
        assert result.matrix is None
        score = traj_dist_rs.edwp(
            self.G1, duplicate, distance_type="spherical"
        ).distance
        assert 0.0 < score < F64_MAX

    def test_spherical_rejects_bad_dist_type(self):
        with pytest.raises(traj_dist_rs.TrajDistError, match="Invalid distance type"):
            traj_dist_rs.edwp(self.G1, self.G2, distance_type="geodesic")

    def test_metric_and_batch_spherical(self):
        """Spherical Metric.edwp agrees with the single-pair function."""
        single = traj_dist_rs.edwp(self.G1, self.G2, distance_type="spherical").distance
        metric = traj_dist_rs.Metric.edwp(distance_type="spherical")
        pair = traj_dist_rs.pdist([self.G1, self.G2, self.G1], metric=metric)
        # pdist pair order: (0,1), (0,2), (1,2)
        assert pair[0] == pytest.approx(single, rel=1e-12)
        assert pair[1] == 0.0  # G1 vs G1
        assert pair[2] == pytest.approx(single, rel=1e-9)  # G2 vs G1 (symmetric)
        matrix = traj_dist_rs.cdist([self.G1], [self.G2], metric=metric)
        assert matrix[0][0] == pytest.approx(single, rel=1e-12)

    def test_metric_edwp_matches_euclidean(self):
        """Metric.edwp(distance_type="euclidean") matches single-pair Euclidean EDwP"""
        euc = traj_dist_rs.edwp(self.G1, self.G2, distance_type="euclidean").distance
        pair = traj_dist_rs.pdist(
            [self.G1, self.G2],
            metric=traj_dist_rs.Metric.edwp(distance_type="euclidean"),
        )
        assert pair[0] == pytest.approx(euc, rel=1e-12)
