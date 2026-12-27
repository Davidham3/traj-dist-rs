"""
Discret Frechet algorithm test cases

Tests the accuracy comparison between Rust implementation and original traj-dist implementation
"""

import math

import pytest
import traj_dist_rs
from test_framework import F64_MAX, BaseDistanceTest, load_test_data_by_metainfo


class TestDiscretFrechetEuclidean(BaseDistanceTest):
    """Test Discret Frechet Euclidean distance"""

    @property
    def algorithm_name(self) -> str:
        return "discret_frechet"

    def test_discret_frechet_euclidean_accuracy(self, all_metainfo, data_dir):
        """
        Test Discret Frechet Euclidean distance accuracy

        Verify that Rust implementation results match original traj-dist implementation within 1e-8 tolerance
        """
        discret_frechet_metainfo = all_metainfo.get("discret_frechet", [])
        euclidean_metainfo = [
            m for m in discret_frechet_metainfo if m.type_d == "euclidean"
        ]

        if not euclidean_metainfo:
            # Policy: fail loudly, never skip (see conftest.py):
            # a skip would silently shrink the correctness net.
            raise RuntimeError("Discret Frechet Euclidean distance test data not found")

        test_data = load_test_data_by_metainfo(euclidean_metainfo[0], data_dir)
        self._test_accuracy(test_data, "euclidean")

    def test_discret_frechet_euclidean_identical_trajectories(self):
        """Test that distance for identical trajectories should be close to 0"""
        distance_type = "euclidean"
        self._check_identical_trajectories(distance_type)

    def test_discret_frechet_euclidean_simple_case(self):
        """Test simple trajectory pair"""
        distance_type = "euclidean"
        self._check_simple_case(distance_type)

    def test_discret_frechet_euclidean_empty_trajectory(self):
        """Test empty trajectory case"""
        distance_type = "euclidean"
        self._check_empty_trajectory(distance_type)

    def test_discret_frechet_euclidean_single_point(self):
        """Test single point trajectory"""
        distance_type = "euclidean"
        self._check_single_point(distance_type)


class TestDiscretFrechetParameterValidation(BaseDistanceTest):
    """Test Discret Frechet parameter validation"""

    @property
    def algorithm_name(self) -> str:
        return "discret_frechet"

    def test_discret_frechet_invalid_distance_type(self):
        """Test that invalid distance type should raise exception"""
        self._check_invalid_distance_type()

    def test_discret_frechet_valid_distance_types(self):
        """Test valid distance types"""
        self._check_valid_distance_types()

    def test_discret_frechet_invalid_trajectory_format(self):
        """Test that invalid trajectory format should raise exception"""
        self._check_invalid_trajectory_format()


class TestDiscretFrechetSpherical:
    """Spherical branch (1.1.0): same DP over Haversine point distances.

    Upstream traj-dist has no spherical discret_frechet, so there is no Cython
    golden; these are property checks plus a manual-DP cross-check.
    """

    T1 = [[0.0, 0.0], [0.01, 0.0], [0.02, 0.01]]
    T2 = [[0.0, 0.005], [0.01, 0.006], [0.02, 0.014]]

    def test_matches_manual_dp_over_great_circle_matrix(self):

        def haversine(p, q):
            r = 6378137.0
            d2r = math.pi / 180.0
            dlon = (q[0] - p[0]) * d2r
            dlat = (q[1] - p[1]) * d2r
            a = (
                math.sin(dlat / 2) ** 2
                + math.cos(p[1] * d2r) * math.cos(q[1] * d2r) * math.sin(dlon / 2) ** 2
            )
            return 2 * r * math.asin(math.sqrt(a))

        n0, n1 = len(self.T1), len(self.T2)
        prev = [math.inf] * (n1 + 1)
        prev[0] = 0.0
        for i in range(1, n0 + 1):
            curr = [math.inf] * (n1 + 1)
            for j in range(1, n1 + 1):
                best = min(curr[j - 1], prev[j - 1], prev[j])
                curr[j] = max(haversine(self.T1[i - 1], self.T2[j - 1]), best)
            prev = curr

        result = traj_dist_rs.discrete_frechet(
            self.T1, self.T2, distance_type="spherical"
        )
        assert result.distance == pytest.approx(prev[n1], rel=1e-9)

    def test_properties(self):
        result = traj_dist_rs.discrete_frechet(
            self.T1, self.T1, distance_type="spherical"
        )
        assert result.distance == 0.0
        fwd = traj_dist_rs.discrete_frechet(
            self.T1, self.T2, distance_type="spherical"
        ).distance
        bwd = traj_dist_rs.discrete_frechet(
            self.T2, self.T1, distance_type="spherical"
        ).distance
        assert fwd == pytest.approx(bwd, rel=1e-12)
        assert fwd > 0.0

    def test_full_matrix_cells_agree(self):
        result = traj_dist_rs.discrete_frechet(
            self.T1, self.T2, distance_type="spherical", use_full_matrix=True
        )
        matrix = result.matrix.reshape(len(self.T1) + 1, len(self.T2) + 1)
        assert matrix[len(self.T1), len(self.T2)] == pytest.approx(
            result.distance, rel=1e-12
        )

    def test_degenerate_contract(self):
        for invalid, issue in (
            ([], "Empty"),
            ([[float("nan"), 0.0], [0.01, 0.01]], "NonFiniteCoordinate"),
            ([[float("inf"), 0.0], [0.01, 0.01]], "NonFiniteCoordinate"),
        ):
            with pytest.raises(traj_dist_rs.TrajDistError, match=issue):
                traj_dist_rs.discrete_frechet(
                    invalid, self.T1, distance_type="spherical"
                )

        one = [[0.02, 0.02]]
        d = traj_dist_rs.discrete_frechet(
            one, self.T1, distance_type="spherical"
        ).distance
        assert 0.0 < d < F64_MAX

    def test_metric_and_batch_accept_spherical(self):
        import numpy as np

        metric = traj_dist_rs.Metric.discrete_frechet(distance_type="spherical")
        trajs = [np.array(self.T1), np.array(self.T2), np.array(self.T1)]
        pair = traj_dist_rs.discrete_frechet(
            self.T1, self.T2, distance_type="spherical"
        ).distance
        got = traj_dist_rs.pdist(trajs, metric=metric)
        assert got[0] == pytest.approx(pair, rel=1e-12)
        assert got[1] == 0.0  # entry (0, 2) is the identical pair T1 vs T1
