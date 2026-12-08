"""
SSPD (Symmetric Segment-Path Distance) algorithm test cases

Tests the accuracy comparison between Rust implementation and original traj-dist implementation
"""

import traj_dist_rs
from test_framework import F64_MAX, BaseDistanceTest, load_test_data_by_metainfo


class TestSSPDEuclidean(BaseDistanceTest):
    """Test SSPD Euclidean distance"""

    @property
    def algorithm_name(self) -> str:
        return "sspd"

    def test_sspd_euclidean_accuracy(self, all_metainfo, data_dir):
        """
        Test SSPD Euclidean distance accuracy

        Verify that Rust implementation results match original traj-dist implementation within 1e-8 tolerance
        """
        sspd_metainfo = all_metainfo.get("sspd", [])
        euclidean_metainfo = [m for m in sspd_metainfo if m.type_d == "euclidean"]

        if not euclidean_metainfo:
            # Policy: fail loudly, never skip (see conftest.py):
            # a skip would silently shrink the correctness net.
            raise RuntimeError("SSPD Euclidean distance test data not found")

        test_data = load_test_data_by_metainfo(euclidean_metainfo[0], data_dir)
        self._test_accuracy(test_data, "euclidean")

    def test_sspd_euclidean_identical_trajectories(self):
        """Test that distance for identical trajectories should be close to 0"""
        self._check_identical_trajectories("euclidean")

    def test_sspd_euclidean_simple_case(self):
        """Test simple trajectory pair"""
        self._check_simple_case("euclidean")

    def test_sspd_euclidean_empty_trajectory(self):
        """Test empty trajectory case"""
        self._check_empty_trajectory("euclidean")

    def test_sspd_euclidean_single_point(self):
        """Test single point trajectory"""
        self._check_single_point("euclidean")


class TestSSPDSpherical(BaseDistanceTest):
    """Test SSPD Spherical distance"""

    @property
    def algorithm_name(self) -> str:
        return "sspd"

    def test_sspd_spherical_accuracy(self, all_metainfo, data_dir):
        """
        Test SSPD Spherical distance accuracy

        Verify that Rust implementation results match original traj-dist implementation within 1e-8 tolerance
        """
        sspd_metainfo = all_metainfo.get("sspd", [])
        spherical_metainfo = [m for m in sspd_metainfo if m.type_d == "spherical"]

        if not spherical_metainfo:
            # Policy: fail loudly, never skip (see conftest.py):
            # a skip would silently shrink the correctness net.
            raise RuntimeError("SSPD Spherical distance test data not found")

        test_data = load_test_data_by_metainfo(spherical_metainfo[0], data_dir)
        self._test_accuracy(test_data, "spherical")

    def test_sspd_spherical_identical_trajectories(self):
        """Test that distance for identical trajectories should be close to 0"""
        self._check_identical_trajectories("spherical")

    def test_sspd_spherical_simple_case(self):
        """Test simple trajectory pair"""
        self._check_simple_case("spherical")

    def test_sspd_spherical_single_point(self):
        """Test single point trajectory

        SSPD is a segment-path statistic: with fewer than two points there is no
        segment to measure, so it keeps returning the exact f64::MAX sentinel on
        BOTH distance types. Hausdorff does return a real distance for the same
        input (see test_hausdorff.py); this asymmetry is deliberate.
        """
        self._check_single_point("spherical")

    def test_sspd_single_point_sentinel_on_both_types(self):
        """The single-point sentinel is identical for euclidean and spherical"""
        p1 = [[116.0, 39.0]]
        p2 = [[117.0, 40.0]]
        curve = [[116.4, 39.4], [117.2, 40.3]]

        for distance_type in ("euclidean", "spherical"):
            assert traj_dist_rs.sspd(p1, p2, distance_type) == F64_MAX
            assert traj_dist_rs.sspd(p1, p1, distance_type) == F64_MAX
            assert traj_dist_rs.sspd(p1, curve, distance_type) == F64_MAX
            assert traj_dist_rs.sspd(curve, p1, distance_type) == F64_MAX


class TestSSPDParameterValidation(BaseDistanceTest):
    """Test SSPD parameter validation"""

    @property
    def algorithm_name(self) -> str:
        return "sspd"

    def test_sspd_invalid_distance_type(self):
        """Test that invalid distance type should raise exception"""
        self._check_invalid_distance_type()

    def test_sspd_valid_distance_types(self):
        """Test valid distance types"""
        self._check_valid_distance_types()

    def test_sspd_invalid_trajectory_format(self):
        """Test that invalid trajectory format should raise exception"""
        self._check_invalid_trajectory_format()
