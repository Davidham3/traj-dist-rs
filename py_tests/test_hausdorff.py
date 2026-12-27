"""
Hausdorff algorithm test cases

Tests the accuracy comparison between Rust implementation and original traj-dist implementation
"""

import math

import pytest
import traj_dist_rs
from test_framework import F64_MAX, BaseDistanceTest, load_test_data_by_metainfo


class TestHausdorffEuclidean(BaseDistanceTest):
    """Test Hausdorff Euclidean distance"""

    @property
    def algorithm_name(self) -> str:
        return "hausdorff"

    def test_hausdorff_euclidean_accuracy(self, all_metainfo, data_dir):
        """
        Test Hausdorff Euclidean distance accuracy

        Verify that Rust implementation results match original traj-dist implementation within 1e-8 tolerance
        """
        hausdorff_metainfo = all_metainfo.get("hausdorff", [])
        euclidean_metainfo = [m for m in hausdorff_metainfo if m.type_d == "euclidean"]

        if not euclidean_metainfo:
            # Policy: fail loudly, never skip (see conftest.py):
            # a skip would silently shrink the correctness net.
            raise RuntimeError("Hausdorff Euclidean distance test data not found")

        test_data = load_test_data_by_metainfo(euclidean_metainfo[0], data_dir)
        self._test_accuracy(test_data, "euclidean")

    def test_hausdorff_euclidean_identical_trajectories(self):
        """Test that distance for identical trajectories should be close to 0"""
        self._check_identical_trajectories("euclidean", tolerance=1e-6)

    def test_hausdorff_euclidean_simple_case(self):
        """Test simple trajectory pair"""
        self._check_simple_case("euclidean")

    def test_hausdorff_euclidean_empty_trajectory(self):
        """Test empty trajectory case"""
        self._check_empty_trajectory("euclidean")

    def test_hausdorff_euclidean_single_point(self):
        """Test single point trajectory"""
        self._check_single_point("euclidean")


class TestHausdorffSpherical(BaseDistanceTest):
    """Test Hausdorff Spherical distance"""

    @property
    def algorithm_name(self) -> str:
        return "hausdorff"

    def test_hausdorff_spherical_accuracy(self, all_metainfo, data_dir):
        """
        Test Hausdorff Spherical distance accuracy

        Verify that Rust implementation results match original traj-dist implementation within 1e-8 tolerance
        """
        hausdorff_metainfo = all_metainfo.get("hausdorff", [])
        spherical_metainfo = [m for m in hausdorff_metainfo if m.type_d == "spherical"]

        if not spherical_metainfo:
            # Policy: fail loudly, never skip (see conftest.py):
            # a skip would silently shrink the correctness net.
            raise RuntimeError("Hausdorff Spherical distance test data not found")

        test_data = load_test_data_by_metainfo(spherical_metainfo[0], data_dir)
        self._test_accuracy(test_data, "spherical")

    def test_hausdorff_spherical_identical_trajectories(self):
        """Test that distance for identical trajectories should be close to 0"""
        self._check_identical_trajectories("spherical", tolerance=1e-6)

    def test_hausdorff_spherical_simple_case(self):
        """Test simple trajectory pair"""
        self._check_simple_case("spherical")

    def test_hausdorff_spherical_single_point(self):
        """Test single point trajectory

        A one-point target trajectory has no segment to measure against. Both
        distance types must return the real point-to-point distance; the
        spherical branch used to fall through to its segment loop and return the
        f64::MAX sentinel, which made it disagree with the euclidean branch.
        """
        self._check_single_point("spherical")

    @pytest.mark.parametrize(
        "traj1,traj2,expect_positive",
        [
            ([[1, 2]], [[4, 6]], True),  # point vs point
            ([[1, 2]], [[4, 6], [7, 8]], True),  # point vs curve
            ([[1, 2], [4, 6]], [[7, 8]], True),  # curve vs point
            ([[1, 2]], [[1, 2]], False),  # identical points: distance is 0
        ],
    )
    def test_hausdorff_single_point_branches_agree(self, traj1, traj2, expect_positive):
        """Euclidean and spherical branches must agree on one-point inputs"""
        euclidean = traj_dist_rs.hausdorff(traj1, traj2, distance_type="euclidean")
        spherical = traj_dist_rs.hausdorff(traj1, traj2, distance_type="spherical")

        assert euclidean != F64_MAX, "euclidean single point should not be the sentinel"
        assert spherical != F64_MAX, (
            f"spherical single point returned the f64::MAX sentinel while euclidean "
            f"returned {euclidean}: the two branches disagree"
        )
        assert spherical >= 0.0
        assert (spherical > 0.0) is expect_positive

    def test_hausdorff_spherical_single_point_is_great_circle(self):
        """The spherical single-point value is the great-circle distance"""
        p1, p2 = [-122.39548, 37.77668], [-122.39539, 37.77644]
        distance = traj_dist_rs.hausdorff([p1], [p2], distance_type="spherical")

        # Haversine with the radius this library uses (R = 6378137.0 m)
        r = 6378137.0
        rad = math.radians
        dlat = rad(p2[1] - p1[1])
        dlon = rad(p2[0] - p1[0])
        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(rad(p1[1])) * math.cos(rad(p2[1])) * math.sin(dlon / 2) ** 2
        )
        expected = 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))

        assert abs(distance - expected) < 1e-6, (
            f"spherical single point Hausdorff should be the great-circle distance "
            f"{expected}, got {distance}"
        )


class TestHausdorffParameterValidation(BaseDistanceTest):
    """Test Hausdorff parameter validation"""

    @property
    def algorithm_name(self) -> str:
        return "hausdorff"

    def test_hausdorff_invalid_distance_type(self):
        """Test that invalid distance type should raise exception"""
        self._check_invalid_distance_type()

    def test_hausdorff_valid_distance_types(self):
        """Test valid distance types"""
        self._check_valid_distance_types()

    def test_hausdorff_invalid_trajectory_format(self):
        """Test that invalid trajectory format should raise exception"""
        self._check_invalid_trajectory_format()
