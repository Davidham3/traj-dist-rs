"""
Hausdorff algorithm test cases

Tests the accuracy comparison between Rust implementation and original traj-dist implementation
"""

from test_framework import BaseDistanceTest, load_test_data_by_metainfo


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
