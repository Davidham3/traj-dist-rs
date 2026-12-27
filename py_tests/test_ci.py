"""
CI-specific tests

These tests do not depend on external test data and are suitable for GitHub Actions CI environment.
These tests mainly verify that basic functionality works correctly, not accuracy.
"""

import sys

import numpy as np
import pytest
import traj_dist_rs

# Same value as test_framework.F64_MAX; kept local so this CI-only module stays
# free of the data-driven framework's imports (polars / pydantic).
F64_MAX = sys.float_info.max


def test_sspd_basic():
    """Test SSPD basic functionality"""
    traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

    dist = traj_dist_rs.sspd(traj1, traj2, distance_type="euclidean")

    # Only verify that return value is a valid number
    assert isinstance(dist, float)
    assert not np.isnan(dist)
    assert dist >= 0


def test_sspd_spherical():
    """Test SSPD spherical distance"""
    traj1 = [[-122.4, 37.7], [-122.3, 37.8]]
    traj2 = [[-122.4, 37.8], [-122.3, 37.7]]

    dist = traj_dist_rs.sspd(traj1, traj2, distance_type="spherical")

    assert isinstance(dist, float)
    assert not np.isnan(dist)
    assert dist >= 0


def test_dtw_basic():
    """Test DTW basic functionality"""
    traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

    result = traj_dist_rs.dtw(
        traj1, traj2, distance_type="euclidean", use_full_matrix=False
    )

    # Check that result has distance and matrix attributes
    assert hasattr(result, "distance")
    assert hasattr(result, "matrix")
    assert isinstance(result.distance, float)
    assert not np.isnan(result.distance)
    assert result.distance >= 0
    assert result.matrix is None


def test_dtw_with_matrix():
    """Test DTW return matrix"""
    traj1 = [[0.0, 0.0], [1.0, 1.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1]]

    result = traj_dist_rs.dtw(
        traj1, traj2, distance_type="euclidean", use_full_matrix=True
    )

    assert hasattr(result, "distance")
    assert hasattr(result, "matrix")
    assert isinstance(result.distance, float)
    assert result.matrix is not None
    assert isinstance(result.matrix, np.ndarray)


def test_hausdorff_basic():
    """Test Hausdorff basic functionality"""
    traj1 = [[0.0, 0.0], [1.0, 1.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1]]

    dist = traj_dist_rs.hausdorff(traj1, traj2, distance_type="euclidean")

    assert isinstance(dist, float)
    assert not np.isnan(dist)
    assert dist >= 0


def test_lcss_basic():
    """Test LCSS basic functionality"""
    traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

    result = traj_dist_rs.lcss(
        traj1, traj2, distance_type="euclidean", eps=0.5, use_full_matrix=False
    )

    assert hasattr(result, "distance")
    assert hasattr(result, "matrix")
    assert isinstance(result.distance, float)
    assert 0 <= result.distance <= 1


def test_edr_basic():
    """Test EDR basic functionality"""
    traj1 = [[0.0, 0.0], [1.0, 1.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1]]

    result = traj_dist_rs.edr(
        traj1, traj2, distance_type="euclidean", eps=0.5, use_full_matrix=False
    )

    assert hasattr(result, "distance")
    assert hasattr(result, "matrix")
    assert isinstance(result.distance, float)
    assert 0 <= result.distance <= 1


def test_erp_standard_basic():
    """Test ERP standard basic functionality"""
    traj1 = [[0.0, 0.0], [1.0, 1.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1]]

    result = traj_dist_rs.erp(
        traj1, traj2, distance_type="euclidean", g=[0.0, 0.0], use_full_matrix=False
    )

    assert hasattr(result, "distance")
    assert hasattr(result, "matrix")
    assert isinstance(result.distance, float)
    assert result.distance >= 0


def test_erp_compat_basic():
    """Test ERP compat_traj_dist basic functionality"""
    traj1 = [[0.0, 0.0], [1.0, 1.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1]]

    result = traj_dist_rs.erp_compat_traj_dist(
        traj1, traj2, distance_type="euclidean", g=[0.0, 0.0], use_full_matrix=False
    )

    assert hasattr(result, "distance")
    assert hasattr(result, "matrix")
    assert isinstance(result.distance, float)
    assert result.distance >= 0


def test_discret_frechet_basic():
    """Test Discret Frechet basic functionality"""
    traj1 = [[0.0, 0.0], [1.0, 1.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1]]

    result = traj_dist_rs.discrete_frechet(
        traj1, traj2, distance_type="euclidean", use_full_matrix=False
    )

    assert hasattr(result, "distance")
    assert hasattr(result, "matrix")
    assert isinstance(result.distance, float)
    assert result.distance >= 0


def test_same_trajectory_zero_distance():
    """Test that distance for identical trajectories should be close to 0"""
    traj = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]

    # SSPD
    dist = traj_dist_rs.sspd(traj, traj, distance_type="euclidean")
    assert dist < 0.01  # Allow small floating point error

    # Hausdorff
    dist = traj_dist_rs.hausdorff(traj, traj, distance_type="euclidean")
    assert dist < 0.01


def test_numpy_array_input():
    """Test numpy array input"""
    traj1 = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    traj2 = np.array([[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]])

    dist = traj_dist_rs.sspd(traj1, traj2, distance_type="euclidean")

    assert isinstance(dist, float)
    assert not np.isnan(dist)
    assert dist >= 0


def test_insufficient_trajectory_handling():
    with pytest.raises(traj_dist_rs.TrajDistError, match="TooFewPoints"):
        traj_dist_rs.sspd([[0.0, 0.0]], [[0.0, 1.0]], distance_type="euclidean")


def test_invalid_distance_type():
    """Test invalid distance type"""
    traj1 = [[0.0, 0.0], [1.0, 1.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1]]

    with pytest.raises(traj_dist_rs.TrajDistError):
        traj_dist_rs.sspd(traj1, traj2, distance_type="invalid_distance_type")


def test_sowd_basic():
    """SOWD on a geohash lattice (spherical-only, cell-index units)"""
    traj1 = [[0.001, 0.001], [0.02, 0.011], [0.041, 0.001]]
    traj2 = [[0.001, 0.006], [0.02, 0.016], [0.051, 0.006]]

    distance = traj_dist_rs.sowd(traj1, traj2, precision=5)
    assert isinstance(distance, float)
    assert distance >= 0.0

    # Metric factory feeds the batch functions
    metric = traj_dist_rs.Metric.sowd(precision=5)
    distances = traj_dist_rs.pdist([traj1, traj2], metric=metric)
    assert distances.shape == (1,)

    with pytest.raises(ValueError, match="precision"):
        traj_dist_rs.sowd(traj1, traj2, 0)


def test_edwp_basic():
    """EDwP single pair (Euclidean default) and its DpResult contract"""
    traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

    result = traj_dist_rs.edwp(traj1, traj2, distance_type="euclidean")
    assert isinstance(result.distance, float)
    assert 0.0 < result.distance < 1.0
    assert result.matrix is None

    full = traj_dist_rs.edwp(
        traj1, traj2, distance_type="euclidean", use_full_matrix=True
    )
    assert full.matrix is not None and len(full.matrix) == len(traj1) * len(traj2)


def test_edwp_spherical():
    """EDwP spherical branch (1.1.0): great-circle kernels, metres"""
    traj1 = [[0.000, 0.000], [0.010, 0.005], [0.020, 0.000]]
    traj2 = [[0.001, 0.001], [0.011, 0.006], [0.021, 0.001]]

    result = traj_dist_rs.edwp(traj1, traj2, distance_type="spherical")
    assert isinstance(result.distance, float)
    assert 0.0 < result.distance < 1e5  # metres, sub-degree extent
    assert traj_dist_rs.edwp(traj1, traj1, distance_type="spherical").distance == 0.0

    metric = traj_dist_rs.Metric.edwp(distance_type="spherical")
    distances = traj_dist_rs.pdist([traj1, traj2], metric=metric)
    assert abs(distances[0] - result.distance) < 1e-9

    with pytest.raises(ValueError, match="Invalid distance type"):
        traj_dist_rs.edwp(traj1, traj2, distance_type="geodesic")


def test_readme_examples():
    """Test example code from README"""
    traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

    # SSPD
    distance = traj_dist_rs.sspd(traj1, traj2, distance_type="euclidean")
    assert isinstance(distance, float)
    assert not np.isnan(distance)

    # DTW
    result = traj_dist_rs.dtw(
        traj1, traj2, distance_type="euclidean", use_full_matrix=False
    )
    assert isinstance(result.distance, float)

    # Hausdorff
    distance = traj_dist_rs.hausdorff(traj1, traj2, distance_type="spherical")
    assert isinstance(distance, float)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
