"""
LCSS (Longest Common Subsequence) algorithm test cases

The checked-in positive-eps fixtures were audited for strict vs inclusive
matching. Re-audit if the corpus changes. The planar zero-eps fixture uses
an independent inclusive LCS reference.
"""

import json
import shutil
import subprocess
import sys

import pytest
from test_framework import (
    DistanceTestWithHyperparameters,
    get_hyperparameter_value_from_metainfo,
    load_test_data_by_metainfo,
)


def test_lcss_zero_generator_rewrites_metadata_idempotently(data_dir, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    source = "cython_samples/lcss_euclidean_eps_0.0.parquet"
    reference = "paper_samples/lcss_inclusive_euclidean_eps_0.0.parquet"
    metadata = "metainfo/lcss.jsonl"
    data = tmp_path / "py_tests" / "data"
    for path in (source, reference, metadata):
        (data / path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data_dir / source, data / source)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "generate_lcss_zero_samples.py"
    shutil.copyfile(data_dir.parents[1] / "scripts" / script.name, script)

    rows = (data_dir / metadata).read_text().splitlines()
    zero = json.loads(rows[0])
    rows[0] = json.dumps(dict(zero, sample_file=source, implemented_by="cydist"))
    (data / metadata).write_text("\n".join(rows) + "\n")

    for _ in range(2):
        subprocess.run([sys.executable, str(script)], check=True)
        rewritten = (data / metadata).read_text().splitlines()
        assert json.loads(rewritten[0]) == dict(
            zero, sample_file=reference, implemented_by="reference"
        )
        assert rewritten[1:] == rows[1:]
        distances = pq.read_table(data / reference, columns=["distance"])["distance"]
        assert len(distances) == 1225
        assert distances[171].as_py() == 0.9
        assert distances[1077].as_py() == 0.8


def test_lcss_accuracy_rejects_strict_zero_metadata(all_metainfo, tmp_path):
    rows = [
        row.model_copy(update={"implemented_by": "cydist"}) if row.eps == 0 else row
        for row in all_metainfo["lcss"]
    ]
    with pytest.raises(AssertionError, match="inclusive zero-eps reference"):
        TestLCSSEuclidean().test_lcss_euclidean_accuracy({"lcss": rows}, tmp_path)


@pytest.mark.parametrize("cost, eps, expected", [(1.0, 1.0, 0.0), (0.0, 0.0, 0.0)])
@pytest.mark.parametrize("use_full", [False, True])
def test_lcss_includes_equal_cost(cost, eps, expected, use_full):
    import numpy as np
    import traj_dist_rs

    coordinate = traj_dist_rs.lcss(
        [[0.0, 0.0]],
        [[cost, 0.0]],
        distance_type="euclidean",
        eps=eps,
        use_full_matrix=use_full,
    )
    matrix = traj_dist_rs.lcss_with_matrix(np.array([[cost]]), eps, use_full)
    assert coordinate.distance == matrix.distance == expected
    if use_full:
        assert coordinate.matrix[-1] == matrix.matrix[-1] == 1.0


class TestLCSSEuclidean(DistanceTestWithHyperparameters):
    """Test LCSS Euclidean distance"""

    @property
    def algorithm_name(self) -> str:
        return "lcss"

    def test_lcss_euclidean_accuracy(self, all_metainfo, data_dir):
        """
        Test LCSS Euclidean distance accuracy

        Compare against the audited corpus and the inclusive zero-eps reference.
        """
        lcss_metainfo = all_metainfo.get("lcss", [])
        euclidean_metainfo = [m for m in lcss_metainfo if m.type_d == "euclidean"]

        if not euclidean_metainfo:
            # Policy: fail loudly, never skip (see conftest.py):
            # a skip would silently shrink the correctness net.
            raise RuntimeError("LCSS Euclidean distance test data not found")

        zero_rows = [row for row in euclidean_metainfo if row.eps == 0]
        assert (
            len(zero_rows) == 1
            and zero_rows[0].implemented_by == "reference"
            and zero_rows[0].sample_file
            == "paper_samples/lcss_inclusive_euclidean_eps_0.0.parquet"
        ), "Planar LCSS accuracy requires the inclusive zero-eps reference"

        # Test all eps values
        for metainfo in euclidean_metainfo:
            eps = get_hyperparameter_value_from_metainfo(metainfo)
            test_data = load_test_data_by_metainfo(metainfo, data_dir)
            self._test_accuracy(test_data, "euclidean", eps)

    def test_lcss_euclidean_identical_trajectories(self):
        """Test that distance for identical trajectories should be close to 0"""
        self._check_identical_trajectories("euclidean", eps=1e-6)

    def test_lcss_euclidean_simple_case(self):
        """Test simple trajectory pair"""
        self._check_simple_case("euclidean", eps=0.5)

    def test_lcss_euclidean_empty_trajectory(self):
        """Test empty trajectory case"""
        self._check_empty_trajectory("euclidean", eps=1.0)

    def test_lcss_euclidean_eps_effect(self):
        """Test eps parameter effect"""
        self._check_hyperparameter_effect("euclidean", 0.05, 1000.0)

    def test_lcss_euclidean_single_point(self):
        """Test single point trajectory"""
        self._check_single_point("euclidean", eps=0.5)


class TestLCSSSpherical(DistanceTestWithHyperparameters):
    """Test LCSS Spherical distance"""

    @property
    def algorithm_name(self) -> str:
        return "lcss"

    def test_lcss_spherical_accuracy(self, all_metainfo, data_dir):
        """
        Test LCSS Spherical distance accuracy

        Compare against the audited corpus and the inclusive zero-eps reference.
        """
        lcss_metainfo = all_metainfo.get("lcss", [])
        spherical_metainfo = [m for m in lcss_metainfo if m.type_d == "spherical"]

        if not spherical_metainfo:
            # Policy: fail loudly, never skip (see conftest.py):
            # a skip would silently shrink the correctness net.
            raise RuntimeError("LCSS Spherical distance test data not found")

        # Test all eps values
        for metainfo in spherical_metainfo:
            eps = get_hyperparameter_value_from_metainfo(metainfo)
            test_data = load_test_data_by_metainfo(metainfo, data_dir)
            self._test_accuracy(test_data, "spherical", eps)

    def test_lcss_spherical_identical_trajectories(self):
        """Test that distance for identical trajectories should be close to 0"""
        self._check_identical_trajectories("spherical", eps=1e-6)

    def test_lcss_spherical_simple_case(self):
        """Test simple trajectory pair"""
        self._check_simple_case("spherical", eps=1.0)

    def test_lcss_spherical_eps_effect(self):
        """Test eps parameter effect"""
        self._check_hyperparameter_effect("spherical", 10.0, 100000.0)


class TestLCSSParameterValidation(DistanceTestWithHyperparameters):
    """Test LCSS parameter validation"""

    @property
    def algorithm_name(self) -> str:
        return "lcss"

    def test_lcss_invalid_distance_type(self):
        """Test that invalid distance type should raise exception"""
        self._check_invalid_distance_type()

    def test_lcss_valid_distance_types(self):
        """Test valid distance types"""
        self._check_valid_distance_types()

    def test_lcss_invalid_trajectory_format(self):
        """Test that invalid trajectory format should raise exception"""
        self._check_invalid_trajectory_format()

    def test_lcss_eps_parameter(self):
        """Test eps parameter effect and validation"""
        traj1 = [[0.0, 0.0], [1.0, 1.0]]
        traj2 = [[0.0, 0.0], [1.0, 1.0]]

        # Small eps should match identical points (distance is 0)
        distance_small = self._call_distance_function(traj1, traj2, "euclidean", 1e-6)
        assert distance_small < 1e-8

        # Degenerate thresholds (negative / NaN / infinite) are rejected at
        # the boundary: they silently disable matching instead of erroring.
        for bad_eps in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                self._call_distance_function(traj1, traj2, "euclidean", bad_eps)

        # Very large eps should match all points
        distance_large = self._call_distance_function(traj1, traj2, "euclidean", 1e10)
        assert distance_large < 1e-8
