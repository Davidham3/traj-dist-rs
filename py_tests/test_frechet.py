"""
Tests for Frechet Distance (continuous) algorithm

Since 1.0.0-rc.6 the Rust implementation computes the exact continuous value:
an exact Eiter-Mannila-style decision predicate (directional free-space
propagation) bisected to adjacent doubles. The old cython-parity pins are
retired: the legacy cython kernel was simplified and deviated from the exact
value in both directions (e.g. 8.94427190999916 instead of 10.0 for the
counterexample below). Correctness is pinned instead by exact fixtures
(within a few ulp; test tolerance 1e-9), mathematical invariants, and the
independently implemented ``is_frechet_distance_at_most`` certificate
predicate.
"""

import math

import pytest
import traj_dist_rs
from test_framework import BaseDistanceTest

# Legacy buggy kernel returned 8.94427190999916 here; exact value is 10.0
COUNTEREXAMPLE_P = [[0.0, 0.0], [10.0, 0.0]]
COUNTEREXAMPLE_Q = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]]


class TestFrechetExactFixtures(BaseDistanceTest):
    """Exact-value fixtures for the rewritten continuous Frechet kernel"""

    @property
    def algorithm_name(self) -> str:
        return "frechet"

    def test_frechet_counterexample_exact(self):
        """The classic counterexample: 10.0 within the bisection bracket"""
        dist = traj_dist_rs.frechet(COUNTEREXAMPLE_P, COUNTEREXAMPLE_Q)
        assert abs(dist - 10.0) <= 1e-9, f"Expected ~10.0, got {dist}"

    def test_frechet_parallel_polylines(self):
        """Vertex-aligned parallel polylines at unit separation: exactly 1.0"""
        traj1 = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
        traj2 = [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
        dist = traj_dist_rs.frechet(traj1, traj2)
        assert abs(dist - 1.0) <= 1e-9, f"Expected ~1.0, got {dist}"

    def test_frechet_degenerate_repeated_points(self):
        """B collapses to a point: distance is the max endpoint link sqrt(5)"""
        traj1 = [[0.0, 0.0], [0.0, 0.0], [4.0, 0.0]]
        traj2 = [[2.0, 1.0], [2.0, 1.0]]
        dist = traj_dist_rs.frechet(traj1, traj2)
        assert abs(dist - math.sqrt(5.0)) < 1e-12, f"Expected sqrt(5), got {dist}"

    def test_frechet_identical(self):
        """Test Frechet with identical trajectories"""
        traj = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]
        dist = traj_dist_rs.frechet(traj, traj)
        assert dist == 0.0, f"Identical trajectories must have distance 0, got {dist}"

    def test_frechet_empty(self):
        """Test Frechet with empty trajectories"""
        empty = []
        traj = [[0.0, 0.0], [1.0, 1.0]]
        with pytest.raises(traj_dist_rs.TrajDistError, match="FirstInput.*Empty"):
            traj_dist_rs.frechet(empty, traj)

    def test_frechet_single_point(self):
        """One-point curves are exact: the point leashes the whole curve"""
        single = [[0.0, 0.0]]
        traj = [[0.0, 0.0], [1.0, 1.0]]
        dist = traj_dist_rs.frechet(single, traj)
        assert dist == math.sqrt(2.0)
        assert traj_dist_rs.frechet(traj, single) == dist
        assert traj_dist_rs.frechet(single, [[3.0, 4.0]]) == 5.0


class TestFrechetDecisionPredicate(BaseDistanceTest):
    """The exported certificate predicate must agree with frechet()"""

    @property
    def algorithm_name(self) -> str:
        return "frechet"

    @pytest.mark.parametrize(
        "traj1,traj2",
        [
            (COUNTEREXAMPLE_P, COUNTEREXAMPLE_Q),
            (
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
                [[0.0, 1.0], [3.0, 1.0]],
            ),
            (
                [[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]],
                [[0.5, 0.5], [2.0, 1.5], [3.5, 2.5]],
            ),
            ([[0.0, 0.0], [10.0, 0.0]], [[0.0, 5.0], [5.0, 10.0], [10.0, 5.0]]),
        ],
    )
    def test_predicate_certifies_returned_distance(self, traj1, traj2):
        """frechet() accepts its own value and rejects clearly below it"""
        d = traj_dist_rs.frechet(traj1, traj2)
        assert traj_dist_rs.is_frechet_distance_at_most(traj1, traj2, d)
        assert not traj_dist_rs.is_frechet_distance_at_most(traj1, traj2, d * 0.999)

    def test_predicate_boundary_exact(self):
        """Exact boundary behaviour on the counterexample: 10.0 is the threshold"""
        assert not traj_dist_rs.is_frechet_distance_at_most(
            COUNTEREXAMPLE_P, COUNTEREXAMPLE_Q, 9.999999
        )
        assert traj_dist_rs.is_frechet_distance_at_most(
            COUNTEREXAMPLE_P, COUNTEREXAMPLE_Q, 10.0
        )

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "eps,expected", [(1e155, False), (1e200, True), (2e200, True)]
    )
    def test_predicate_finite_large_parallel_segments(self, reverse, eps, expected):
        # Matching equal heights attains the endpoint lower bound, exactly 1e200.
        a = [[0.0, 0.0], [0.0, 1.0]]
        b = [[1e200, 0.0], [1e200, 1.0]]
        if reverse:
            a, b = b, a
        assert traj_dist_rs.is_frechet_distance_at_most(a, b, eps) is expected

    @pytest.mark.parametrize(
        "apex,eps,expected",
        [
            ([1.0, 1e-200], 1.0, True),
            ([1e-200, 1.0], 0.5, False),
            ([1e-200, 0.0], 0.0, True),
        ],
    )
    def test_predicate_ordinary_leash_with_a_tiny_coordinate(self, apex, eps, expected):
        a = [[0.0, 0.0], [2.0, 0.0]]
        b = [[0.0, 0.0], apex, [2.0, 0.0]]
        got = [
            traj_dist_rs.is_frechet_distance_at_most(p, q, eps)
            for p, q in ((a, b), (b, a))
        ]
        assert got == [expected, expected]

    def test_predicate_exceptional_thin_tent(self):
        s = 2.0**600
        h = 2.0**560
        a = [[0.0, 0.0], [s, 0.0]]
        b = [[0.0, 0.0], [s / 2.0, h], [s, 0.0]]
        assert [
            traj_dist_rs.is_frechet_distance_at_most(p, q, h / 4.0)
            for p, q in ((a, b), (b, a))
        ] == [False, False]

    def test_predicate_mixed_scale_uncertainty_is_a_library_error(self):
        a = [[0.0, 0.0], [0.0, 1.0]]
        b = [[1e200, 0.0], [1e200, 2.0], [1e200, 1.0]]
        with pytest.raises(traj_dist_rs.TrajDistError):
            traj_dist_rs.is_frechet_distance_at_most(a, b, 1e200)

    def test_predicate_monotone_ladder(self):
        """A fixed pair must flip exactly once along an eps ladder"""
        traj1 = [[1.0, 2.0], [8.0, 1.0], [3.0, 9.0], [7.0, 7.0], [9.0, 3.0], [2.0, 6.0]]
        traj2 = [[0.0, 0.0], [5.0, 8.0], [9.0, 1.0], [4.0, 4.0], [8.0, 9.0]]
        states = [
            traj_dist_rs.is_frechet_distance_at_most(traj1, traj2, k * 0.5)
            for k in range(41)
        ]
        flips = sum(1 for a, b in zip(states, states[1:]) if a != b)
        assert flips <= 1, f"predicate flipped {flips} times over the ladder"
        assert states[-1], "predicate must accept at large eps"

    def test_predicate_degenerate_curves(self):
        """Empty curves raise ValueError; one-point curves are decided"""
        with pytest.raises(traj_dist_rs.TrajDistError):
            traj_dist_rs.is_frechet_distance_at_most([], [[0.0, 0.0], [1.0, 1.0]], 1.0)
        single = [[0.0, 0.0]]
        traj = [[0.0, 0.0], [1.0, 1.0]]
        assert traj_dist_rs.is_frechet_distance_at_most(single, traj, math.sqrt(2.0))
        assert not traj_dist_rs.is_frechet_distance_at_most(
            single, traj, math.sqrt(2.0) - 1e-9
        )
        # 1.0.0-rc.7: a NaN threshold used to answer False, indistinguishable from
        # a real "not within eps". It is now rejected, like eps is in lcss/edr.
        with pytest.raises(traj_dist_rs.TrajDistError, match="NaN"):
            traj_dist_rs.is_frechet_distance_at_most(single, traj, float("nan"))
        assert traj_dist_rs.is_frechet_distance_at_most(single, traj, float("inf"))


class TestFrechetProperties(BaseDistanceTest):
    """Test mathematical properties of Frechet distance"""

    @property
    def algorithm_name(self) -> str:
        return "frechet"

    def test_frechet_symmetry(self):
        """Test Frechet symmetry: d(A,B) == d(B,A)"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]
        traj2 = [[0.0, 0.5], [1.0, 1.5], [2.0, 0.5]]

        dist12 = traj_dist_rs.frechet(traj1, traj2)
        dist21 = traj_dist_rs.frechet(traj2, traj1)

        assert dist12 == dist21, (
            f"Frechet should be exactly symmetric: {dist12} vs {dist21}"
        )

    def test_frechet_leq_discret_frechet(self):
        """Continuous Frechet <= discrete Frechet on many fixtures"""
        fixtures = [
            (COUNTEREXAMPLE_P, COUNTEREXAMPLE_Q),
            (
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
                [[0.0, 1.0], [3.0, 1.0]],
            ),
            (
                [[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]],
                [[0.5, 0.5], [2.0, 1.5], [3.5, 2.5]],
            ),
            ([[0.0, 0.0], [0.0, 0.0], [4.0, 0.0]], [[2.0, 1.0], [2.0, 1.0]]),
            (
                [[0.0, 0.0], [4.0, 4.0], [8.0, 0.0], [12.0, 4.0]],
                [[0.0, 2.0], [6.0, -2.0], [12.0, 2.0]],
            ),
            (
                [
                    [1.0, 2.0],
                    [8.0, 1.0],
                    [3.0, 9.0],
                    [7.0, 7.0],
                    [9.0, 3.0],
                    [2.0, 6.0],
                ],
                [[0.0, 0.0], [5.0, 8.0], [9.0, 1.0], [4.0, 4.0], [8.0, 9.0]],
            ),
        ]
        rng = __import__("random").Random(42)
        for _ in range(10):
            n = 2 + rng.randrange(5)
            m = 2 + rng.randrange(5)
            fixtures.append(
                (
                    [
                        [round(rng.uniform(0, 10), 1) for _ in range(2)]
                        for _ in range(n)
                    ],
                    [
                        [round(rng.uniform(0, 10), 1) for _ in range(2)]
                        for _ in range(m)
                    ],
                )
            )
        for traj1, traj2 in fixtures:
            cont_dist = traj_dist_rs.frechet(traj1, traj2)
            disc_dist = traj_dist_rs.discrete_frechet(
                traj1, traj2, distance_type="euclidean"
            ).distance
            assert cont_dist <= disc_dist + 1e-9, (
                f"Continuous Frechet ({cont_dist}) > Discrete Frechet ({disc_dist})"
            )

    def test_frechet_triangle_inequality_approx(self):
        """Test approximate triangle inequality: d(A,C) <= d(A,B) + d(B,C)"""
        traj_a = [[0.0, 0.0], [1.0, 0.0]]
        traj_b = [[0.0, 1.0], [1.0, 1.0]]
        traj_c = [[0.0, 2.0], [1.0, 2.0]]

        dist_ab = traj_dist_rs.frechet(traj_a, traj_b)
        dist_bc = traj_dist_rs.frechet(traj_b, traj_c)
        dist_ac = traj_dist_rs.frechet(traj_a, traj_c)

        assert dist_ac <= dist_ab + dist_bc + 1e-10, (
            f"Triangle inequality violated: d(A,C)={dist_ac} > d(A,B)+d(B,C)={dist_ab + dist_bc}"
        )


class TestFrechetBoundaryCases(BaseDistanceTest):
    """Test Frechet boundary cases"""

    @property
    def algorithm_name(self) -> str:
        return "frechet"

    def test_frechet_zero_coordinates(self):
        """Test Frechet with zero coordinates"""
        traj1 = [[0.0, 0.0], [0.0, 0.0]]
        traj2 = [[1.0, 1.0], [1.0, 1.0]]

        dist = traj_dist_rs.frechet(traj1, traj2)
        assert dist > 0
        assert math.isfinite(dist)

    def test_frechet_negative_coordinates(self):
        """Test Frechet with negative coordinates"""
        traj1 = [[-1.0, -1.0], [-2.0, -2.0]]
        traj2 = [[-3.0, -3.0], [-4.0, -4.0]]

        dist = traj_dist_rs.frechet(traj1, traj2)
        assert dist > 0
        assert math.isfinite(dist)

    def test_frechet_large_coordinates(self):
        """Test Frechet with large coordinates"""
        traj1 = [[1e6, 1e6], [1e6 + 1.0, 1e6 + 1.0]]
        traj2 = [[1e6 + 10.0, 1e6 + 10.0], [1e6 + 11.0, 1e6 + 11.0]]

        dist = traj_dist_rs.frechet(traj1, traj2)
        assert dist > 0
        assert math.isfinite(dist)

    def test_frechet_different_lengths(self):
        """Test Frechet with different length trajectories"""
        traj1 = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
        traj2 = [[0.0, 1.0], [3.0, 1.0]]

        dist = traj_dist_rs.frechet(traj1, traj2)
        assert dist > 0
        assert math.isfinite(dist)


class TestFrechetBatchComputation(BaseDistanceTest):
    """Test Frechet with batch computation (Metric API)"""

    @property
    def algorithm_name(self) -> str:
        return "frechet"

    def test_frechet_metric_factory(self):
        """Test Metric.frechet() factory method"""
        metric = traj_dist_rs.Metric.frechet()
        assert metric is not None

    def test_frechet_pdist(self):
        """Test Frechet with pdist: matches bare frechet bitwise"""
        import numpy as np

        trajectories = [
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            np.array([[0.5, 0.5], [1.5, 1.5]]),
        ]
        metric = traj_dist_rs.Metric.frechet()
        distances = traj_dist_rs.pdist(trajectories, metric=metric)
        assert len(distances) == 3  # 3 * 2 / 2
        expected = [
            traj_dist_rs.frechet(trajectories[i], trajectories[j])
            for i in range(3)
            for j in range(i + 1, 3)
        ]
        assert list(distances) == expected

    def test_frechet_cdist(self):
        """Test Frechet with cdist: matches bare frechet bitwise"""
        import numpy as np

        traj_a = [
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            np.array([[2.0, 2.0], [3.0, 4.0]]),
        ]
        traj_b = [np.array([[0.0, 1.0], [1.0, 0.0]])]
        metric = traj_dist_rs.Metric.frechet()
        matrix = traj_dist_rs.cdist(traj_a, traj_b, metric=metric)
        assert matrix.shape == (2, 1)
        for i, a in enumerate(traj_a):
            assert matrix[i, 0] == traj_dist_rs.frechet(a, traj_b[0])
