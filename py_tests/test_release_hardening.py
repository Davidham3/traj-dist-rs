"""Regression contracts from the 2.1.0 full-repository release audit."""

import math
import pickle
import sys
import weakref

import numpy as np
import pytest
import traj_dist_rs as td


class HugeLen(list):
    def __len__(self):
        return sys.maxsize


def test_pathological_list_length_returns_memory_error_not_panic():
    bad = HugeLen([[0.0, 0.0]])
    good = [[0.0, 0.0]]
    metric = td.Metric.dtw(distance_type="euclidean")

    with pytest.raises(MemoryError):
        td.sspd(bad, good, distance_type="euclidean")

    with pytest.raises(MemoryError):
        td.pdist([good, bad], metric)

    with pytest.raises(MemoryError):
        td.cdist([good], [bad], metric)

    with pytest.raises(MemoryError):
        td.rowwise([good], [bad], metric, parallel=False)


def test_list_conversion_accepts_a_lying_length():
    class ZeroLength(list):
        def __len__(self):
            return 0

    trajectory = ZeroLength([[0.0, 0.0], [1.0, 0.0]])
    assert (
        td.sspd(trajectory, [[0.0, 0.0], [1.0, 0.0]], distance_type="euclidean") == 0.0
    )


@pytest.mark.parametrize("operation", ["pdist", "cdist", "rowwise"])
def test_memory_error_releases_existing_numpy_guard(operation):
    owner = np.array([[0.0, 0.0], [1.0, 0.0]])
    owner_ref = weakref.ref(owner)
    bad = HugeLen([[0.0, 0.0]])
    metric = td.Metric.dtw(distance_type="euclidean")
    with pytest.raises(MemoryError):
        if operation == "pdist":
            td.pdist([owner, bad], metric, parallel=False)
        elif operation == "cdist":
            td.cdist([owner], [bad], metric, parallel=False)
        else:
            td.rowwise([owner], [bad], metric, parallel=False)
    del owner
    assert owner_ref() is None


def test_rowwise_generator_reusing_mutable_buffer_uses_collected_object_state():
    # The outer iterable is materialized as object references before row
    # conversion. A generator that reuses one mutable list therefore exposes
    # its final state to conversion; callers must yield independent rows.
    def tracks():
        buf = [[0.0, 0.0]]
        yield buf
        buf[0][0] = 10.0
        yield buf

    other = [[[0.0, 0.0]], [[10.0, 0.0]]]
    out = td.rowwise(
        tracks(),
        other,
        td.Metric.dtw(distance_type="euclidean"),
        parallel=False,
    )
    assert out.tolist() == [10.0, 0.0]


def test_rowwise_generator_reusing_mutable_point_uses_collected_object_state():
    def tracks():
        point = [0.0, 0.0]
        yield [point]
        point[0] = 10.0
        yield [point]

    other = [[[0.0, 0.0]], [[10.0, 0.0]]]
    out = td.rowwise(
        tracks(),
        other,
        td.Metric.dtw(distance_type="euclidean"),
        parallel=False,
    )
    assert out.tolist() == [10.0, 0.0]


def test_euclidean_projection_is_stable_when_squared_length_overflows():
    a = [[0.0, 0.0], [1e155, 0.0]]
    b = [[0.0, 0.0], [1e152, 0.0], [1e155, 0.0]]
    assert td.hausdorff(a, b, distance_type="euclidean") == 0.0


def test_euclidean_distance_preserves_tiny_nonzero_separation():
    a = [[0.0, 0.0]]
    b = [[1e-200, 0.0]]
    expected = 1e-200
    dtw_distance = td.dtw(a, b, distance_type="euclidean").distance
    assert dtw_distance > 0.0
    assert dtw_distance == pytest.approx(expected, rel=1e-12, abs=0.0)
    frechet_distance = td.discrete_frechet(a, b, distance_type="euclidean").distance
    assert frechet_distance > 0.0
    assert frechet_distance == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert td.lcss(a, b, 0.0, distance_type="euclidean").distance == 1.0


def test_euclidean_point_to_segment_preserves_tiny_interior_offset():
    a = [[-1.0, 0.0], [0.0, 1e-200], [1.0, 0.0]]
    b = [[-1.0, 0.0], [1.0, 0.0]]
    hausdorff_distance = td.hausdorff(a, b, distance_type="euclidean")
    assert hausdorff_distance > 0.0
    assert hausdorff_distance == pytest.approx(1e-200, rel=1e-12, abs=0.0)
    assert td.sspd(a, b, distance_type="euclidean") > 0.0


def test_euclidean_projection_handles_subnormal_and_overflowing_segments():
    sparse = [[0.0, 0.0], [2e-162, 0.0]]
    dense = [[0.0, 0.0], [1e-162, 0.0], [2e-162, 0.0]]
    assert td.hausdorff(sparse, dense, distance_type="euclidean") == 0.0
    assert td.sspd(sparse, dense, distance_type="euclidean") == 0.0

    huge = [[-1e308, 0.0], [1e308, 0.0]]
    midpoint = [[-1e308, 0.0], [0.0, 0.0], [1e308, 0.0]]
    assert td.hausdorff(huge, midpoint, distance_type="euclidean") == 0.0
    assert td.sspd(huge, midpoint, distance_type="euclidean") == 0.0


@pytest.mark.parametrize("full", [False, True])
def test_edwp_tiny_segment_projection_is_not_degenerate(full):
    s = 1e-200
    base = [[0.0, 0.0], [2.0 * s, 0.0]]
    apex = [[0.0, 0.0], [s, s], [2.0 * s, 0.0]]
    distance = td.edwp(
        base, apex, distance_type="euclidean", use_full_matrix=full
    ).distance
    assert distance > 0.0
    assert distance == pytest.approx(s, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "path,probe",
    [
        ([[10.0, 20.0], [10.0, 20.0]], [[11.0, 21.0], [11.0, 21.0]]),
        ([[0.0, 0.0], [0.0, 0.0]], [[1e-8, 0.0], [1e-8, 0.0]]),
        ([[180.0, 0.0], [-180.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]),
        ([[30.0, 90.0], [-120.0, 90.0]], [[0.0, 0.0], [0.0, 0.0]]),
        ([[0.0, -90.0], [90.0, -90.0]], [[45.0, 0.0], [45.0, 0.0]]),
    ],
)
def test_spherical_zero_length_arcs_behave_as_points(path, probe):
    point_distance = td.hausdorff(path[:1], probe[:1], distance_type="spherical")
    assert math.isfinite(point_distance)
    hausdorff_distance = td.hausdorff(path, probe, distance_type="spherical")
    assert hausdorff_distance == pytest.approx(point_distance, rel=1e-9, abs=1e-6)
    sspd_distance = td.sspd(path, probe, distance_type="spherical")
    assert sspd_distance == pytest.approx(point_distance, rel=1e-9, abs=1e-6)

    for name in ("hausdorff", "sspd"):
        metric = getattr(td.Metric, name)(distance_type="spherical")
        scalar = hausdorff_distance if name == "hausdorff" else sspd_distance
        row = td.rowwise([path], [probe], metric, parallel=False)
        assert row.tolist() == [scalar]


def test_spherical_duplicate_vertex_does_not_change_path_geometry():
    repeated_vertex = [[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]]
    dense = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    assert td.hausdorff(repeated_vertex, dense, distance_type="spherical") <= 1e-6
    assert td.sspd(repeated_vertex, dense, distance_type="spherical") <= 1e-6
    assert td.hausdorff(dense, repeated_vertex, distance_type="spherical") <= 1e-6
    assert td.sspd(dense, repeated_vertex, distance_type="spherical") <= 1e-6


def test_spherical_huge_finite_longitudes_are_finite_and_consistent():
    half_circumference = math.pi * 6_378_137.0
    for lon1, lon2 in [
        (-1e308, 1e308),
        (1e308, -1e308),
        (-sys.float_info.max, sys.float_info.max),
    ]:
        first = [[lon1, 0.0], [lon1, 0.0]]
        second = [[lon2, 0.0], [lon2, 0.0]]
        cached = td.hausdorff(first, second, distance_type="spherical")
        uncached = td.edwp(first, second, distance_type="spherical").distance
        for value in (cached, uncached):
            assert math.isfinite(value)
            assert 0.0 <= value <= half_circumference + 1.0
        assert cached == pytest.approx(uncached, rel=1e-12, abs=0.0)
        assert math.isfinite(td.sspd(first, second, distance_type="spherical"))
        assert math.isfinite(td.dtw(first, second, distance_type="spherical").distance)


def test_spherical_physical_aliases_are_zero_at_zero_threshold():
    assert (
        td.edr([[-180.0, 0.0]], [[180.0, 0.0]], 0.0, distance_type="spherical").distance
        == 0
    )
    assert (
        td.edr([[0.0, 90.0]], [[180.0, 90.0]], 0.0, distance_type="spherical").distance
        == 0
    )
    assert (
        td.edr([[0.0, -90.0]], [[90.0, -90.0]], 0.0, distance_type="spherical").distance
        == 0
    )


def test_spherical_cached_path_keeps_adjacent_longitude_difference():
    lon1 = 120.00000000000003
    lon2 = 120.00000000000004
    assert lon1 != lon2
    assert (
        td.edr([[lon1, 0.0]], [[lon2, 0.0]], 0.0, distance_type="spherical").distance
        == 1
    )
    assert (
        td.lcss([[lon1, 0.0]], [[lon2, 0.0]], 0.0, distance_type="spherical").distance
        == 1.0
    )


def test_sspd_returns_finite_mean_when_intermediate_sum_overflows():
    a = [[0.0, 0.0], [0.0, 0.0]]
    b = [[1e308, 0.0], [1e308, 0.0]]
    assert td.sspd(a, b, distance_type="euclidean") == pytest.approx(1e308, rel=1e-12)


def test_rowwise_error_attributes_survive_pickle():
    with pytest.raises(td.RowwiseError) as caught:
        td.rowwise(
            [[]],
            [[[0.0, 0.0]]],
            td.Metric.dtw(distance_type="euclidean"),
            parallel=False,
        )
    error = caught.value
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is td.RowwiseError
    assert (restored.row, restored.side, restored.category) == (
        error.row,
        error.side,
        error.category,
    )
    assert str(restored) == str(error)


def test_edwp_equal_length_score_tie_is_symmetric_across_api_paths():
    a = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]
    b = [[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 0.0]]
    for distance_type in ("euclidean", "spherical"):
        for full in (False, True):
            ab = td.edwp(
                a, b, distance_type=distance_type, use_full_matrix=full
            ).distance
            ba = td.edwp(
                b, a, distance_type=distance_type, use_full_matrix=full
            ).distance
            assert ab == ba
            if distance_type == "euclidean":
                assert ab == pytest.approx(3.0 / 7.0, rel=1e-12, abs=0.0)
        metric = td.Metric.edwp(distance_type=distance_type)
        for parallel in (False, True):
            rows = td.rowwise([a], [b], metric, parallel=parallel)
            swapped = td.rowwise([b], [a], metric, parallel=parallel)
            assert rows.tolist() == swapped.tolist()
            assert (
                td.cdist([a], [b], metric, parallel=parallel).tolist()
                == td.cdist([b], [a], metric, parallel=parallel).tolist()
            )
            assert (
                td.pdist([a, b], metric, parallel=parallel).tolist()
                == td.pdist([b, a], metric, parallel=parallel).tolist()
            )


def test_euclidean_projection_with_huge_common_offset_keeps_tiny_direction():
    for y in (1e200, 8e123):
        sparse = [[0.0, y], [2e-200, y]]
        dense = [[0.0, y], [1e-200, y], [2e-200, y]]
        assert td.hausdorff(sparse, dense, distance_type="euclidean") == 0.0
        assert td.sspd(sparse, dense, distance_type="euclidean") == 0.0
    a = 1e170
    b = 1.0000000000000004e170
    p = 1.0000000000000003e170
    sparse = [[a, 0.0], [b, 0.0]]
    dense = [[a, 0.0], [p, 0.0], [b, 0.0]]
    assert td.hausdorff(sparse, dense, distance_type="euclidean") == 0.0
    assert td.sspd(sparse, dense, distance_type="euclidean") == 0.0


def test_euclidean_projection_huge_diagonal_midpoint():
    s = 1.5 * 2.0**1023
    for x, y in ((1e308, 1e308), (s, 0.75 * s)):
        sparse = [[0.0, 0.0], [x, y]]
        dense = [[0.0, 0.0], [x / 2.0, y / 2.0], [x, y]]
        assert td.hausdorff(sparse, dense, distance_type="euclidean") == 0.0
        assert td.sspd(sparse, dense, distance_type="euclidean") == 0.0


def test_euclidean_projection_huge_diagonal_overflowing_dot():
    s = 1.25 * 2.0**1023
    a = [0.0, 0.0]
    b = [s, s]
    p = [0.875 * s, 0.875 * s]
    sparse = [a, b]
    dense = [a, p, b]
    assert td.hausdorff(sparse, dense, distance_type="euclidean") == 0.0
    assert td.sspd(sparse, dense, distance_type="euclidean") == 0.0
