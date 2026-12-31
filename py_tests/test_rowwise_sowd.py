"""Exact SOWD lattice-scope contracts for aligned and Cartesian batches."""

from itertools import combinations

import numpy as np
import pytest
import traj_dist_rs as td
from traj_dist_rs import (
    Metric,
    RowwiseError,
    TrajDistError,
    cdist,
    pdist,
    rowwise,
    sowd,
)

SCOPES = ("auto", "shared", "per_pair")


@pytest.fixture
def discriminator():
    # 2.0 baseline (Task 1), precision 1, in longitude/latitude order.
    return [[[0.0, 1.0]], [[-1.0, 1.0]]], [[[1.0, 1.0]], [[-1.0, 1.0]]]


def _assert_bits(got, expected):
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float64
    expected = np.asarray(expected, dtype=np.float64)
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("scope", ["SHARED", "unknown", "\ud800"])
def test_unsupported_scope_is_plain_traj_dist_error(scope):
    with pytest.raises(TrajDistError, match="lattice_scope") as caught:
        Metric.sowd(lattice_scope=scope)
    assert type(caught.value) is TrajDistError


@pytest.mark.parametrize("scope", [1, None])
def test_non_string_scope_is_type_error(scope):
    with pytest.raises(TypeError):
        Metric.sowd(lattice_scope=scope)


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("precision", [-1, 0, 13, 99])
def test_invalid_precision_is_plain_traj_dist_error(precision, scope):
    with pytest.raises(TrajDistError, match="precision") as caught:
        Metric.sowd(precision, lattice_scope=scope)
    assert type(caught.value) is TrajDistError


def test_default_precision_five_scope_preserves_legacy_batches():
    # Task 1's 2.0 baseline for @set 1 from the existing SOWD golden fixture.
    trajectories = [
        [[0.001, 0.001], [0.02, 0.011], [0.041, 0.001]],
        [[0.001, 0.006], [0.02, 0.016], [0.051, 0.006]],
        [
            [0.01, 0.01],
            [0.06, 0.01],
            [0.06, 0.06],
            [0.01, 0.06],
            [0.01, 0.03],
            [0.04, 0.03],
        ],
        [[0.02, 0.02], [0.05, 0.02], [0.05, 0.05], [0.02, 0.05]],
    ]
    default = Metric.sowd(precision=5)
    a, b = trajectories[:-1], trajectories[-1:]
    condensed = pdist(trajectories, default)
    matrix = cdist(a, b, default)
    # Allow cross-platform libm rounding on the recorded non-integral values.
    np.testing.assert_allclose(
        condensed,
        [0.25, 0.3414213562373095, 0.42677669529663687, 0.2, 0.25, 0.0],
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        matrix, [[0.42677669529663687], [0.25], [0.0]], rtol=1e-12, atol=0.0
    )
    for metric in (
        Metric.sowd(5),  # existing positional argument remains valid
        Metric.sowd(precision=5, lattice_scope="auto"),
        Metric.sowd(precision=5, lattice_scope="shared"),
    ):
        _assert_bits(pdist(trajectories, metric), condensed)
        _assert_bits(cdist(a, b, metric), matrix)


@pytest.mark.parametrize("parallel", [False, True])
def test_batch_scopes_preserve_shared_goldens_or_match_scalar_pairs(
    discriminator, parallel
):
    a, b = discriminator
    union = a + b
    precision = 1
    for metric in (
        Metric.sowd(precision),
        Metric.sowd(precision, lattice_scope="auto"),
        Metric.sowd(precision, lattice_scope="shared"),
    ):
        _assert_bits(
            pdist(union, metric, parallel=parallel), [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        )
        _assert_bits(cdist(a, b, metric, parallel=parallel), [[1.0, 0.0], [1.0, 0.0]])

    metric = Metric.sowd(precision, lattice_scope="per_pair")
    condensed = pdist(union, metric, parallel=parallel)
    matrix = cdist(a, b, metric, parallel=parallel)
    _assert_bits(condensed, [sowd(x, y, precision) for x, y in combinations(union, 2)])
    _assert_bits(matrix, [[sowd(x, y, precision) for y in b] for x in a])
    _assert_bits(condensed, [0.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    _assert_bits(matrix, [[0.0, 0.0], [1.0, 0.0]])


def test_rowwise_scopes_disagree_on_pinned_row(discriminator):
    a, b = discriminator
    precision = 1
    shared = Metric.sowd(precision, lattice_scope="shared")
    aligned = rowwise(a, b, shared)
    _assert_bits(aligned, [1.0, 0.0])
    _assert_bits(aligned, cdist(a, b, shared).diagonal())
    _assert_bits(aligned, pdist(a + b, shared)[[1, 4]])
    _assert_bits(rowwise(a, b, Metric.sowd(precision, lattice_scope="auto")), aligned)
    _assert_bits(rowwise(a, b, Metric.sowd(precision)), aligned)

    pairwise = rowwise(a, b, Metric.sowd(precision, lattice_scope="per_pair"))
    _assert_bits(pairwise, [sowd(x, y, precision) for x, y in zip(a, b)])
    _assert_bits(pairwise, [0.0, 0.0])
    assert aligned[0] != pairwise[0]


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("chunk_size", [None, 1, 2, 5, 9])
def test_rowwise_scope_independent_of_chunk_size_and_row_order(
    discriminator, scope, parallel, chunk_size
):
    a, b = discriminator
    # Row 0 needs the lon=-1 control points to distinguish a collection-wide
    # lattice from one built independently for each chunk. The final chunk at
    # size 2 has one row; mix borrowed arrays and lists on opposite sides.
    rows = [0, 0, 1, 0, 1]
    a = [np.asarray(a[i]) if j % 2 == 0 else a[i] for j, i in enumerate(rows)]
    b = [b[i] if j % 2 == 0 else np.asarray(b[i]) for j, i in enumerate(rows)]
    metric = Metric.sowd(1, lattice_scope=scope)
    reference = rowwise(a, b, metric, parallel=False)
    _assert_bits(
        reference, [0.0] * 5 if scope == "per_pair" else [1.0, 1.0, 0.0, 1.0, 0.0]
    )
    _assert_bits(
        rowwise(a, b, metric, parallel=parallel, chunk_size=chunk_size), reference
    )

    order = [4, 2, 0, 3, 1]
    reordered = rowwise(
        [a[i] for i in order],
        [b[i] for i in order],
        metric,
        parallel=parallel,
        chunk_size=chunk_size,
    )
    _assert_bits(reordered, reference[order])


@pytest.mark.parametrize("scope", SCOPES)
def test_sowd_non_binary_collinear_corner_split_matches_unsplit_path(scope):
    direct = [[-0.1, -0.3], [0.4, 1.2]]
    split = [[-0.1, -0.3], [0.0, 0.0], [0.4, 1.2]]
    assert sowd(direct, split, precision=1) == 0.0
    assert sowd(split, direct, precision=1) == 0.0
    metric = Metric.sowd(1, lattice_scope=scope)
    for parallel in (False, True):
        _assert_bits(rowwise([direct], [split], metric, parallel=parallel), [0.0])
        _assert_bits(rowwise([split], [direct], metric, parallel=parallel), [0.0])
    _assert_bits(cdist([direct], [split], metric), [[0.0]])
    _assert_bits(cdist([split], [direct], metric), [[0.0]])


def test_sowd_collinear_vertex_on_boundary_matches_unsplit_path():
    direct = td.sowd([[-1.0, 1.0], [1.0, 1.0]], [[-1.0, 1.0], [1.0, 1.0]], precision=1)
    a = [[-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]]
    b = [[-1.0, 1.0], [1.0, 1.0]]
    assert direct == 0.0
    assert td.sowd(a, b, precision=1) == 0.0
    assert td.sowd(b, a, precision=1) == 0.0
    shared = td.Metric.sowd(1, lattice_scope="shared")
    assert td.rowwise([a], [b], shared, parallel=False).tolist() == [0.0]


def test_sowd_segment_along_internal_grid_line_does_not_change_secondary_axis():
    a = [[-1.0, 0.0], [1.0, 0.0]]
    b = [[1.0, 0.0], [-1.0, 0.0]]
    anchor = [[-1.0, -1.0]]
    metric = td.Metric.sowd(1, lattice_scope="shared")
    for parallel in (False, True):
        out = td.rowwise([a, anchor], [b, anchor], metric, parallel=parallel)
        assert out.tolist() == [0.0, 0.0]


@pytest.mark.parametrize("parallel", [False, True])
def test_shared_zero_length_segment_at_internal_boundary_stays_in_start_cell(
    parallel,
):
    first = [
        [[1.0, 0.0], [1.0, 0.0]],
        [[1.0, -1.0]],
    ]
    second = [
        [[1.0, 0.0]],
        [[1.0, -1.0]],
    ]
    metric = Metric.sowd(1, lattice_scope="shared")
    _assert_bits(rowwise(first, second, metric, parallel=parallel), [0.0, 0.0])
    _assert_bits(cdist(first, second, metric, parallel=parallel).diagonal(), [0.0, 0.0])


@pytest.mark.parametrize("scope", SCOPES)
def test_singleton_sowd_paths_and_single_row(scope):
    pt = [[0.001, 0.001]]
    line = [[0.02, 0.011], [0.041, 0.001]]
    metric = Metric.sowd(5, lattice_scope=scope)
    _assert_bits(rowwise([pt], [pt], metric), [0.0])
    _assert_bits(rowwise([pt], [line], metric), [0.0])
    _assert_bits(cdist([pt], [pt], metric), [[0.0]])


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize(
    "precision, diagonal, opposite, cross",
    [
        (1, 3.0, 7.615773105863909, 7.0),
        (12, 1073741823.0, 1518500248.5738113, 1073741823.0),
    ],
)
def test_sowd_inclusive_geographic_bounds(scope, precision, diagonal, opposite, cross):
    # Keep each trajectory a singleton: a segment spanning the globe at
    # precision 12 would rasterize a prohibitively large cell path.
    corners = [[[-180.0, -90.0]], [[180.0, 90.0]], [[-180.0, 90.0]], [[180.0, -90.0]]]
    metric = Metric.sowd(precision, lattice_scope=scope)
    _assert_bits(rowwise(corners[:2], corners[2:], metric), [diagonal, diagonal])
    _assert_bits(
        cdist(corners[:2], corners[2:], metric), [[diagonal, cross], [cross, diagonal]]
    )
    condensed = pdist(corners, metric)
    _assert_bits(condensed[1:5], [diagonal, cross, cross, diagonal])
    # Opposite corners require hypot; the axis-aligned cells above are exact.
    np.testing.assert_allclose(condensed[[0, 5]], opposite, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize(
    "side, point, issue",
    [
        ("first", [np.nan, 1.0], "NonFiniteCoordinate"),
        ("second", [0.0, 91.0], "LatitudeOutOfRange"),
        ("first", [-181.0, 1.0], "LongitudeOutOfRange"),
    ],
)
def test_invalid_sowd_coordinate_has_row_side_and_specific_issue(
    discriminator, scope, side, point, issue
):
    a, b = discriminator
    (a if side == "first" else b)[1] = np.array([[0.0, 1.0], point])
    # Row zero is valid; a later failure must raise rather than return a prefix.
    with pytest.raises(RowwiseError, match=rf"{issue}.*index: 1") as caught:
        rowwise(a, b, Metric.sowd(1, lattice_scope=scope), parallel=True, chunk_size=1)
    error = caught.value
    assert (error.row, error.side, error.category) == (1, side, "invalid_trajectory")
    assert error.__cause__ is None


def test_sowd_row_conversion_category(discriminator):
    a, b = discriminator
    b[1] = np.array([[0.0, 1.0, 2.0]])
    with pytest.raises(RowwiseError) as caught:
        rowwise(a, b, Metric.sowd(1))
    error = caught.value
    assert (error.row, error.side, error.category) == (1, "second", "conversion")
    assert error.__cause__ is not None


def test_empty_shared_call_has_no_fabricated_row():
    with pytest.raises(TrajDistError, match="at least one pair") as caught:
        rowwise([], [], Metric.sowd(1, lattice_scope="shared"))
    # This is a collection preflight error, not a lattice-construction error.
    assert type(caught.value) is TrajDistError
    assert not hasattr(caught.value, "row")
