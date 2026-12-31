"""Acceptance tests for Python's aligned trajectory distances."""

import inspect
import sys
import weakref

import numpy as np
import pytest
import traj_dist_rs as td
from traj_dist_rs import _lib


@pytest.fixture
def dtw_metric():
    return td.Metric.dtw(distance_type="euclidean")


@pytest.fixture
def ragged_pairs():
    return (
        [[[0.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 1.0], [3.0, 0.0]], [[0.0, 0.0]]],
        [[[0.0, 0.0], [1.0, 0.0]], [[2.0, 1.0], [6.0, 0.0]], [[0.0, 3.0], [4.0, 0.0]]],
    )


def assert_row_error(error, row, side, category):
    assert (error.row, error.side, error.category) == (row, side, category)
    assert f"row {row} ({side})" in str(error)


def assert_plain_error(error):
    assert type(error) is td.TrajDistError
    assert isinstance(error, ValueError)
    assert not isinstance(error, td.RowwiseError)
    for name in ("row", "side", "category"):
        assert not hasattr(error, name)


def test_signature_and_exports():
    assert str(inspect.signature(td.rowwise)) == (
        "(trajectories_a, trajectories_b, metric, *, "
        "parallel=True, show_progress=False, chunk_size=None)"
    )
    assert (
        str(inspect.signature(td.Metric.sowd))
        == "(precision=7, *, lattice_scope='auto')"
    )
    assert td.rowwise is _lib.rowwise
    assert td.RowwiseError is _lib.RowwiseError
    assert {"rowwise", "RowwiseError"} <= set(td.__all__)
    assert issubclass(td.RowwiseError, td.TrajDistError)
    assert issubclass(td.RowwiseError, ValueError)


def test_metric_is_required(dtw_metric):
    rows = [[[0.0, 0.0]]]
    with pytest.raises(TypeError, match="metric"):
        td.rowwise(rows, rows)
    np.testing.assert_array_equal(td.rowwise(rows, rows, metric=dtw_metric), [0.0])


@pytest.mark.parametrize("extra", [(False,), (False, True), (False, True, 2)])
def test_options_are_keyword_only(dtw_metric, extra):
    rows = [[[0.0, 0.0]]]
    with pytest.raises(TypeError):
        td.rowwise(rows, rows, dtw_metric, *extra)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    ("algorithm", "distance_type", "args"),
    [
        ("dtw", "euclidean", ()),
        ("hausdorff", "spherical", ()),
        ("lcss", "euclidean", (1.5,)),
    ],
)
def test_ragged_rows_match_single_pair_api(
    ragged_pairs, parallel, algorithm, distance_type, args
):
    first, second = ragged_pairs
    metric = getattr(td.Metric, algorithm)(*args, distance_type=distance_type)
    measure = getattr(td, algorithm)
    expected = []
    for a, b in zip(first, second, strict=True):
        result = measure(a, b, *args, distance_type=distance_type)
        expected.append(result.distance if isinstance(result, td.DpResult) else result)
    assert len(set(expected)) == len(first)  # A reordered output must fail.

    out = td.rowwise(first, second, metric, parallel=parallel, chunk_size=2)

    assert isinstance(out, np.ndarray)
    assert out.shape == (len(first),)
    assert out.dtype == np.dtype(np.float64)
    np.testing.assert_allclose(out, expected, rtol=1e-13, atol=0)


def test_single_row_result_does_not_follow_list_mutations(dtw_metric):
    first, second = [[[0.0, 0.0]]], [[[3.0, 4.0]]]
    out = td.rowwise(first, second, dtw_metric)
    assert out.shape == (1,)
    assert out.dtype == np.dtype(np.float64)
    assert first == [[[0.0, 0.0]]]
    assert second == [[[3.0, 4.0]]]
    first[0][0][0] = 3.0
    second[0][0][1] = 0.0
    np.testing.assert_array_equal(out, [5.0])
    np.testing.assert_array_equal(td.rowwise(first, second, dtw_metric), [0.0])


def test_tuple_and_object_array_collections_of_row_views(dtw_metric):
    owner = np.array([[[0.0, 0.0]], [[3.0, 4.0]], [[6.0, 8.0]]])
    first = tuple(owner[:2])
    second = np.empty(2, dtype=object)
    second[0], second[1] = owner[2], owner[1]
    for row in second:
        row.flags.writeable = False

    np.testing.assert_array_equal(td.rowwise(first, second, dtw_metric), [10.0, 0.0])


@pytest.mark.parametrize("parallel", [False, True])
def test_aliased_3d_views_do_not_mutate_or_retain_owner(dtw_metric, parallel):
    points = [
        [[0.0, 0.0], [1.0, 0.0]],
        [[0.0, 3.0], [1.0, 3.0]],
        [[0.0, 8.0], [1.0, 8.0]],
    ]
    owner = np.array(points)
    owner_ref = weakref.ref(owner)
    # Both sides iterate as C-order 2D views; their backing storage overlaps.
    out = td.rowwise(owner[:-1], owner[1:], dtw_metric, parallel=parallel)

    np.testing.assert_array_equal(owner, points)
    np.testing.assert_array_equal(out, [6.0, 10.0])
    # Post-call writes and reuse are allowed. The Rust binding unit tests
    # directly check array pointer identity and the rust-numpy borrow registry.
    owner[1] = owner[0]
    np.testing.assert_array_equal(
        td.rowwise(owner[:-1], owner[1:], dtw_metric, parallel=parallel), [0.0, 16.0]
    )
    del owner
    assert owner_ref() is None
    np.testing.assert_array_equal(out, [6.0, 10.0])


def test_distinct_one_shot_generators(dtw_metric, ragged_pairs):
    first, second = ragged_pairs
    a, b = (row for row in first), (row for row in second)
    expected = td.rowwise(first, second, dtw_metric)

    np.testing.assert_array_equal(td.rowwise(a, b, dtw_metric), expected)
    assert next(a, None) is None
    assert next(b, None) is None


def test_same_one_shot_generator_cannot_supply_both_collections(
    dtw_metric, ragged_pairs
):
    # The first argument exhausts it, so the second contributes zero rows.
    rows = (row for row in ragged_pairs[0])
    with pytest.raises(td.TrajDistError, match=r"same number.*got 3 and 0") as caught:
        td.rowwise(rows, rows, dtw_metric)
    assert_plain_error(caught.value)


@pytest.mark.parametrize(
    ("bad_row", "side", "cause_type", "message"),
    [
        pytest.param(
            np.zeros((2, 4))[:, ::2],
            "first",
            td.TrajDistError,
            "contiguous",
            id="strided",
        ),
        pytest.param(
            np.zeros((2, 2), dtype=np.float32),
            "second",
            td.TrajDistError,
            "float64",
            id="dtype",
        ),
        pytest.param(np.zeros((2, 3)), "first", td.TrajDistError, "shape", id="shape"),
        pytest.param(
            ((0.0, 0.0),), "second", TypeError, "list of XY points", id="inner-tuple"
        ),
    ],
)
def test_invalid_rows_chain_conversion_exception(
    dtw_metric, bad_row, side, cause_type, message
):
    first, second = [[(0.0, 0.0)]] * 2, [[(0.0, 0.0)]] * 2
    (first if side == "first" else second)[1] = bad_row

    with pytest.raises(td.RowwiseError, match="trajectory conversion failed") as caught:
        td.rowwise(first, second, dtw_metric)

    assert_row_error(caught.value, 1, side, "conversion")
    assert type(caught.value.__cause__) is cause_type
    assert message in str(caught.value.__cause__)


def test_coordinate_float_exception_is_chained_by_identity(dtw_metric):
    sentinel = RuntimeError("coordinate conversion failed")

    class BadCoordinate:
        def __float__(self):
            raise sentinel

    with pytest.raises(td.RowwiseError) as caught:
        td.rowwise([[[0.0, 0.0]]], [[[BadCoordinate(), 0.0]]], dtw_metric)

    assert_row_error(caught.value, 0, "second", "conversion")
    assert caught.value.__cause__ is sentinel


@pytest.mark.parametrize(
    "exception",
    [
        KeyboardInterrupt(),
        SystemExit(2),
        GeneratorExit(),
        MemoryError("no memory"),
    ],
    ids=["KeyboardInterrupt", "SystemExit", "GeneratorExit", "MemoryError"],
)
def test_coordinate_float_control_flow_and_memory_errors_propagate_unchanged(
    dtw_metric, exception
):
    sentinel = exception

    class CoordinateRaises:
        def __float__(self):
            raise sentinel

    with pytest.raises(type(sentinel)) as caught:
        td.rowwise(
            [[[0.0, 0.0]]],
            [[[CoordinateRaises(), 0.0]]],
            dtw_metric,
            parallel=False,
        )

    assert caught.value is sentinel
    assert not isinstance(caught.value, td.RowwiseError)


@pytest.mark.parametrize("argument", ["first", "second", "metric"])
def test_invalid_top_level_argument_remains_type_error(dtw_metric, argument):
    args = {"first": [[[0.0, 0.0]]], "second": [[[0.0, 0.0]]], "metric": dtw_metric}
    args[argument] = object()
    with pytest.raises(TypeError) as caught:
        td.rowwise(*args.values())
    assert type(caught.value) is TypeError


@pytest.mark.parametrize(
    ("n_a", "n_b", "message"),
    [
        pytest.param(2, 1, "same number", id="mismatch"),
        pytest.param(0, 1, "same number", id="empty-first"),
        pytest.param(1, 0, "same number", id="empty-second"),
        pytest.param(0, 0, "at least one pair", id="both-empty"),
    ],
)
def test_collection_errors_precede_row_conversion(dtw_metric, n_a, n_b, message):
    # A nonempty side supplies rows that cannot be converted.
    with pytest.raises(td.TrajDistError, match=message) as caught:
        td.rowwise([object()] * n_a, [object()] * n_b, dtw_metric)
    assert_plain_error(caught.value)


@pytest.mark.parametrize("side", ["first", "second"])
def test_outer_iterator_error_propagates_by_identity(dtw_metric, side):
    sentinel = RuntimeError("outer iteration failed")

    def broken_collection():
        yield [[0.0, 0.0]]
        raise sentinel

    first = second = [[[0.0, 0.0]]]
    if side == "first":
        first = broken_collection()
    else:
        second = broken_collection()
    with pytest.raises(RuntimeError) as caught:
        td.rowwise(first, second, dtw_metric)
    assert caught.value is sentinel


@pytest.mark.parametrize(
    ("algorithm", "bad_row", "side", "issue"),
    [
        pytest.param("dtw", [], "first", "Empty", id="empty"),
        pytest.param("sspd", [[0.0, 0.0]], "second", "TooFewPoints", id="too-few"),
        pytest.param(
            "dtw",
            [[float("inf"), 0.0]],
            "second",
            r"NonFiniteCoordinate.*inf",
            id="inf",
        ),
        pytest.param(
            "sowd", [[1.0, 91.0]], "first", "LatitudeOutOfRange", id="latitude"
        ),
        pytest.param(
            "sowd", [[181.0, 1.0]], "second", "LongitudeOutOfRange", id="longitude"
        ),
    ],
)
def test_invalid_trajectory_preserves_side_and_issue(algorithm, bad_row, side, issue):
    metric = (
        td.Metric.sowd()
        if algorithm == "sowd"
        else getattr(td.Metric, algorithm)(distance_type="euclidean")
    )
    valid = [[0.0, 0.0], [1.0, 1.0]]
    first, second = [valid, valid], [valid, valid]
    (first if side == "first" else second)[1] = bad_row

    with pytest.raises(td.RowwiseError, match=issue) as caught:
        td.rowwise(first, second, metric)

    assert_row_error(caught.value, 1, side, "invalid_trajectory")
    assert caught.value.__cause__ is None


@pytest.mark.parametrize("parallel", [False, True])
def test_nan_preflight_reports_row_and_side(dtw_metric, parallel):
    valid = [[0.0, 0.0]]
    bad = [[float("nan"), 0.0]]
    with pytest.raises(td.RowwiseError, match=r"NonFiniteCoordinate.*NaN") as caught:
        td.rowwise(
            [valid] * 8,
            [valid] * 5 + [bad] + [valid] * 2,
            dtw_metric,
            parallel=parallel,
        )
    assert_row_error(caught.value, 5, "second", "invalid_trajectory")
    assert caught.value.__cause__ is None


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("nan_row", [0, 1])
def test_preflight_orders_conversion_and_validation_by_row(
    dtw_metric, parallel, nan_row
):
    valid = [[0.0, 0.0]]
    first = [valid, valid]
    first[nan_row] = [[float("nan"), 0.0]]
    second = [np.zeros((2, 3)), valid]

    with pytest.raises(td.RowwiseError) as caught:
        td.rowwise(first, second, dtw_metric, parallel=parallel)

    if nan_row == 0:
        assert_row_error(caught.value, 0, "first", "invalid_trajectory")
        assert "NonFiniteCoordinate" in str(caught.value)
        assert caught.value.__cause__ is None
    else:
        assert_row_error(caught.value, 0, "second", "conversion")
        assert "shape" in str(caught.value.__cause__)


@pytest.mark.parametrize("base", [td.TrajDistError, ValueError])
def test_rowwise_error_is_catchable_by_base_class(dtw_metric, base):
    with pytest.raises(base) as caught:
        td.rowwise([[]], [[[0.0, 0.0]]], dtw_metric)
    assert isinstance(caught.value, td.RowwiseError)


@pytest.mark.parametrize(
    ("attribute", "replacement"), [("row", 99), ("side", "pair"), ("category", "other")]
)
def test_error_metadata_cannot_be_assigned_or_deleted(
    dtw_metric, attribute, replacement
):
    with pytest.raises(td.RowwiseError) as caught:
        td.rowwise([[]], [[[0.0, 0.0]]], dtw_metric)
    error = caught.value
    original = getattr(error, attribute)
    with pytest.raises(AttributeError):
        setattr(error, attribute, replacement)
    with pytest.raises(AttributeError):
        delattr(error, attribute)
    assert getattr(error, attribute) == original


@pytest.mark.parametrize("parallel", [False, True])
def test_runtime_overflow_after_first_chunk_has_no_partial_result_or_done(
    dtw_metric, parallel, capfd
):
    valid = [[0.0, 0.0]]
    first, second = [valid] * 8, [valid] * 8
    first[5], second[5] = [[sys.float_info.max, 0.0]], [[-sys.float_info.max, 0.0]]

    with pytest.raises(td.RowwiseError, match="Non-finite distance result") as caught:
        td.rowwise(
            first,
            second,
            dtw_metric,
            parallel=parallel,
            chunk_size=2,
            show_progress=True,
        )

    assert_row_error(caught.value, 5, "pair", "non_finite_result")
    assert caught.value.__cause__ is None
    captured = capfd.readouterr()
    assert captured.out == ""
    assert "[progress] done:" not in captured.err


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("chunk_size", [None, 1, 2])
def test_valid_chunk_size_preserves_ragged_results(
    dtw_metric, ragged_pairs, parallel, chunk_size
):
    out = td.rowwise(
        *ragged_pairs, dtw_metric, parallel=parallel, chunk_size=chunk_size
    )
    np.testing.assert_array_equal(out, [0.0, 6.0, 7.0])


@pytest.mark.parametrize("parallel", [False, True])
def test_chunk_size_above_row_count_matches_exact_size(
    dtw_metric, ragged_pairs, parallel
):
    exact = td.rowwise(*ragged_pairs, dtw_metric, parallel=parallel, chunk_size=3)
    bigger = td.rowwise(*ragged_pairs, dtw_metric, parallel=parallel, chunk_size=100)
    np.testing.assert_array_equal(bigger, exact)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    ("chunk_size", "error_type"),
    [
        pytest.param(0, td.TrajDistError, id="zero"),
        pytest.param(-1, td.TrajDistError, id="negative"),
        pytest.param(2 * sys.maxsize + 2, td.TrajDistError, id="usize-overflow"),
        pytest.param(True, TypeError, id="true"),
        pytest.param(False, TypeError, id="false"),
        pytest.param(1.5, TypeError, id="float"),
        pytest.param("2", TypeError, id="string"),
        pytest.param(object(), TypeError, id="object"),
    ],
)
def test_invalid_chunk_size_rejected_before_either_collection_is_touched(
    dtw_metric, parallel, chunk_size, error_type
):
    class UnreadableCollection:
        iterations = 0

        def __iter__(self):
            self.iterations += 1
            raise AssertionError("invalid chunk_size must be rejected before iteration")

    first, second = UnreadableCollection(), UnreadableCollection()
    with pytest.raises(error_type, match="chunk_size") as caught:
        td.rowwise(first, second, dtw_metric, parallel=parallel, chunk_size=chunk_size)

    if error_type is td.TrajDistError:
        assert_plain_error(caught.value)
    else:
        assert type(caught.value) is TypeError
    assert first.iterations == second.iterations == 0


@pytest.mark.parametrize("parallel", [False, True])
def test_show_progress_does_not_change_result_and_uses_stderr(
    dtw_metric, ragged_pairs, parallel, capfd
):
    expected = td.rowwise(
        *ragged_pairs, dtw_metric, parallel=parallel, show_progress=False
    )
    assert capfd.readouterr() == ("", "")

    actual = td.rowwise(
        *ragged_pairs, dtw_metric, parallel=parallel, show_progress=True
    )

    np.testing.assert_array_equal(actual, expected)
    captured = capfd.readouterr()
    assert captured.out == ""
    assert "[progress] done: 3/3" in captured.err
