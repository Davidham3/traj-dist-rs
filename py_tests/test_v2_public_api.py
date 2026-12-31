"""Public Python 2.0 call and error contracts."""

import ast
import inspect
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import traj_dist_rs as td

T = [[0.0, 0.0], [1.0, 0.0]]
K = inspect.Parameter.KEYWORD_ONLY
P = inspect.Parameter.POSITIONAL_OR_KEYWORD
REQUIRED = inspect.Parameter.empty


def assert_signature(fn, positional, keyword_only=()):
    expected = [(name, P, default) for name, default in positional]
    expected.extend((name, K, default) for name, default in keyword_only)
    assert [
        (p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()
    ] == expected


@pytest.mark.parametrize(
    "name,args,config,dp",
    [
        ("sspd", (), (), False),
        ("hausdorff", (), (), False),
        ("dtw", (), (), True),
        ("discrete_frechet", (), (), True),
        ("edwp", (), (), True),
        ("lcss", (1.0,), (("eps", REQUIRED),), True),
        ("edr", (1.0,), (("eps", REQUIRED),), True),
        ("edr_compat_traj_dist", (1.0,), (("eps", REQUIRED),), True),
        ("erp", ([0.0, 0.0],), (("g", REQUIRED),), True),
        ("erp_compat_traj_dist", ([0.0, 0.0],), (("g", REQUIRED),), True),
    ],
)
def test_coordinate_model_must_be_keyword_only(name, args, config, dp):
    fn = getattr(td, name)
    factory = getattr(td.Metric, name)
    model = (("distance_type", REQUIRED),)
    output = (("use_full_matrix", False),) if dp else ()
    assert_signature(
        fn, (("t1", REQUIRED), ("t2", REQUIRED), *config), (*model, *output)
    )
    assert_signature(factory, config, model)
    for call, inputs in [(fn, (T, T, *args)), (factory, args)]:
        with pytest.raises(TypeError):
            call(*inputs)
        with pytest.raises(TypeError):
            call(*inputs, "euclidean")
        with pytest.raises(TypeError):
            call(*inputs, type_d="euclidean")
    for geometry in ("euclidean", "spherical"):
        result = fn(T, T, *args, distance_type=geometry)
        assert (result.distance if dp else result) == 0.0
        assert isinstance(factory(*args, distance_type=geometry), td.Metric)


def test_single_model_calls_have_no_selector():
    pair = (("t1", REQUIRED), ("t2", REQUIRED))
    assert_signature(td.frechet, pair)
    assert_signature(td.is_frechet_distance_at_most, (*pair, ("eps", REQUIRED)))
    assert_signature(td.sowd, (*pair, ("precision", 7)))
    assert_signature(td.Metric.frechet, ())
    assert_signature(td.Metric.sowd, (("precision", 7),), (("lattice_scope", "auto"),))
    for fn, args in (
        (td.frechet, (T, T)),
        (td.sowd, (T, T)),
        (td.Metric.frechet, ()),
        (td.Metric.sowd, ()),
    ):
        with pytest.raises(TypeError):
            fn(*args, distance_type="euclidean")


@pytest.mark.parametrize("name", ["pdist", "cdist"])
def test_batch_execution_options_are_keyword_only(name):
    fn = getattr(td, name)
    options = (("parallel", True), ("show_progress", False))
    if name == "pdist":
        names, inputs = ("trajectories", "metric"), ([T, T],)
    else:
        names, inputs = ("trajectories_a", "trajectories_b", "metric"), ([T], [T])
    assert_signature(fn, tuple((name, REQUIRED) for name in names), options)
    args = (*inputs, td.Metric.frechet())
    with pytest.raises(TypeError):
        fn(*args, False)
    with pytest.raises(TypeError):
        fn(*args, False, False)
    np.testing.assert_array_equal(
        fn(*args, parallel=False, show_progress=False), np.zeros((1,) * len(inputs))
    )


def test_error_class_is_public():
    assert td.TrajDistError is td._lib.TrajDistError
    assert td.TrajDistError.__name__ == "TrajDistError"
    assert issubclass(td.TrajDistError, ValueError)
    with pytest.raises(td.TrajDistError):
        td.frechet([[float("nan"), 0]], T)
    with pytest.raises(td.TrajDistError):
        td.dtw([[0, 1, 2]], T, distance_type="euclidean")
    with pytest.raises(td.TrajDistError):
        td.Metric.dtw(distance_type="cartesian")
    with pytest.raises(td.TrajDistError):
        td.Metric.lcss(-1, distance_type="euclidean")
    with pytest.raises(td.TrajDistError):
        td.pdist([T], td.Metric.frechet())
    with pytest.raises(td.TrajDistError):
        td.cdist([T], [[]], td.Metric.frechet(), parallel=False)
    with pytest.raises(TypeError):
        td.frechet(None, T)
    with pytest.raises(TypeError):
        td.frechet([["text", 0]], T)
    with pytest.raises(TypeError):
        td.Metric.dtw(distance_type=17)


@pytest.mark.parametrize("name", ["erp", "erp_compat_traj_dist"])
def test_coordinate_erp_requires_explicit_gap(name):
    for fn, args in [(getattr(td, name), (T, T)), (getattr(td.Metric, name), ())]:
        for gap in ((), (None,)):
            with pytest.raises(TypeError):
                fn(*args, *gap, distance_type="euclidean")
        with pytest.raises(td.TrajDistError):
            fn(*args, [0.0], distance_type="euclidean")


@pytest.mark.parametrize(
    "name",
    [
        "discret_frechet",
        "discret_frechet_with_matrix",
        "erp_standard",
        "erp_standard_with_matrix",
        "lcss_compat_traj_dist",
        "distance",
    ],
)
def test_old_names_are_not_aliases(name):
    assert not hasattr(td, name)
    assert not hasattr(td._lib, name)
    assert not hasattr(td.Metric, name)


@pytest.mark.parametrize(
    "name,args,expected",
    [
        ("dtw_with_matrix", (), 1.0),
        ("discrete_frechet_with_matrix", (), 1.0),
        ("lcss_with_matrix", (1.0,), 0.0),
        ("edr_with_matrix", (1.0,), 0.0),
        ("edr_compat_traj_dist_with_matrix", (1.0,), 1.0),
        ("erp_with_matrix", ([0.0], [1.0]), 1.0),
        ("erp_compat_traj_dist_with_matrix", ([0.0], [1.0]), 1.0),
    ],
)
def test_matrix_positional_contract(name, args, expected):
    fn = getattr(td, name)
    extra = (("eps", REQUIRED),) if len(args) == 1 else ()
    if len(args) == 2:
        extra = (("first_gap_distances", REQUIRED), ("second_gap_distances", REQUIRED))
        args = tuple(np.array(gap) for gap in args)
    assert_signature(
        fn, (("distance_matrix", REQUIRED), *extra, ("use_full_matrix", False))
    )
    result = fn(np.array([[1.0]]), *args, True)
    assert result.distance == expected
    assert result.matrix is not None


def test_matrix_validation_raises_typed_errors():
    for costs in (
        np.empty((0, 1)),
        np.array([[-1.0]]),
        np.asfortranarray(np.ones((2, 3))),
        np.ones((2, 4))[:, ::2],
    ):
        with pytest.raises(td.TrajDistError):
            td.dtw_with_matrix(costs)
    with pytest.raises(td.TrajDistError):
        td.erp_with_matrix(np.array([[1.0]]), np.array([0.0]), np.array([0.0, 0.0]))
    with pytest.raises(TypeError):
        td.dtw_with_matrix([["text"]])


def test_allocation_preflights_raise_typed_errors():
    big = np.zeros((30_000, 2))
    for fn, kwargs in ((td.dtw, {"use_full_matrix": True}), (td.hausdorff, {})):
        with pytest.raises(td.TrajDistError, match="above the"):
            fn(big, big, distance_type="euclidean", **kwargs)
    with pytest.raises(td.TrajDistError, match="cdist result"):
        td.cdist([T] * 24_000, [T] * 24_000, td.Metric.frechet())


@pytest.mark.parametrize("parallel", [False, True])
def test_batch_conversion_and_validation_follow_collection_order(parallel):
    metric = td.Metric.dtw(distance_type="euclidean")
    wrong_width = np.zeros((2, 3))
    nan = [[float("nan"), 0.0]]
    for fn, args, failure in (
        (td.pdist, ([[], wrong_width],), r"Collection \{ index: 0 \}.*Empty"),
        (
            td.pdist,
            ([T, nan, wrong_width],),
            r"Collection \{ index: 1 \}.*NonFiniteCoordinate",
        ),
        (td.cdist, ([[]], [wrong_width]), r"CdistFirst \{ index: 0 \}.*Empty"),
        (td.cdist, ([T], [T, [], wrong_width]), r"CdistSecond \{ index: 1 \}.*Empty"),
    ):
        with pytest.raises(td.TrajDistError, match=failure):
            fn(*args, metric, parallel=parallel)
    with pytest.raises(td.TrajDistError, match="shape"):
        td.pdist([wrong_width, []], metric, parallel=parallel)
    with pytest.raises(td.TrajDistError, match="at least 2"):
        td.pdist([wrong_width], metric, parallel=parallel)
    with pytest.raises(td.TrajDistError, match="cdist result"):
        td.cdist([wrong_width] * 24_000, [[]] * 24_000, metric, parallel=parallel)


@pytest.mark.parametrize("fn", [td.erp, td.erp_compat_traj_dist])
def test_spherical_gap_validation_precedes_trajectory_conversion(fn):
    with pytest.raises(td.TrajDistError, match="gap point.*91"):
        fn(np.zeros((2, 3)), T, [0.0, 91.0], distance_type="spherical")


def test_frechet_threshold_validation_precedes_trajectory_conversion():
    with pytest.raises(td.TrajDistError, match="eps.*NaN"):
        td.is_frechet_distance_at_most(np.zeros((2, 3)), T, float("nan"))


def test_xy_length_does_not_capture_user_value_error():
    failure = ValueError("raised by user float conversion")

    class UserFloat:
        def __float__(self):
            raise failure

    with pytest.raises(ValueError) as error:
        td.frechet([[UserFloat(), 0.0]], T)
    assert error.value is failure
    for invalid in ([[0.0]], [[0.0, 1.0, 2.0]]):
        with pytest.raises(td.TrajDistError, match="2"):
            td.frechet(invalid, T)


def test_batch_stub_accepts_iterables_and_runtime_accepts_generators():
    stub = ast.parse(Path(td._lib.__file__).with_name("_lib.pyi").read_text())
    functions = {
        node.name: node for node in stub.body if isinstance(node, ast.FunctionDef)
    }
    for name, inputs in (("pdist", [[T, T]]), ("cdist", [[T], [T]])):
        for arg in functions[name].args.args[: len(inputs)]:
            assert isinstance(arg.annotation, ast.Subscript)
            assert ast.unparse(arg.annotation.value) == "typing.Iterable"
        generators = [(row for row in rows) for rows in inputs]
        result = getattr(td, name)(*generators, td.Metric.frechet(), parallel=False)
        np.testing.assert_array_equal(result, np.zeros((1,) * len(inputs)))


def test_shared_base_row_iterators_match_in_serial_and_concurrent_calls():
    base = np.zeros((24, 2, 2))
    base[:, :, 0] = np.arange(len(base))[:, None]
    base[:, 1, 1] = 1.0
    base.setflags(write=False)
    expected = 2 * np.abs(np.arange(len(base))[:, None] - np.arange(len(base)))
    condensed = expected[np.triu_indices(len(base), k=1)]
    metric = td.Metric.dtw(distance_type="euclidean")

    def check(parallel):
        np.testing.assert_array_equal(
            td.pdist(iter(base), metric, parallel=parallel), condensed
        )
        np.testing.assert_array_equal(
            td.cdist(iter(base[::2]), iter(base[1::2]), metric, parallel=parallel),
            expected[::2, 1::2],
        )

    check(False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, [False, True] * 4))
