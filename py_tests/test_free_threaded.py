"""Free-threaded concurrency audit for the Python bindings.

Why this file exists
--------------------

``src/lib.rs`` declares ``#[pymodule(gil_used = false)]``, so a free-threaded
interpreter keeps the GIL switched off after importing us, and ``pyproject.toml``
builds the ``cp*t`` wheels that claim it. That declaration is a promise about every
function in the module, not just the batch paths that release the GIL, so this file
covers the places a data race could actually live:

* the two ``#[pyclass]`` types (``DpResult``, ``Metric``) - the only Rust data a
  free-threaded interpreter would share between threads without a lock;
* per-call numpy buffers handed out by ``DpResult.matrix``;
* the progress handle behind ``show_progress=True``, the one Rust object the batch
  path shares across Rayon workers;
* the zero-copy input path, where the bindings read a caller's array in place.

Not covered here, because it cannot be from a wheel that enables ``parallel``: the
once-per-process "parallel feature is disabled" warning. Its flag is an ``AtomicBool``
and nothing else, and ``cargo test`` covers the code path by compiling it.

The last one is a hazard rather than a bug, and it is documented in
``mk_docs/docs/known_limitations.md`` ("Free-threaded Python"): a call holds a
pointer into your buffer, so mutating that buffer from another thread mid-call
changes the number. Copy the input if it may move.

Gating
------

Two independent facts decide what runs:

* ``Py_GIL_DISABLED`` - is this a free-threaded *build*?
* ``sys._is_gil_enabled()`` - is the GIL still off *after* importing our
  extension? With the declaration in place it is, and
  ``TestGilContract.test_default_policy_keeps_the_gil_off_on_import`` pins that.

So on a GIL build - any interpreter without the ``t`` suffix - only the
deterministic tests run: they check that concurrent results equal sequential ones,
which costs about a second and is meaningful under the GIL too. The tests that need
calls to overlap are skipped with a reason that names the command able to run them.

Running everything
------------------

The whole file runs on any free-threaded interpreter. CI does it in the
``Test free-threaded Python`` job, which installs only ``pytest`` and ``numpy`` and so has to
collect without ``conftest.py`` (that file imports polars at module level, and polars has no
free-threaded wheel). The same command by hand::

    uv venv --python 3.14t /tmp/v314t
    VIRTUAL_ENV=/tmp/v314t uv pip install -e . pytest numpy
    /tmp/v314t/bin/python -m pytest py_tests/test_free_threaded.py --noconftest

The rest of ``py_tests/`` runs there too, once polars is compiled from its sdist. The
wheel matrix does not pay for that build: an override in ``pyproject.toml`` gives the
free-threaded wheels this file alone, with no extras and ``pytest`` as their only test
dependency, and deselects the ``timing``-marked test below.

``PYTHON_GIL=0`` reaches the same code on a wheel built before the declaration, which
is how the measurements in ``mk_docs/docs/known_limitations.md`` were taken. It is not
the same contract: the override is the user carrying the risk for every module they
load, while ``gil_used = false`` is us carrying it for ours.

Exercise the parallel-only tests without a GIL-free interpreter, to check the
test bodies rather than the runtime (overlap is not proven this way)::

    TRAJ_DIST_FT_FORCE=1 python -m pytest py_tests/test_free_threaded.py

Thread *scaling*, as opposed to thread safety, is a measurement rather than a
test, so it lives in ``scripts/benchmark/free_threaded_scaling.py``.
"""

import concurrent.futures
import os
import pickle
import subprocess
import sys
import sysconfig
import threading
import time
import weakref

import numpy as np
import pytest
import traj_dist_rs
from traj_dist_rs import _lib

FREE_THREADED_BUILD = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))

#: A free-threaded build whose GIL got switched back on behaves like a GIL build: the
#: calls are serialised, so overlap cannot be measured. With ``gil_used = false`` this
#: needs someone to ask for it (``PYTHON_GIL=1``), or the declaration to go missing -
#: which ``TestGilContract`` turns into a failing test instead of a slower wheel.
GIL_ACTIVE = not FREE_THREADED_BUILD or bool(sys._is_gil_enabled())

#: Set to re-run the overlap tests where they cannot overlap. Useful for checking
#: that the test bodies are correct on an interpreter that cannot yet run them
#: for real; it proves nothing about thread-safety.
FORCE = os.environ.get("TRAJ_DIST_FT_FORCE") == "1"

needs_overlap = pytest.mark.skipif(
    GIL_ACTIVE and not FORCE,
    reason=(
        "calls are serialised by the GIL, so overlapping them proves nothing; "
        "run on a free-threaded interpreter (see this module's docstring), or "
        "set TRAJ_DIST_FT_FORCE=1 to check the test bodies only"
    ),
)

needs_free_threaded_build = pytest.mark.skipif(
    not FREE_THREADED_BUILD, reason="needs a Py_GIL_DISABLED=1 interpreter"
)


#: The one test that measures a wall clock needs as many CPUs as it has workers. A
#: wheel-build container does not promise any, and below that floor it would be timing
#: the scheduler rather than the extension, so it stands down instead of failing.
#: ``os.process_cpu_count`` would be the natural call but it is 3.13+, and this suite
#: still runs on 3.10; ``sched_getaffinity`` covers the container case on Linux, where
#: ``os.cpu_count`` reports the host's cores rather than this process's share.
def _usable_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # macOS, Windows, or a refusal to answer
        return os.cpu_count() or 1


needs_four_cpus = pytest.mark.skipif(
    _usable_cpus() < 4,
    reason=f"timing 4 workers against 1 needs 4 CPUs, this host exposes {_usable_cpus()}",
)

WORKERS = 8


def make_traj(seed: int, n: int, *, high_latitude: bool = False) -> np.ndarray:
    """A deterministic trajectory, so every run of this file sees the same numbers.

    Coordinates are ``[lon, lat]``. ``high_latitude`` pushes both latitudes past
    80 degrees, the region where the Haversine argument in the spherical kernel
    used to round above 1 and yield NaN before the rc.7 clamp.
    """
    rng = np.random.default_rng(seed)
    lon = rng.uniform(-180.0, 180.0, size=n)
    if high_latitude:
        base = rng.choice([-1.0, 1.0])
        lat = np.clip(base * rng.uniform(80.0, 90.0, size=n), -90.0, 90.0)
    else:
        lat = rng.uniform(-90.0, 90.0, size=n)
    return np.column_stack([lon, lat])


def make_local_traj(seed: int, n: int = 30) -> np.ndarray:
    """A compact trajectory around New York City (for lattice/grid measures).

    The world-spanning ``make_traj`` paths are a poor fit for SOWD: rasterizing
    a trans-continental segment at precision 5 yields tens of thousands of
    cells, and the symmetrized one-way distance is quadratic in the cell count.
    """
    rng = np.random.default_rng(seed)
    lon = -74.0 + rng.uniform(-0.05, 0.05, size=n)
    lat = 40.7 + rng.uniform(-0.04, 0.04, size=n)
    return np.column_stack([lon, lat])


def _best_of(rounds, fn):
    """Best wall-clock time over `rounds`, in seconds."""
    best = float("inf")
    for _ in range(rounds):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


@pytest.fixture(scope="module")
def trajectories():
    return [make_traj(1000 + i, 40 + i) for i in range(12)]


# ---------------------------------------------------------------------------
# Runs everywhere: the answer must not depend on how calls are interleaved.
# ---------------------------------------------------------------------------

#: name -> callable(pair of trajectories) with explicit geometry where required.
SINGLE_PAIR_ALGORITHMS = [
    ("sspd", lambda a, b: traj_dist_rs.sspd(a, b, distance_type="euclidean")),
    ("sspd_spherical", lambda a, b: traj_dist_rs.sspd(a, b, distance_type="spherical")),
    ("hausdorff", lambda a, b: traj_dist_rs.hausdorff(a, b, distance_type="euclidean")),
    (
        "hausdorff_spherical",
        lambda a, b: traj_dist_rs.hausdorff(a, b, distance_type="spherical"),
    ),
    ("dtw", lambda a, b: traj_dist_rs.dtw(a, b, distance_type="euclidean").distance),
    (
        "discrete_frechet",
        lambda a, b: (
            traj_dist_rs.discrete_frechet(a, b, distance_type="euclidean").distance
        ),
    ),
    (
        "discret_frechet_spherical",
        lambda a, b: (
            traj_dist_rs.discrete_frechet(a, b, distance_type="spherical").distance
        ),
    ),
    ("frechet", lambda a, b: traj_dist_rs.frechet(a, b)),
    (
        "lcss",
        lambda a, b: (
            traj_dist_rs.lcss(a, b, distance_type="euclidean", eps=5.0).distance
        ),
    ),
    (
        "edr",
        lambda a, b: (
            traj_dist_rs.edr(a, b, distance_type="euclidean", eps=5.0).distance
        ),
    ),
    (
        "erp",
        lambda a, b: (
            traj_dist_rs.erp(a, b, distance_type="euclidean", g=[0.0, 0.0]).distance
        ),
    ),
    (
        "erp_compat_traj_dist",
        lambda a, b: (
            traj_dist_rs.erp_compat_traj_dist(
                a, b, distance_type="euclidean", g=[0.0, 0.0]
            ).distance
        ),
    ),
    ("edwp", lambda a, b: traj_dist_rs.edwp(a, b, distance_type="euclidean").distance),
    (
        "edwp_spherical",
        lambda a, b: traj_dist_rs.edwp(a, b, distance_type="spherical").distance,
    ),
    (
        "frechet_decision",
        lambda a, b: traj_dist_rs.is_frechet_distance_at_most(a, b, 1.0),
    ),
]


class TestConcurrentResultsMatchSequential:
    """A thread pool must not change a single answer.

    Under the GIL these pass almost by construction, which is the point: they are
    the same assertions re-run where a race cannot hide behind the lock, once the
    GIL is off.
    """

    @pytest.mark.parametrize(
        "name,call",
        SINGLE_PAIR_ALGORITHMS,
        ids=[name for name, _ in SINGLE_PAIR_ALGORITHMS],
    )
    def test_same_answer_under_a_thread_pool(self, name, call, trajectories):
        pairs = [
            (trajectories[i], trajectories[j])
            for i in range(len(trajectories))
            for j in range(i + 1, len(trajectories))
        ]
        sequential = [call(a, b) for a, b in pairs]

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            overlapping = list(pool.map(lambda ab: call(*ab), pairs))

        assert overlapping == sequential, (
            f"{name}: concurrent calls returned something a sequential run never "
            f"returns for the same inputs"
        )

    def test_near_antipodal_high_latitude_pairs_agree(self):
        """The rc.7 Haversine clamp is pure arithmetic, so it must be race-free.

        This is the one numerical corner in the spherical kernel where a last-bit
        difference is amplified the most: ``1 - a`` is smallest exactly when the
        argument rounds toward 1.
        """
        pairs = [
            (
                make_traj(4000 + k, 30, high_latitude=True),
                make_traj(5000 + k, 34, high_latitude=True),
            )
            for k in range(10)
        ]
        call = lambda a, b: traj_dist_rs.sspd(a, b, distance_type="spherical")  # noqa: E731
        sequential = [call(a, b) for a, b in pairs]
        assert all(np.isfinite(d) for d in sequential), sequential

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            overlapping = list(pool.map(lambda ab: call(*ab), pairs))

        assert overlapping == sequential

    def test_identical_inputs_stay_exactly_zero(self, trajectories):
        """The endpoint guard must not wobble once calls overlap.

        Exact ``0.0`` for an identical pair is a documented rc.7 contract; a
        shared scratch buffer or a torn read would surface here as a non-zero
        residual.
        """
        algos = [
            ("sspd", lambda t: traj_dist_rs.sspd(t, t, distance_type="euclidean")),
            (
                "sspd_spherical",
                lambda t: traj_dist_rs.sspd(t, t, distance_type="spherical"),
            ),
            (
                "hausdorff",
                lambda t: traj_dist_rs.hausdorff(t, t, distance_type="euclidean"),
            ),
            (
                "dtw",
                lambda t: traj_dist_rs.dtw(t, t, distance_type="euclidean").distance,
            ),
            (
                "discrete_frechet",
                lambda t: (
                    traj_dist_rs.discrete_frechet(
                        t, t, distance_type="euclidean"
                    ).distance
                ),
            ),
            (
                "discret_frechet_spherical",
                lambda t: (
                    traj_dist_rs.discrete_frechet(
                        t, t, distance_type="spherical"
                    ).distance
                ),
            ),
            (
                "lcss",
                lambda t: (
                    traj_dist_rs.lcss(t, t, distance_type="euclidean", eps=5.0).distance
                ),
            ),
            (
                "edr",
                lambda t: (
                    traj_dist_rs.edr(t, t, distance_type="euclidean", eps=5.0).distance
                ),
            ),
            (
                "edwp",
                lambda t: traj_dist_rs.edwp(t, t, distance_type="euclidean").distance,
            ),
            (
                "edwp_spherical",
                lambda t: traj_dist_rs.edwp(t, t, distance_type="spherical").distance,
            ),
        ]
        jobs = [(name, fn, t) for name, fn in algos for t in trajectories]

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            results = list(pool.map(lambda job: (job[0], job[1](job[2])), jobs))

        offenders = [(name, value) for name, value in results if value != 0.0]
        assert not offenders, f"an identical pair stopped being exactly 0: {offenders}"

    def test_batch_pdist_is_reproducible_across_threads(self, trajectories):
        """Many batch calls in flight, sharing one Metric and one global Rayon pool."""
        metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")
        reference = traj_dist_rs.pdist(trajectories, metric=metric, parallel=False)
        flags = [parallel for parallel in (False, True)] * 6

        def call(parallel):
            return traj_dist_rs.pdist(trajectories, metric=metric, parallel=parallel)

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            got = list(pool.map(call, flags))

        for i, (parallel, array) in enumerate(zip(flags, got)):
            np.testing.assert_array_equal(
                array,
                reference,
                err_msg=f"batch call {i} (parallel={parallel}) left the sequential reference",
            )

    def test_sowd_concordant_under_thread_pool(self):
        """SOWD single-pair, Metric.sowd cdist and identical inputs.

        Uses compact local trajectories: SOWD builds a geohash lattice per pair
        (single) or one shared lattice per batch (Metric.sowd), and the two
        entry points are allowed to score the same pair differently, so the
        single-pair and batch results are compared against their own sequential
        references rather than against each other.
        """
        local = [make_local_traj(1000 + i) for i in range(8)]
        pairs = [
            (local[i], local[j])
            for i in range(len(local))
            for j in range(i + 1, len(local))
        ]
        metric = traj_dist_rs.Metric.sowd(precision=6)
        reference = traj_dist_rs.pdist(local, metric=metric, parallel=False)

        def call(ab):
            a, b = ab
            return (
                traj_dist_rs.sowd(a, b, precision=6),
                float(traj_dist_rs.cdist([a], [b], metric=metric)[0, 0]),
            )

        sequential = [call(p) for p in pairs]
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            overlapping = list(pool.map(call, pairs))

        assert overlapping == sequential
        assert traj_dist_rs.sowd(local[0], local[0], precision=6) == 0.0
        for parallel in (False, True) * 4:
            got = traj_dist_rs.pdist(local, metric=metric, parallel=parallel)
            np.testing.assert_array_equal(got, reference)

    def test_caller_buffers_come_back_untouched(self, trajectories):
        """Overlapping calls may read a caller's array, never write it.

        NumPy inputs that are C-order and ``float64`` are read in place: the
        bindings keep a pointer into the caller's buffer for the duration of the
        call (``TrajectoryRef``), which is what makes the zero-copy path fast and
        also what makes it the one place a stray write would land on user memory.
        Under a GIL build this is not a free win either - ``pdist`` and ``cdist``
        release the GIL to run Rayon, so other Python threads really do run while
        the pointer is live.

        The flip side belongs to the caller and is documented rather than tested
        here: mutating an input from another thread mid-call changes the number
        being computed. Copy the array if it might move.
        """
        snapshots = [array.copy() for array in trajectories]
        metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")

        def call(_):
            traj_dist_rs.pdist(trajectories, metric=metric, parallel=True)
            traj_dist_rs.cdist(
                trajectories[:4], trajectories[4:], metric=metric, parallel=True
            )
            traj_dist_rs.dtw(
                trajectories[0], trajectories[1], distance_type="euclidean"
            )
            return traj_dist_rs.sspd(
                trajectories[2], trajectories[3], distance_type="euclidean"
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(call, range(50)))

        for index, (array, snapshot) in enumerate(zip(trajectories, snapshots)):
            np.testing.assert_array_equal(
                array,
                snapshot,
                err_msg=f"trajectory {index} changed while calls were reading it",
            )


class TestRowwise:
    def test_error_metadata_is_read_only_and_preserves_conversion_cause(self):
        metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")
        trajectory = [[0.0, 0.0]]
        with pytest.raises(traj_dist_rs.RowwiseError) as caught:
            traj_dist_rs.rowwise([trajectory, []], [trajectory, trajectory], metric)

        error = caught.value
        assert type(error) is traj_dist_rs.RowwiseError
        assert traj_dist_rs.RowwiseError.__bases__ == (traj_dist_rs.TrajDistError,)
        assert isinstance(error, ValueError)
        assert error.__cause__ is None
        for name, value in (
            ("row", 1),
            ("side", "first"),
            ("category", "invalid_trajectory"),
        ):
            assert getattr(error, name) == value
            with pytest.raises(AttributeError):
                setattr(error, name, None)
            with pytest.raises(AttributeError):
                delattr(error, name)
            assert getattr(error, name) == value

        cause = RuntimeError("coordinate conversion failed")

        class BadFloat:
            def __float__(self):
                raise cause

        with pytest.raises(traj_dist_rs.RowwiseError) as caught:
            traj_dist_rs.rowwise(
                [trajectory, trajectory], [trajectory, [[BadFloat(), 0.0]]], metric
            )
        error = caught.value
        assert (error.row, error.side, error.category) == (1, "second", "conversion")
        assert error.__cause__ is cause

    @pytest.mark.parametrize("parallel", [False, True])
    def test_aliased_rows_are_read_only_and_the_owner_is_released(self, parallel):
        owner = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0]],
                [[0.0, 3.0], [1.0, 3.0]],
                [[0.0, 7.0], [1.0, 7.0]],
            ]
        )
        first = owner.view()
        second = [first[1], first[2], first[2]]
        snapshot = owner.copy()
        owner_ref = weakref.ref(owner)
        metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")

        got = traj_dist_rs.rowwise(
            first, second, metric, parallel=parallel, chunk_size=1
        )
        np.testing.assert_array_equal(got, [6.0, 8.0, 0.0])
        np.testing.assert_array_equal(owner, snapshot)

        # A leaked covering guard would retain its strong reference to the owner.
        # The Rust arena tests additionally check the rust-numpy write-borrow registry.
        del first, second, owner
        assert owner_ref() is None

    def test_list_coordinates_are_copied_before_converting_the_next_row(self):
        metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")
        first_row = [[0.0, 0.0]]
        target = [[3.0, 0.0]]

        class MutatePreviousRow:
            def __float__(self):
                first_row[0][0] = 3.0
                return 1.0

        got = traj_dist_rs.rowwise(
            [first_row, [[MutatePreviousRow(), 0.0]]], [target, target], metric
        )
        # The second conversion really changed the first list.
        assert first_row == target
        np.testing.assert_array_equal(got, [3.0, 2.0])

    @needs_overlap
    @pytest.mark.parametrize(
        "sowd_scope",
        [None, "shared", "per_pair"],
        ids=["dtw", "sowd_shared", "sowd_per_pair"],
    )
    def test_shared_metric_and_inputs_match_sequential_bits(self, sowd_scope):
        if sowd_scope is None:
            metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")
            data = np.stack([make_traj(i, 96) for i in range(16)])
        else:
            metric = traj_dist_rs.Metric.sowd(precision=6, lattice_scope=sowd_scope)
            data = np.stack([make_local_traj(i) for i in range(16)])
        snapshot = data.copy()
        arrays = list(data)
        lists = data.tolist()
        first = arrays + lists
        second = lists[::-1] + arrays[::-1]
        reference = traj_dist_rs.rowwise(first, second, metric, parallel=False)
        # Start one call per worker together without measuring their runtime.
        ready = threading.Barrier(WORKERS, timeout=30)

        def call(parallel):
            ready.wait()
            return traj_dist_rs.rowwise(
                first, second, metric, parallel=parallel, chunk_size=2
            )

        flags = [False, True] * (WORKERS // 2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for parallel, got in zip(flags, pool.map(call, flags)):
                np.testing.assert_array_equal(
                    got.view(np.uint64),
                    reference.view(np.uint64),
                    err_msg=f"parallel={parallel}",
                )
        np.testing.assert_array_equal(data, snapshot)
        assert lists == snapshot.tolist()


# ---------------------------------------------------------------------------
# Shared pyclass objects: the surfaces a free-threaded interpreter hands to
# several threads at once with no GIL to serialise the access.
# ---------------------------------------------------------------------------


class TestSharedPyclassObjects:
    @needs_overlap
    def test_dp_result_fields_survive_concurrent_reads(self):
        """``DpResult`` is read-only, but concurrent reads still have to agree."""
        a, b = make_traj(11, 60), make_traj(12, 64)
        result = traj_dist_rs.dtw(a, b, distance_type="euclidean", use_full_matrix=True)
        expected_distance = result.distance
        expected_matrix = result.matrix.copy()

        def read(_):
            return result.distance, result.matrix, repr(result)

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            out = list(pool.map(read, range(200)))

        for distance, matrix, text in out:
            assert distance == expected_distance
            assert text.startswith("DpResult(distance=")
            np.testing.assert_array_equal(matrix, expected_matrix)

    @needs_overlap
    def test_matrix_getter_hands_out_copies_not_aliases(self):
        """Every read clones, so one thread cannot write into another's array.

        If this ever starts returning the same buffer, that is a data race
        waiting for a user who mutates the array they were handed.
        """
        a, b = make_traj(13, 60), make_traj(14, 64)
        result = traj_dist_rs.dtw(a, b, distance_type="euclidean", use_full_matrix=True)
        first = result.matrix
        second = result.matrix
        assert first is not second

        first[:] = -12345.0
        assert (second != -12345.0).all()
        assert (result.matrix != -12345.0).all()

    @needs_overlap
    def test_one_metric_serves_many_threads(self, trajectories):
        """``Metric`` is frozen at construction and only read afterwards.

        Each metric is shared by 10 concurrent batch calls, half of them
        multi-threaded inside Rust, which is the shape a user's code takes.
        """
        metrics = [
            traj_dist_rs.Metric.sspd(distance_type="euclidean"),
            traj_dist_rs.Metric.dtw(distance_type="spherical"),
            traj_dist_rs.Metric.hausdorff(distance_type="euclidean"),
            traj_dist_rs.Metric.lcss(eps=5.0, distance_type="euclidean"),
            traj_dist_rs.Metric.edr(eps=5.0, distance_type="euclidean"),
            traj_dist_rs.Metric.erp(g=[0.0, 0.0], distance_type="euclidean"),
            traj_dist_rs.Metric.edwp(distance_type="euclidean"),
            traj_dist_rs.Metric.discrete_frechet(distance_type="spherical"),
            traj_dist_rs.Metric.edwp(distance_type="spherical"),
            traj_dist_rs.Metric.frechet(),
        ]
        expected = {
            index: traj_dist_rs.pdist(trajectories, metric=metric, parallel=False)
            for index, metric in enumerate(metrics)
        }
        jobs = [
            (index, metric, parallel)
            for index, metric in enumerate(metrics)
            for parallel in (True, False) * 5
        ]

        def call(job):
            index, metric, parallel = job
            return index, traj_dist_rs.pdist(
                trajectories, metric=metric, parallel=parallel
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            out = list(pool.map(call, jobs))

        for index, array in out:
            np.testing.assert_array_equal(
                array,
                expected[index],
                err_msg=f"metric {index} served a different answer from a thread",
            )

    @needs_overlap
    def test_pickle_round_trip_under_concurrency(self):
        """``__reduce__`` and the bincode decoder running on many threads at once."""
        a, b = make_traj(15, 60), make_traj(16, 64)
        payloads = [
            pickle.dumps(
                traj_dist_rs.dtw(a, b, distance_type="euclidean", use_full_matrix=True)
            )
            for _ in range(200)
        ]

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            restored = list(pool.map(pickle.loads, payloads))

        assert all(r.distance == restored[0].distance for r in restored)
        assert all(np.array_equal(r.matrix, restored[0].matrix) for r in restored)

    @needs_overlap
    def test_trailing_pickle_bytes_still_rejected_from_threads(self):
        """The rc.7 decode hardening must not go racy when decode is concurrent.

        Trailing bytes after the encoded value are the rc.7 contract
        (``__dp_result_from_pickle`` rejects them with ``RuntimeError``); the same
        payload decoded 100 times in parallel must be rejected every time.
        """
        a, b = make_traj(17, 60), make_traj(18, 64)
        handler, args, _ = traj_dist_rs.dtw(
            a, b, distance_type="euclidean"
        ).__reduce__()
        # getattr, not `handler.__name`: the decoder's dunder name is private-name
        # mangled inside a class body, so the attribute would not be found.
        decode_pickle = getattr(_lib, "__dp_result_from_pickle")
        hostile = args[0] + b"\x00"

        def decode(payload):
            try:
                decode_pickle(payload)
            except RuntimeError:
                return "rejected"
            except Exception as exc:  # pragma: no cover - would be a contract break
                return f"wrong-error:{type(exc).__name__}"
            return "accepted"

        payloads = [hostile] * 50 + [args[0]] * 50
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            outcomes = list(pool.map(decode, payloads))

        assert outcomes[:50] == ["rejected"] * 50, outcomes[:50]
        assert outcomes[50:] == ["accepted"] * 50, outcomes[50:]

    @needs_overlap
    def test_one_dp_result_can_be_shared_and_garbage_collected(self):
        """Threads that only read one result, then drop it on their own thread.

        pyo3 requires ``Send`` because the interpreter may drop a pyclass on a
        thread other than the one that created it; this exercises that path with
        matrices attached rather than asserting the marker trait.
        """
        a, b = make_traj(19, 80), make_traj(20, 90)

        def build_and_read(_):
            result = traj_dist_rs.dtw(
                a, b, distance_type="euclidean", use_full_matrix=True
            )
            return result.distance, float(np.asarray(result.matrix).sum())

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            out = list(pool.map(build_and_read, range(100)))

        assert len({distance for distance, _ in out}) == 1
        assert len({total for _, total in out}) == 1


# ---------------------------------------------------------------------------
# Batch paths with side effects: the progress handle, which is the only Rust object
# the batch path shares across worker threads.
# ---------------------------------------------------------------------------


class TestProgressAndWarningPaths:
    @needs_overlap
    def test_rowwise_parallel_progress_matches_without_and_only_uses_stderr(
        self, trajectories, capfd
    ):
        metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")
        second = trajectories[::-1]
        reference = traj_dist_rs.rowwise(
            trajectories, second, metric, parallel=True, chunk_size=2
        )
        assert capfd.readouterr() == ("", "")

        def call(_):
            return traj_dist_rs.rowwise(
                trajectories,
                second,
                metric,
                parallel=True,
                show_progress=True,
                chunk_size=2,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for got in pool.map(call, range(4)):
                np.testing.assert_array_equal(
                    got.view(np.uint64), reference.view(np.uint64)
                )

        captured = capfd.readouterr()
        assert captured.out == ""
        n = len(trajectories)
        assert captured.err.splitlines().count(f"[progress] done: {n}/{n}") == 4

    @needs_overlap
    def test_pdist_with_progress_matches_without(self, trajectories, capfd):
        """``show_progress=True`` with ``parallel=True`` is the one place a Rust
        object is shared across rayon workers: ``SyncProgressRef``, which derives
        ``Sync`` rather than asserting it."""
        metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")
        reference = traj_dist_rs.pdist(trajectories, metric=metric, parallel=True)

        def call(parallel):
            return traj_dist_rs.pdist(
                trajectories, metric=metric, parallel=parallel, show_progress=True
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            out = list(pool.map(call, [True, False] * 12))

        for array in out:
            np.testing.assert_array_equal(array, reference)
        # The progress bar goes to stderr; stdout must stay untouched.
        assert capfd.readouterr().out == ""

    @needs_overlap
    def test_cdist_with_progress_matches_without(self, trajectories):
        """cdist drives its progress bar per row instead of per pair."""
        metric = traj_dist_rs.Metric.hausdorff(distance_type="euclidean")
        reference = traj_dist_rs.cdist(trajectories, trajectories, metric=metric)

        def call(parallel):
            return traj_dist_rs.cdist(
                trajectories,
                trajectories,
                metric=metric,
                parallel=parallel,
                show_progress=True,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            out = list(pool.map(call, [True, False] * 12))

        for array in out:
            np.testing.assert_array_equal(array, reference)


# ---------------------------------------------------------------------------
# Input validation under concurrency. The rc.7 pre-flight checks are per call,
# not per process, so they should hold regardless of interleaving.
# ---------------------------------------------------------------------------

REJECTIONS = [
    (
        "lcss_negative_eps",
        lambda: traj_dist_rs.lcss(
            [[0.0, 0.0]], [[1.0, 1.0]], distance_type="euclidean", eps=-1.0
        ),
    ),
    (
        "edr_nan_eps",
        lambda: traj_dist_rs.edr(
            [[0.0, 0.0]], [[1.0, 1.0]], distance_type="euclidean", eps=float("nan")
        ),
    ),
    (
        "frechet_nan_threshold",
        lambda: traj_dist_rs.is_frechet_distance_at_most(
            [[0.0, 0.0]], [[1.0, 1.0]], float("nan")
        ),
    ),
    (
        "metric_erp_short_g",
        lambda: traj_dist_rs.Metric.erp(g=[0.0], distance_type="euclidean"),
    ),
    (
        "metric_erp_nan_g",
        lambda: traj_dist_rs.Metric.erp(
            g=[float("nan"), 0.0], distance_type="euclidean"
        ),
    ),
]


def _outcome(call):
    try:
        call()
    except traj_dist_rs.TrajDistError:
        return "TrajDistError"
    except Exception as exc:  # pragma: no cover - would be a contract break
        return f"other:{type(exc).__name__}"
    return "no-error"


@pytest.mark.parametrize("name,call", REJECTIONS, ids=[name for name, _ in REJECTIONS])
def test_rejections_are_typed_under_a_thread_pool(name, call):
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        outcomes = list(pool.map(lambda _: _outcome(call), range(24)))

    assert outcomes == ["TrajDistError"] * 24, (
        f"{name} stopped rejecting cleanly: {outcomes}"
    )


# ---------------------------------------------------------------------------
# The GIL itself.
# ---------------------------------------------------------------------------


class TestGilContract:
    """What the default interpreter policy does with our extension.

    These probes deliberately strip ``PYTHON_GIL`` from the child environment: a
    user who runs with ``PYTHON_GIL=0`` has taken the "at your own risk" path
    CPython offers, and that must not change what these tests report. They ask
    one question - what happens by default - and answer it in a fresh process.
    """

    @staticmethod
    def _probe(code: str) -> str:
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd="/",
            env=env,
        )
        assert proc.returncode == 0, f"{code}: {proc.stderr}"
        return proc.stdout.strip()

    @needs_free_threaded_build
    def test_default_policy_keeps_the_gil_off_on_import(self):
        """The contract ``gil_used = false`` buys, asserted rather than remembered.

        A ``cp*t`` wheel is only worth shipping if importing it leaves the GIL off
        under the default policy. If this test starts failing, the declaration has
        gone missing or been overridden, and the honest fix is to put ``cp*t-*``
        back in ``[tool.cibuildwheel] skip`` rather than to weaken the assertion:
        a wheel that switches the GIL back on is worse than no wheel at all.
        """
        probe = "import sys; print(sys._is_gil_enabled())"
        seen = {
            label: self._probe(f"{prefix}{probe}")
            for label, prefix in (
                ("never imported", ""),
                ("extension first", "import traj_dist_rs; "),
                ("numpy first", "import numpy, traj_dist_rs; "),
            )
        }
        assert seen["never imported"] == "False", (
            "a free-threaded interpreter must start with the GIL off, or the probe "
            f"process was not free-threaded at all: {seen}"
        )
        assert seen["extension first"] == "False", (
            "importing the extension must leave the default policy alone; if this is "
            "True, the module is back to advertising Py_MOD_GIL_USED and the cp*t "
            f"wheels promise a concurrency they do not deliver: {seen}"
        )
        assert seen["numpy first"] == "False", (
            f"the outcome must not depend on what was imported first: {seen}"
        )

    @needs_free_threaded_build
    def test_import_is_silent_and_still_works(self):
        """The absence of the warning, captured rather than assumed.

        A module that advertises ``Py_MOD_GIL_NOT_USED`` imports quietly; one that
        does not makes CPython print a RuntimeWarning naming the module and switches
        the GIL on. Pinning the silence means the day it comes back is a deliberate
        edit here rather than a silent change in what users experience.
        """
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        proc = subprocess.run(
            [
                sys.executable,
                "-W",
                "always",
                "-c",
                "import traj_dist_rs; print(traj_dist_rs.__file__)",
            ],
            capture_output=True,
            text=True,
            cwd="/",
            env=env,
        )
        assert proc.returncode == 0, proc.stderr
        assert "global interpreter lock" not in proc.stderr.lower(), proc.stderr
        assert "traj_dist_rs" in proc.stdout

    @pytest.mark.skipif(GIL_ACTIVE, reason="needs an interpreter that stays GIL-free")
    @pytest.mark.timing
    @needs_four_cpus
    def test_distances_actually_run_in_parallel(self):
        """Proof that a GIL-free build buys something, not just a clean import.

        The single-pair functions never release the GIL (only the batch paths
        detach), so a GIL-free interpreter has to overlap them at the call
        boundary. Measured on a 20-core machine with the shipped declaration, this
        shape reaches 3.24x (2.53x-3.78x) on 4 workers and 3.98x (2.94x-4.99x) on 8;
        the full curve, with a pure-Python control, is
        ``scripts/benchmark/free_threaded_scaling.py``. The bar below is a regression
        guard for the shipped ``cp*t`` wheels: under 2x on 4 workers, those wheels are
        promising a concurrency they no longer deliver.

        It carries ``@pytest.mark.timing`` because that bar belongs to the host as much
        as to this library. Pinned to 4 CPUs under a best-performance CPU profile, this
        workload reaches 3.2x - 3.7x on an idle host and 1.30x - 1.52x with six
        CPU-bound processes sharing the same four CPUs - the condition a CI runner is
        in. The wheel matrix's test command deselects the marker; the
        ``Test free-threaded Python`` CI job keeps it.
        """

        a, b = make_traj(21, 400), make_traj(22, 400)

        def workload():
            total = 0.0
            for _ in range(120):
                total += traj_dist_rs.dtw(a, b, distance_type="euclidean").distance
            return total

        def run(workers):
            # Same job count for every worker count: 4 jobs on 1 worker and 4 jobs
            # on 4 workers, so the wall clock differs only by how they overlap.
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                return _best_of(
                    5,
                    lambda: [
                        f.result() for f in [pool.submit(workload) for _ in range(4)]
                    ],
                )

        serial = run(1)
        parallel = run(4)
        speedup = serial / parallel
        assert speedup >= 2.0, (
            f"a GIL-free interpreter should overlap these calls: 4 workers only "
            f"reached {speedup:.2f}x over 1 worker ({serial:.3f}s vs {parallel:.3f}s)"
        )
