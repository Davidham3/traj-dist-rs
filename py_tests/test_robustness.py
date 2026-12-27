"""Robustness regression tests (pre-1.0 stability review).

Each test pins a hostile-input path that used to abort the interpreter
(SIGABRT / PanicException, both of which slip past ``except Exception``)
and must now surface a normal Python exception:

- ERP ``*_with_matrix`` gap arrays whose length mismatches the matrix
  shape used to index out of bounds (PanicException).
- Pickle payloads declaring absurdly large matrices used to abort inside
  the allocator; they must raise ``RuntimeError``.
- ``use_full_matrix=True`` on huge trajectory pairs used to allocate
  unbounded memory; the bindings pre-flight against a cap and raise
  ``ValueError``.
- Huge-but-finite coordinates (~1e155+) used to leak NaN / ``f64::MAX``
  sentinels through overflowed squares; results must now be finite and
  honest.
- Degenerate hyperparameters (negative/NaN/inf eps, malformed ERP gap
  points) must be rejected with ``ValueError`` instead of silently
  degenerating the DP.
"""

import math
import pickle
import struct
import sys

import numpy as np
import pytest
import traj_dist_rs
from traj_dist_rs import _lib

# Degenerate-input sentinel: Rust f64::MAX == sys.float_info.max
# (bit-exact on every platform CPython runs on; see test_framework.py).
F64_MAX = sys.float_info.max


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


class TestErpGapArrayValidation:
    """F1: gap-length / matrix-shape mismatch must be ValueError, not panic."""

    @pytest.mark.parametrize(
        "fn_name", ["erp_with_matrix", "erp_compat_traj_dist_with_matrix"]
    )
    @pytest.mark.parametrize("bad_len", [1, 3])
    def test_gap_length_mismatch_is_value_error(self, fn_name, bad_len):
        fn = getattr(_lib, fn_name)
        matrix = np.ones((2, 2))
        with pytest.raises(
            traj_dist_rs.TrajDistError,
            match=rf"expected 2 gap distances, got {bad_len}",
        ):
            fn(matrix, np.array([1.0] * bad_len), np.ones(2))

    def test_matching_gap_lengths_still_work(self):
        matrix = np.ones((2, 2))
        result = _lib.erp_with_matrix(
            matrix, np.zeros(2), np.zeros(2), use_full_matrix=False
        )
        assert math.isfinite(result.distance)


class TestPickleHardening:
    """F2: hostile pickle payloads must raise, never abort."""

    # Double-underscore names inside a class body would be mangled.
    _from_pickle = staticmethod(getattr(_lib, "__dp_result_from_pickle"))

    def test_huge_declared_matrix_is_runtime_error(self):
        # distance (f64) + Some(matrix) tag + varint length 2**48: decoding
        # this without an allocation limit aborts the process in Rust.
        hostile = struct.pack("<d", 1.0) + bytes([1]) + _varint(2**48)
        with pytest.raises(RuntimeError, match="Deserialization failed"):
            self._from_pickle(hostile)

    def test_trailing_bytes_are_rejected(self):
        result = traj_dist_rs.dtw(
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
            distance_type="euclidean",
        )
        payload = pickle.dumps(result)
        with pytest.raises(RuntimeError, match="trailing bytes"):
            self._from_pickle(payload + b"\x00\x01")

    def test_legitimate_roundtrips_survive(self):
        for use_full_matrix in (False, True):
            result = traj_dist_rs.dtw(
                [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
                [[0.0, 1.0], [1.0, 0.0]],
                distance_type="euclidean",
                use_full_matrix=use_full_matrix,
            )
            back = pickle.loads(pickle.dumps(result))
            assert back.distance == result.distance
            assert (back.matrix is None) == (result.matrix is None)


class TestAllocationPreflight:
    """F3: full-matrix requests beyond the cap must ValueError, not OOM-abort."""

    def test_dtw_full_matrix_cap(self):
        big = [[0.0, 0.0]] * 30000
        with pytest.raises(traj_dist_rs.TrajDistError, match="above the"):
            traj_dist_rs.dtw(big, big, distance_type="euclidean", use_full_matrix=True)

    def test_hausdorff_pairwise_matrix_cap(self):
        big = [[0.0, 0.0]] * 60000
        with pytest.raises(traj_dist_rs.TrajDistError, match="above the"):
            traj_dist_rs.hausdorff(big, big, distance_type="euclidean")

    def test_lcss_full_matrix_counts_both_tables(self):
        """LCSS keeps the LCS table and the f64 result table alive at once."""
        # (23000 + 1) squared f64 cells are just under the 4 GiB cap, so a
        # single-table kernel accepts this size; LCSS pre-flights its pair of
        # tables and rejects it.
        big = [[0.0, 0.0]] * 23000
        assert (
            traj_dist_rs.dtw(
                big, big, distance_type="euclidean", use_full_matrix=True
            ).matrix
            is not None
        )
        with pytest.raises(traj_dist_rs.TrajDistError, match="above the"):
            traj_dist_rs.lcss(
                big, big, distance_type="euclidean", eps=1.0, use_full_matrix=True
            )

    def test_small_full_matrix_still_works(self):
        result = traj_dist_rs.dtw(
            [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
            [[0.0, 1.0], [1.0, 0.0]],
            distance_type="euclidean",
            use_full_matrix=True,
        )
        assert result.matrix is not None


class TestHugeCoordinateFaithfulness:
    """F5: huge-but-finite coordinates must produce honest values.

    The point distances below are ~1e200, well inside f64; the naive
    ``sqrt(dx*dx + dy*dy)`` overflowed and leaked NaN / f64::MAX sentinels.
    """

    @pytest.mark.parametrize("scale", [1e155, 1e200])
    def test_identical_huge_trajectories_are_zero(self, scale):
        traj = [[0.0, 0.0], [scale, 0.0], [scale, scale]]
        assert traj_dist_rs.sspd(traj, traj, distance_type="euclidean") == 0.0
        assert traj_dist_rs.dtw(traj, traj, distance_type="euclidean").distance == 0.0
        assert traj_dist_rs.hausdorff(traj, traj, distance_type="euclidean") == 0.0
        assert traj_dist_rs.edwp(traj, traj, distance_type="euclidean").distance == 0.0
        assert traj_dist_rs.frechet(traj, traj) == 0.0
        assert (
            traj_dist_rs.discrete_frechet(
                traj, traj, distance_type="euclidean"
            ).distance
            == 0.0
        )

    @pytest.mark.parametrize("scale", [1e155, 1e200])
    def test_distinct_huge_trajectories_are_finite(self, scale):
        t1 = [[0.0, 0.0], [scale, 0.0]]
        t2 = [[0.0, 0.0], [0.0, scale]]
        values = [
            traj_dist_rs.sspd(t1, t2, distance_type="euclidean"),
            traj_dist_rs.dtw(t1, t2, distance_type="euclidean").distance,
            traj_dist_rs.hausdorff(t1, t2, distance_type="euclidean"),
            traj_dist_rs.edwp(t1, t2, distance_type="euclidean").distance,
            traj_dist_rs.frechet(t1, t2),
            traj_dist_rs.discrete_frechet(t1, t2, distance_type="euclidean").distance,
        ]
        for value in values:
            assert not math.isnan(value)
            assert value != F64_MAX
            assert scale * 0.25 <= value <= scale * 4.0


class TestHyperparameterValidation:
    """B5: degenerate eps / g must fail fast with ValueError."""

    @pytest.mark.parametrize("bad_eps", [-1.0, float("nan"), float("inf")])
    @pytest.mark.parametrize("fn_name", ["lcss", "edr", "edr_compat_traj_dist"])
    def test_invalid_eps(self, fn_name, bad_eps):
        fn = getattr(traj_dist_rs, fn_name)
        with pytest.raises(traj_dist_rs.TrajDistError):
            fn([[0.0, 0.0]], [[0.0, 1.0]], eps=bad_eps, distance_type="euclidean")

    @pytest.mark.parametrize("bad_g", [[1.0], [1.0, 2.0, 3.0], [float("nan"), 0.0]])
    def test_invalid_gap_point(self, bad_g):
        with pytest.raises(traj_dist_rs.TrajDistError):
            traj_dist_rs.erp(
                [[0.0, 0.0]], [[0.0, 1.0]], distance_type="euclidean", g=bad_g
            )

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: traj_dist_rs.Metric.lcss(eps=-1.0, distance_type="euclidean"),
            lambda: traj_dist_rs.Metric.edr(
                eps=float("nan"), distance_type="euclidean"
            ),
            lambda: traj_dist_rs.Metric.edr(
                eps=float("inf"), distance_type="euclidean"
            ),
        ],
    )
    def test_metric_factory_rejects_invalid_combinations(self, factory):
        with pytest.raises(traj_dist_rs.TrajDistError):
            factory()

    def test_metric_erp_compat_factory(self):
        metric = traj_dist_rs.Metric.erp_compat_traj_dist(
            g=[0.0, 0.0], distance_type="euclidean"
        )
        trajectories = [[[0.0, 0.0], [1.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]
        distances = traj_dist_rs.pdist(trajectories, metric=metric)
        assert len(distances) == 1
        assert math.isfinite(distances[0])
