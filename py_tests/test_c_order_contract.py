"""The zero-copy input paths accept C order only, and say so with a ``ValueError``.

Two messages are pinned here, and before this file neither had a test: ``grep -ni
contiguous py_tests/`` came back empty. A missing test on a rejection is worse than
usual in this particular place, because the obvious "improvement" - reading the
array through NumPy's own ``is_contiguous()`` / ``PyReadonlyArray::as_slice``
instead of ndarray's ``is_standard_layout()`` - also accepts Fortran-ordered input
and would then read the buffer in memory order, returning a plausible wrong number
where a user used to get an error. The rejection cases are what makes that a
failing test rather than a silent behaviour change.

The accepted cases are just as deliberate. A one-row or one-column array is
C-contiguous *and* F-contiguous to NumPy (a length-1 axis does not constrain stride
order), so those shapes have always been readable even out of
``np.asfortranarray``. Pinning them keeps "tidying up" the check into a breaking
change that has to be decided, not stumbled into.
"""

import math

import numpy as np
import pytest
import traj_dist_rs

# Each *_with_matrix entry point needs its own extra arguments. The gap arrays are
# indexed by the matrix dimensions, so they are sized from the array under test:
# a shape mismatch is a different ValueError, and these calls must not trip it.
MATRIX_CALLS = {
    "dtw_with_matrix": lambda m: traj_dist_rs.dtw_with_matrix(m),
    "discrete_frechet_with_matrix": lambda m: traj_dist_rs.discrete_frechet_with_matrix(
        m
    ),
    "lcss_with_matrix": lambda m: traj_dist_rs.lcss_with_matrix(m, 1.0),
    "edr_with_matrix": lambda m: traj_dist_rs.edr_with_matrix(m, 1.0),
    "edr_compat_traj_dist_with_matrix": lambda m: (
        traj_dist_rs.edr_compat_traj_dist_with_matrix(m, 1.0)
    ),
    "erp_compat_traj_dist_with_matrix": lambda m: (
        traj_dist_rs.erp_compat_traj_dist_with_matrix(
            m, np.zeros(m.shape[0]), np.zeros(m.shape[1])
        )
    ),
    "erp_with_matrix": lambda m: traj_dist_rs.erp_with_matrix(
        m, np.zeros(m.shape[0]), np.zeros(m.shape[1])
    ),
}

# 3x3 views that hold 9 finite non-negative cells but are not in C order. Every one
# of these is something a caller can end up with by accident.
NON_C_ORDER_MATRICES = {
    "fortran_order": np.asfortranarray(np.arange(9, dtype=np.float64).reshape(3, 3)),
    "transpose_view": np.ascontiguousarray(
        np.arange(9, dtype=np.float64).reshape(3, 3)
    ).T,
    "broadcast_view": np.broadcast_to(np.array([[1.0, 2.0, 3.0]]), (3, 3)),
    "strided_slice": np.arange(36, dtype=np.float64).reshape(6, 6)[::2, ::2],
}

# Degenerate shapes out of np.asfortranarray: NumPy flags these as C-contiguous too.
DEGENERATE_MATRICES = {
    "one_row": np.asfortranarray(np.array([[1.0, 2.0, 3.0]])),
    "one_column": np.asfortranarray(np.array([[1.0], [2.0], [3.0]])),
}

TRAJECTORY = np.arange(12, dtype=np.float64).reshape(6, 2)
OTHER_TRAJECTORY = [[float(i), float(i)] for i in range(6)]

NON_C_ORDER_TRAJECTORIES = {
    "fortran_order": np.asfortranarray(TRAJECTORY),
    "reversed_columns": TRAJECTORY[:, ::-1],
    "row_slice": TRAJECTORY[::2, :],
}


class TestDistanceMatrixMustBeCOrder:
    """Zero copy means no stride arithmetic: a non-C matrix is refused."""

    @pytest.mark.parametrize("name", sorted(MATRIX_CALLS))
    @pytest.mark.parametrize("label", sorted(NON_C_ORDER_MATRICES))
    def test_rejected_with_value_error(self, name, label):
        array = NON_C_ORDER_MATRICES[label]
        assert not array.flags["C_CONTIGUOUS"], (
            f"fixture {label} is not what this test claims"
        )

        with pytest.raises(
            traj_dist_rs.TrajDistError, match=r"must be contiguous \(C-order\)"
        ):
            MATRIX_CALLS[name](array)

    @pytest.mark.parametrize("name", sorted(MATRIX_CALLS))
    def test_copy_of_a_rejected_view_is_accepted(self, name):
        # The documented way out: the binding will not copy for you, so copy it here.
        array = np.ascontiguousarray(NON_C_ORDER_MATRICES["transpose_view"])
        result = MATRIX_CALLS[name](array)
        assert math.isfinite(result.distance) and result.distance >= 0.0


class TestDegenerateMatrixShapesAreAccepted:
    """1xN and Nx1 are C- and F-contiguous at once, so they were never rejected."""

    @pytest.mark.parametrize("name", sorted(MATRIX_CALLS))
    @pytest.mark.parametrize("label", sorted(DEGENERATE_MATRICES))
    def test_fortran_flags_do_not_matter_at_degenerate_shapes(self, name, label):
        array = DEGENERATE_MATRICES[label]
        assert array.flags["C_CONTIGUOUS"] and array.flags["F_CONTIGUOUS"]

        result = MATRIX_CALLS[name](array)
        assert math.isfinite(result.distance) and result.distance >= 0.0


class TestTrajectoryMustBeCOrder:
    """The same contract on the other zero-copy door, the (N, 2) trajectory array."""

    @pytest.mark.parametrize("label", sorted(NON_C_ORDER_TRAJECTORIES))
    @pytest.mark.parametrize(
        "fn",
        [traj_dist_rs.dtw, traj_dist_rs.sspd, traj_dist_rs.hausdorff],
        ids=lambda f: f.__name__,
    )
    def test_rejected_with_value_error(self, fn, label):
        array = NON_C_ORDER_TRAJECTORIES[label]
        assert not array.flags["C_CONTIGUOUS"], (
            f"fixture {label} is not what this test claims"
        )

        with pytest.raises(
            traj_dist_rs.TrajDistError,
            match=r"Numpy array must be contiguous \(C-order\)",
        ):
            fn(array, OTHER_TRAJECTORY[: len(array)], distance_type="euclidean")

    def test_single_row_trajectory_is_accepted(self):
        array = np.asfortranarray(np.array([[1.0, 2.0]]))
        assert array.flags["C_CONTIGUOUS"] and array.flags["F_CONTIGUOUS"]

        result = traj_dist_rs.dtw(array, OTHER_TRAJECTORY, distance_type="euclidean")
        assert math.isfinite(result.distance) and result.distance > 0.0
