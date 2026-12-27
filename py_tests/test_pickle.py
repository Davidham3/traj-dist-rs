"""
Pickle serialization test cases for DpResult

Tests that DpResult objects can be pickled and unpickled correctly,
which is required for joblib parallel processing.
"""

import pickle

import numpy as np
import pytest
import traj_dist_rs


@pytest.mark.parametrize(
    "full,payload",
    [
        (False, "000000000000f03f00"),
        (
            True,
            "000000000000f03f01040000000000000000000000000000f07f000000000000f07f000000000000f03f",
        ),
    ],
)
def test_pre_v2_dtw_pickle_wire_contract(full, payload):
    # Known protocol-4 pickle prefix and suffix from the previous binding:
    # the reconstructing callable is still traj_dist_rs._lib.__dp_result_from_pickle.
    state = bytes.fromhex(payload)
    body = (
        bytes.fromhex(
            "8c117472616a5f646973745f72732e5f6c696294"
            "8c175f5f64705f726573756c745f66726f6d5f7069636b6c65949394"
        )
        + bytes((0x43, len(state)))
        + state
        + bytes.fromhex("94859452942e")
    )
    old_pickle = bytes.fromhex("800495") + len(body).to_bytes(8, "little") + body

    old = pickle.loads(old_pickle)
    fresh = traj_dist_rs.dtw(
        [[0.0, 0.0]], [[1.0, 0.0]], distance_type="euclidean", use_full_matrix=full
    )
    assert type(old) is type(fresh) is traj_dist_rs.DpResult
    assert type(old).__module__ == "builtins"
    assert old.distance == fresh.distance == 1.0
    if full:
        np.testing.assert_array_equal(old.matrix, [0.0, np.inf, np.inf, 1.0])
    else:
        assert old.matrix is None
    assert pickle.dumps(fresh, protocol=4) == old_pickle


class TestDpResultPickle:
    """Test pickle serialization of DpResult"""

    def test_dtw_result_pickle_without_matrix(self):
        """Test pickling DTW result without matrix"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

        result = traj_dist_rs.dtw(
            traj1, traj2, distance_type="euclidean", use_full_matrix=False
        )

        # Pickle and unpickle
        pickled = pickle.dumps(result)
        unpickled = pickle.loads(pickled)

        # Verify distance is preserved
        assert unpickled.distance == pytest.approx(result.distance, rel=1e-8)

        # Verify matrix is None
        assert unpickled.matrix is None

    def test_dtw_result_pickle_with_matrix(self):
        """Test pickling DTW result with matrix"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

        result = traj_dist_rs.dtw(
            traj1, traj2, distance_type="euclidean", use_full_matrix=True
        )

        # Pickle and unpickle
        pickled = pickle.dumps(result)
        unpickled = pickle.loads(pickled)

        # Verify distance is preserved
        assert unpickled.distance == pytest.approx(result.distance, rel=1e-8)

        # Verify matrix is preserved
        assert unpickled.matrix is not None
        np.testing.assert_array_almost_equal(unpickled.matrix, result.matrix, decimal=8)

    def test_lcss_result_pickle(self):
        """Test pickling LCSS result"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

        result = traj_dist_rs.lcss(
            traj1, traj2, distance_type="euclidean", eps=0.5, use_full_matrix=True
        )

        # Pickle and unpickle
        pickled = pickle.dumps(result)
        unpickled = pickle.loads(pickled)

        # Verify distance is preserved
        assert unpickled.distance == pytest.approx(result.distance, rel=1e-8)

        # Verify matrix is preserved
        assert unpickled.matrix is not None
        np.testing.assert_array_almost_equal(unpickled.matrix, result.matrix, decimal=8)

    def test_edr_result_pickle(self):
        """Test pickling EDR result"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

        result = traj_dist_rs.edr(
            traj1, traj2, distance_type="euclidean", eps=0.5, use_full_matrix=True
        )

        # Pickle and unpickle
        pickled = pickle.dumps(result)
        unpickled = pickle.loads(pickled)

        # Verify distance is preserved
        assert unpickled.distance == pytest.approx(result.distance, rel=1e-8)

        # Verify matrix is preserved
        assert unpickled.matrix is not None
        np.testing.assert_array_almost_equal(unpickled.matrix, result.matrix, decimal=8)

    def test_erp_result_pickle(self):
        """Test pickling ERP result"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

        result = traj_dist_rs.erp(
            traj1, traj2, distance_type="euclidean", g=[0.0, 0.0], use_full_matrix=True
        )

        # Pickle and unpickle
        pickled = pickle.dumps(result)
        unpickled = pickle.loads(pickled)

        # Verify distance is preserved
        assert unpickled.distance == pytest.approx(result.distance, rel=1e-8)

        # Verify matrix is preserved
        assert unpickled.matrix is not None
        np.testing.assert_array_almost_equal(unpickled.matrix, result.matrix, decimal=8)

    def test_discret_frechet_result_pickle(self):
        """Test pickling Discret Frechet result"""
        traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

        result = traj_dist_rs.discrete_frechet(
            traj1, traj2, distance_type="euclidean", use_full_matrix=True
        )

        # Pickle and unpickle
        pickled = pickle.dumps(result)
        unpickled = pickle.loads(pickled)

        # Verify distance is preserved
        assert unpickled.distance == pytest.approx(result.distance, rel=1e-8)

        # Verify matrix is preserved
        assert unpickled.matrix is not None
        np.testing.assert_array_almost_equal(unpickled.matrix, result.matrix, decimal=8)

    def test_pickle_protocol_versions(self):
        """Test pickle serialization with different protocol versions"""
        traj1 = [[0.0, 0.0], [1.0, 1.0]]
        traj2 = [[0.1, 0.1], [1.1, 1.1]]

        result = traj_dist_rs.dtw(
            traj1, traj2, distance_type="euclidean", use_full_matrix=True
        )

        # Test different pickle protocols
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            pickled = pickle.dumps(result, protocol=protocol)
            unpickled = pickle.loads(pickled)

            assert unpickled.distance == pytest.approx(result.distance, rel=1e-8)
            assert unpickled.matrix is not None
            np.testing.assert_array_almost_equal(
                unpickled.matrix, result.matrix, decimal=8
            )
