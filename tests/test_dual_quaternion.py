"""
test_dual_quaternion.py — Unit tests for the DQ algebra core.

Run with:  pytest tests/ -v
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gnc.dual_quaternion import (
    quat_mul, quat_conj, quat_normalize,
    quat_to_rot, rot_to_quat,
    dq_from_pose, dq_to_pose,
    dq_mul, dq_inv, dq_normalize,
    dq_error_left, dq_log, dq_exp, dq_to_matrix,
    skew,
)

TOL = 1e-10


class TestQuaternionAlgebra:

    def test_unit_norm(self):
        q = quat_normalize([2.0, 1.0, 0.5, 0.3])
        assert abs(np.linalg.norm(q) - 1.0) < TOL

    def test_identity_mul(self):
        q = quat_normalize([0.8, 0.1, 0.5, 0.3])
        eye = np.array([1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(quat_mul(eye, q), q, atol=TOL)
        np.testing.assert_allclose(quat_mul(q, eye), q, atol=TOL)

    def test_conj_inverse(self):
        q = quat_normalize([0.6, 0.2, -0.4, 0.7])
        prod = quat_mul(q, quat_conj(q))
        np.testing.assert_allclose(prod, [1, 0, 0, 0], atol=TOL)

    def test_rot_matrix_det(self):
        q = quat_normalize([0.5, -0.5, 0.5, 0.5])
        R = quat_to_rot(q)
        assert abs(np.linalg.det(R) - 1.0) < TOL

    def test_rot_matrix_orthogonal(self):
        q = quat_normalize([0.7, 0.1, -0.3, 0.6])
        R = quat_to_rot(q)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=TOL)

    def test_rot_roundtrip(self):
        q_orig = quat_normalize([0.4, 0.3, -0.8, 0.2])
        R      = quat_to_rot(q_orig)
        q_back = rot_to_quat(R)
        assert (np.allclose(q_back, q_orig, atol=1e-8) or
                np.allclose(q_back, -q_orig, atol=1e-8))


class TestDualQuaternionAlgebra:

    @pytest.fixture
    def pose_a(self):
        q = quat_normalize([0.8, 0.1, 0.5, 0.3])
        p = np.array([10.0, -5.0, 3.0])
        return q, p

    @pytest.fixture
    def pose_b(self):
        q = quat_normalize([0.6, -0.4, 0.5, 0.5])
        p = np.array([-2.0, 8.0, 1.5])
        return q, p

    def test_identity_element(self):
        identity = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        q = quat_normalize([0.7, 0.2, -0.3, 0.6])
        p = np.array([4.0, -2.0, 7.0])
        dq = dq_from_pose(q, p)
        np.testing.assert_allclose(dq_mul(identity, dq), dq, atol=TOL)
        np.testing.assert_allclose(dq_mul(dq, identity), dq, atol=TOL)

    def test_pose_roundtrip(self, pose_a):
        q, p = pose_a
        dq = dq_from_pose(q, p)
        q_out, p_out = dq_to_pose(dq)
        assert (np.allclose(q_out, q, atol=1e-9) or
                np.allclose(q_out, -q, atol=1e-9))
        np.testing.assert_allclose(p_out, p, atol=1e-9)

    def test_inverse_identity(self, pose_a):
        q, p = pose_a
        dq   = dq_from_pose(q, p)
        dq_i = dq_inv(dq)
        prod = dq_mul(dq, dq_i)
        identity = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(prod, identity, atol=1e-9)

    def test_composition_translation(self):
        I_att = np.array([1.0, 0.0, 0.0, 0.0])
        p1    = np.array([3.0, 0.0, 0.0])
        p2    = np.array([0.0, 4.0, 0.0])
        dq1   = dq_from_pose(I_att, p1)
        dq2   = dq_from_pose(I_att, p2)
        dq12  = dq_mul(dq1, dq2)
        _, p_out = dq_to_pose(dq12)
        np.testing.assert_allclose(p_out, p1 + p2, atol=1e-9)

    def test_error_identity_when_equal(self, pose_a):
        q, p = pose_a
        dq   = dq_from_pose(q, p)
        err  = dq_error_left(dq, dq)
        identity = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(err, identity, atol=1e-9)

    def test_log_exp_roundtrip(self, pose_a):
        q, p = pose_a
        dq   = dq_normalize(dq_from_pose(q, p))
        xi   = dq_log(dq)
        dq2  = dq_exp(xi)
        np.testing.assert_allclose(dq2, dq, atol=1e-8)

    def test_matrix_rotation_block(self, pose_a):
        q, p = pose_a
        T    = dq_to_matrix(dq_from_pose(q, p))
        R_expected = quat_to_rot(q)
        np.testing.assert_allclose(T[:3,:3], R_expected, atol=1e-10)
        np.testing.assert_allclose(T[:3, 3], p,          atol=1e-10)
        np.testing.assert_allclose(T[3,  :], [0,0,0,1],  atol=TOL)

    def test_normalization_constraint(self, pose_a):
        q, p   = pose_a
        dq     = dq_from_pose(q, p)
        qr, qd = dq[:4], dq[4:]
        assert abs(np.linalg.norm(qr) - 1.0) < TOL
        assert abs(np.dot(qr, qd))           < TOL


class TestLieAlgebra:

    def test_skew_antisymmetric(self):
        v = np.array([1.2, -3.4, 5.6])
        S = skew(v)
        np.testing.assert_allclose(S + S.T, np.zeros((3,3)), atol=TOL)

    def test_skew_cross_product(self):
        v = np.array([1.0, 2.0, 3.0])
        u = np.array([-1.0, 4.0, 0.5])
        np.testing.assert_allclose(skew(v) @ u, np.cross(v, u), atol=TOL)
