"""
test_orbital_dynamics.py — Tests for CW equations and orbital reference.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gnc.orbital_dynamics import cw_state_matrices, cw_acceleration

TOL = 1e-12

class TestCWMatrices:

    def test_state_matrix_shape(self):
        A, B = cw_state_matrices(0.0011)
        assert A.shape == (6, 6)
        assert B.shape == (6, 3)

    def test_velocity_coupling_block(self):
        """A[:3, 3:] must be I₃ (velocity block)."""
        A, _ = cw_state_matrices(0.0011)
        np.testing.assert_allclose(A[:3, 3:], np.eye(3), atol=TOL)

    def test_cw_acceleration_zero_state(self):
        """At origin with zero velocity, only x-tidal term is active."""
        n   = 0.001
        a   = cw_acceleration(np.array([1.0, 0.0, 0.0]), np.zeros(3), n)
        assert abs(a[0] - 3*n*n*1.0) < TOL
        assert abs(a[1]) < TOL

    def test_cw_state_matrix_consistency(self):
        """A @ [r; v] should match cw_acceleration for arbitrary state."""
        n  = 0.0011
        r  = np.array([50.0, -30.0, 10.0])
        v  = np.array([-0.1, 0.05, 0.02])
        A, _ = cw_state_matrices(n)
        xdot = A @ np.concatenate([r, v])
        a_fn = cw_acceleration(r, v, n)
        np.testing.assert_allclose(xdot[:3], v,    atol=TOL)
        np.testing.assert_allclose(xdot[3:], a_fn, atol=TOL)


class TestDynamicsRK4:

    def test_rk4_energy_conservation(self):
        """Free rotation with no torque: rotational KE must be conserved."""
        from gnc.dynamics import SpacecraftDynamics
        sc = SpacecraftDynamics(dt=0.05, n_orbit=0.0)
        sc.r = np.zeros(3); sc.v = np.zeros(3)
        sc.w = np.array([0.1, 0.05, 0.02])
        ke0 = 0.5 * sc.w @ sc.J @ sc.w
        for _ in range(100):
            sc.step(np.zeros(3), np.zeros(3))
        ke1 = 0.5 * sc.w @ sc.J @ sc.w
        assert abs(ke1 - ke0) / ke0 < 1e-6   # < 1 ppm drift over 5 s

    def test_rk4_attitude_unit_norm(self):
        """Quaternion norm must remain 1 after many steps."""
        from gnc.dynamics import SpacecraftDynamics
        sc = SpacecraftDynamics(dt=0.1)
        sc.w = np.array([0.3, -0.1, 0.2])
        for _ in range(500):
            sc.step(np.zeros(3), np.zeros(3))
        assert abs(np.linalg.norm(sc.q) - 1.0) < 1e-9


class TestIEKF:

    def test_covariance_decreases_after_update(self):
        """Posterior covariance trace must be <= prior after a pose update."""
        from gnc.navigation_iekf import InvariantEKF, IEKFConfig
        nav = InvariantEKF(IEKFConfig(), dt=0.1)
        # Propagate without update (P grows)
        for _ in range(5):
            nav.propagate(np.array([0.01, 0.0, 0.0]),
                          np.array([0.0,  0.0, 0.0]))
        tr_before = np.trace(nav.P)
        # Perfect measurement
        nav.update_pose(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3))
        tr_after  = np.trace(nav.P)
        assert tr_after < tr_before

    def test_covariance_positive_definite(self):
        """P must remain positive-definite throughout propagation."""
        from gnc.navigation_iekf import InvariantEKF, IEKFConfig
        import numpy.linalg as la
        nav = InvariantEKF(IEKFConfig(), dt=0.1)
        for _ in range(50):
            nav.propagate(np.random.randn(3) * 0.01,
                          np.random.randn(3) * 0.001)
        eigs = la.eigvalsh(nav.P)
        assert np.all(eigs > 0), f"Negative eigenvalue found: {eigs.min()}"
