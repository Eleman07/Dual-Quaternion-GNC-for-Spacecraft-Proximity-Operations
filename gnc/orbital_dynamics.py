import numpy as np

def cw_acceleration(r, v, n):
    x, y, z = r
    xd, yd, zd = v
    return np.array([
        3 * n * n * x + 2 * n * yd,
        -2 * n * xd,
        -n * n * z
    ], dtype=float)

def cw_state_matrices(n):
    A = np.zeros((6, 6), dtype=float)
    A[:3, 3:] = np.eye(3)
    A[3:, :3] = np.array([[3*n*n, 0, 0],
                          [0, 0, 0],
                          [0, 0, -n*n]], dtype=float)
    A[3:, 3:] = np.array([[0, 2*n, 0],
                          [-2*n, 0, 0],
                          [0, 0, 0]], dtype=float)
    B = np.zeros((6, 3), dtype=float)
    B[3:, :] = np.eye(3)
    return A, B

def ellipse_reference(t, radius=40.0, period=300.0, z_amp=8.0):
    w = 2 * np.pi / period
    r = np.array([radius * np.cos(w*t), 0.7 * radius * np.sin(w*t), z_amp * np.sin(0.5*w*t)], dtype=float)
    v = np.array([-radius * w * np.sin(w*t), 0.7 * radius * w * np.cos(w*t), 0.5 * z_amp * w * np.cos(0.5*w*t)], dtype=float)
    a = np.array([-radius * w * w * np.cos(w*t), -0.7 * radius * w * w * np.sin(w*t), -0.25 * z_amp * w * w * np.sin(0.5*w*t)], dtype=float)
    return r, v, a
