import numpy as np
from .dual_quaternion import skew

def hat_so3(w):
    return skew(w)

def vee_so3(W):
    return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=float)

def exp_so3(w):
    w = np.asarray(w, dtype=float)
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3) + hat_so3(w)
    K = hat_so3(w / a)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)

def log_so3(R):
    R = np.asarray(R, dtype=float)
    c = (np.trace(R) - 1.0) / 2.0
    c = np.clip(c, -1.0, 1.0)
    a = np.arccos(c)
    if a < 1e-12:
        return vee_so3(R - R.T) / 2.0
    return a / (2 * np.sin(a)) * vee_so3(R - R.T)

def hat_se3(xi):
    xi = np.asarray(xi, dtype=float)
    v = xi[:3]
    w = xi[3:]
    X = np.zeros((4, 4), dtype=float)
    X[:3, :3] = hat_so3(w)
    X[:3, 3] = v
    return X

def adjoint_se3(R, p):
    R = np.asarray(R, dtype=float)
    p = np.asarray(p, dtype=float)
    Ad = np.zeros((6, 6), dtype=float)
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    Ad[:3, 3:] = hat_so3(p) @ R
    return Ad
