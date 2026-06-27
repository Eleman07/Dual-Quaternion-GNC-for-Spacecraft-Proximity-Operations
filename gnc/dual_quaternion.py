import numpy as np

EPS = 1e-12


def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    return q / (n + EPS)


def quat_conj(q):
    q = np.asarray(q, dtype=float)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_mul(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=float)


def quat_to_rot(q):
    q = quat_normalize(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)]
    ], dtype=float)


def rot_to_quat(R):
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2,1] - R[1,2]) / s
        y = (R[0,2] - R[2,0]) / s
        z = (R[1,0] - R[0,1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(max(1.0 + R[0,0] - R[1,1] - R[2,2], 0.0)) * 2.0
            w = (R[2,1] - R[1,2]) / s
            x = 0.25 * s
            y = (R[0,1] + R[1,0]) / s
            z = (R[0,2] + R[2,0]) / s
        elif i == 1:
            s = np.sqrt(max(1.0 + R[1,1] - R[0,0] - R[2,2], 0.0)) * 2.0
            w = (R[0,2] - R[2,0]) / s
            x = (R[0,1] + R[1,0]) / s
            y = 0.25 * s
            z = (R[1,2] + R[2,1]) / s
        else:
            s = np.sqrt(max(1.0 + R[2,2] - R[0,0] - R[1,1], 0.0)) * 2.0
            w = (R[1,0] - R[0,1]) / s
            x = (R[0,2] + R[2,0]) / s
            y = (R[1,2] + R[2,1]) / s
            z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z], dtype=float))


def quat_from_small_angle(dtheta):
    dtheta = np.asarray(dtheta, dtype=float)
    a = np.linalg.norm(dtheta)
    if a < 1e-12:
        return quat_normalize(np.array([1.0, 0.5*dtheta[0], 0.5*dtheta[1], 0.5*dtheta[2]], dtype=float))
    axis = dtheta / a
    half = 0.5 * a
    return np.array([np.cos(half), *(np.sin(half) * axis)], dtype=float)


def quat_to_small_angle(q):
    q = quat_normalize(q)
    if q[0] < 0:
        q = -q
    v = q[1:]
    nv = np.linalg.norm(v)
    if nv < 1e-12:
        return 2.0 * v
    angle = 2.0 * np.arctan2(nv, q[0])
    return angle * v / (nv + EPS)


def dq_from_pose(q, p):
    q = quat_normalize(q)
    p = np.asarray(p, dtype=float)
    p_quat = np.array([0.0, p[0], p[1], p[2]], dtype=float)
    qd = 0.5 * quat_mul(p_quat, q)
    return np.concatenate([q, qd])


def dq_to_pose(dq):
    dq = np.asarray(dq, dtype=float)
    qr = quat_normalize(dq[:4])
    qd = dq[4:]
    p_quat = 2.0 * quat_mul(qd, quat_conj(qr))
    p = p_quat[1:]
    return qr, p


def dq_normalize(dq):
    dq = np.asarray(dq, dtype=float)
    qr = quat_normalize(dq[:4])
    qd = dq[4:] - np.dot(qr, dq[4:]) * qr
    return np.concatenate([qr, qd])


def dq_conj(dq):
    dq = np.asarray(dq, dtype=float)
    qr = quat_conj(dq[:4])
    qd = quat_conj(dq[4:])
    return np.concatenate([qr, qd])


def dq_mul(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ar, ad = a[:4], a[4:]
    br, bd = b[:4], b[4:]
    return np.concatenate([quat_mul(ar, br), quat_mul(ar, bd) + quat_mul(ad, br)])


def dq_inv(dq):
    dq = dq_normalize(dq)
    qr = quat_conj(dq[:4])
    qd = -quat_mul(quat_mul(qr, dq[4:]), qr)
    return np.concatenate([qr, qd])


def dq_error_left(dq_ref, dq):
    return dq_mul(dq_inv(dq_ref), dq)


def dq_log(dq):
    qr, p = dq_to_pose(dq)
    th = quat_to_small_angle(qr)
    return np.concatenate([p, th])


def dq_exp(xi):
    xi = np.asarray(xi, dtype=float)
    p = xi[:3]
    th = xi[3:]
    q = quat_from_small_angle(th)
    return dq_from_pose(q, p)


def skew(v):
    v = np.asarray(v, dtype=float)
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]], dtype=float)


def dq_to_matrix(dq):
    q, p = dq_to_pose(dq)
    R = quat_to_rot(q)
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = p
    return T
