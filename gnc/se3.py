import numpy as np
from dataclasses import dataclass
from .dual_quaternion import dq_from_pose, dq_to_pose, dq_mul, dq_inv, dq_to_matrix

@dataclass
class PoseSE3:
    q: np.ndarray
    p: np.ndarray

    @staticmethod
    def from_dual_quaternion(dq):
        q, p = dq_to_pose(dq)
        return PoseSE3(q=q, p=p)

    def as_dual_quaternion(self):
        return dq_from_pose(self.q, self.p)

    def matrix(self):
        return dq_to_matrix(self.as_dual_quaternion())

def compose(a: PoseSE3, b: PoseSE3) -> PoseSE3:
    return PoseSE3.from_dual_quaternion(dq_mul(a.as_dual_quaternion(), b.as_dual_quaternion()))

def inverse(a: PoseSE3) -> PoseSE3:
    return PoseSE3.from_dual_quaternion(dq_inv(a.as_dual_quaternion()))
