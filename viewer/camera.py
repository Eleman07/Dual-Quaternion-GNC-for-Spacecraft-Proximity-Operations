"""
Orbit camera with mouse drag, scroll zoom, and keyboard pan.
PhD-grade reference: spherical coordinate orbit around a focus point.
"""
import numpy as np


class OrbitCamera:
    """
    Spherical orbit camera.

    Attributes
    ----------
    distance : float
        Radial distance from focus.
    yaw : float
        Horizontal angle in degrees.
    pitch : float
        Vertical angle in degrees (clamped to avoid gimbal lock).
    focus : np.ndarray
        World-space point the camera orbits.
    """

    def __init__(self, distance: float = 220.0, yaw: float = 35.0, pitch: float = 20.0):
        self.distance = float(distance)
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.focus = np.zeros(3, dtype=np.float32)
        self._drag_last = None          # (x, y) screen coords at drag start

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    def eye(self) -> np.ndarray:
        """Camera position in world space."""
        y = np.deg2rad(self.yaw)
        p = np.deg2rad(self.pitch)
        offset = self.distance * np.array([
            np.cos(p) * np.sin(y),
            np.sin(p),
            np.cos(p) * np.cos(y),
        ], dtype=np.float32)
        return self.focus + offset

    # ------------------------------------------------------------------
    # Event handlers (called from the renderer)
    # ------------------------------------------------------------------

    def mouse_drag(self, dx: float, dy: float, sensitivity: float = 0.35):
        """Rotate orbit on mouse drag."""
        self.yaw += dx * sensitivity
        self.pitch = float(np.clip(self.pitch - dy * sensitivity, -89.0, 89.0))

    def scroll(self, delta: float, factor: float = 0.08):
        """Zoom in/out."""
        self.distance = max(5.0, self.distance * (1.0 - delta * factor))

    def pan(self, dx: float, dy: float, sensitivity: float = 0.002):
        """Translate focus point in the view plane."""
        y = np.deg2rad(self.yaw)
        p = np.deg2rad(self.pitch)
        right = np.array([np.cos(y), 0.0, -np.sin(y)], dtype=np.float32)
        up = np.array([-np.sin(p) * np.sin(y), np.cos(p), -np.sin(p) * np.cos(y)],
                      dtype=np.float32)
        self.focus -= right * dx * self.distance * sensitivity
        self.focus += up * dy * self.distance * sensitivity
