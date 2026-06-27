"""
Project80 3-D viewer package.

Exports
-------
DQViewer
    moderngl-window WindowConfig subclass.  Inject simulation data via
    ``DQViewer._sim_data`` before calling ``moderngl_window.run_window_config``.
"""
from .renderer import DQViewer

__all__ = ["DQViewer"]
