"""
Pluggable robot driver implementations.

Each backend implements a "RoboDK Item-like" interface (see base.py) so the
Orchestrator can call them uniformly regardless of the underlying target:
  - SimRobot (src/orchestrator/sim_robot.py, headless) and its Open3D subclass
    O3DGuiSimRobot (src/orchestrator/viewports/open3d_gui_sim_robot.py)
  - MotomanHSEBackend (the real YRC1000 over HSE, used through DigitalTwinMirror)
"""
from .base import RobotBackend

__all__ = ["RobotBackend"]
