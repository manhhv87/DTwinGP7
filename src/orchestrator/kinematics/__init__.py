"""
Pure-Python kinematics for GP7: forward and inverse kinematics + trajectory simulation.

This module has NO dependency on RoboDK; it runs on plain numpy. Used for:
  - Offline trajectory preview (simulated trial) and the predictive safety check
    over the full trajectory, before execution
  - Telemetry replay: visualize CSV telemetry offline
  - Client-side IK: closed-form Pieper solver (pieper_gp7.py) and numerical
    solvers, DLS with multi-seed retry and alternatives (inverse_kinematics.py)
"""
from .dh_model import DHLink, RobotDHModel, gp7_default
from .forward_kinematics import forward_kinematics, joint_positions
from .inverse_kinematics import inverse_kinematics, inverse_kinematics_seeded
from .trajectory import (
    TrajectorySample,
    interpolate_joints,
    interpolate_cartesian,
    check_joint_limits,
    check_self_collision_spheres,
)

__all__ = [
    "DHLink",
    "RobotDHModel",
    "gp7_default",
    "forward_kinematics",
    "joint_positions",
    "inverse_kinematics",
    "inverse_kinematics_seeded",
    "TrajectorySample",
    "interpolate_joints",
    "interpolate_cartesian",
    "check_joint_limits",
    "check_self_collision_spheres",
]
