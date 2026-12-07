"""
Joint trajectory interpolation + safety checks (joint limit, self-collision).

Pure numpy: predict offline before sending real commands to the robot. Runtime
~10ms for a 100-sample trajectory, fast enough for the per-trial predictive safety
check over the full trajectory.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dh_model import RobotDHModel
from .forward_kinematics import joint_positions, joint_positions_batch


@dataclass
class TrajectorySample:
    """One sample at time `t`."""

    t: float                          # seconds from start
    joints_rad: list[float]           # joint angles (radian)


def interpolate_joints(
    waypoints: list[list[float]],
    dt: float = 0.05,
    max_joint_speed_deg_s: float = 30.0,
) -> list[TrajectorySample]:
    """Linearly interpolate joint waypoints, sampled every `dt` seconds.

    Time is computed automatically from max-joint-speed: segment length
    (max joint movement) / speed = duration. Enforces the speed cap so the
    predicted motion matches the real robot.

    Args:
        waypoints: List of joint configs (each = 6 floats in radians).
        dt: Sample interval (seconds). Default 50ms (20Hz), smooth enough.
        max_joint_speed_deg_s: Assumed joint speed used to compute duration.

    Returns:
        List of TrajectorySample sorted by increasing t.
    """
    if len(waypoints) < 2:
        raise ValueError("Need at least 2 waypoints to interpolate")
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if max_joint_speed_deg_s <= 0:
        # speed 0: duration = max_dq/0 = inf, and int(ceil(inf)) raises OverflowError;
        # negative: bogus 1-step negative-time trajectory. Fail clearly instead.
        raise ValueError(
            f"max_joint_speed_deg_s must be > 0, got {max_joint_speed_deg_s}")

    speed_rad_s = np.deg2rad(max_joint_speed_deg_s)
    samples: list[TrajectorySample] = []
    t = 0.0

    for i in range(len(waypoints) - 1):
        start = np.asarray(waypoints[i], dtype=float)
        end = np.asarray(waypoints[i + 1], dtype=float)
        max_dq = float(np.max(np.abs(end - start)))
        if max_dq < 1e-6:
            continue
        duration = max_dq / speed_rad_s
        n_steps = max(1, int(np.ceil(duration / dt)))
        for k in range(n_steps):
            alpha = k / n_steps
            joints = (start * (1 - alpha) + end * alpha).tolist()
            samples.append(TrajectorySample(t=t, joints_rad=joints))
            t += duration / n_steps

    # Final waypoint exact
    samples.append(TrajectorySample(t=t, joints_rad=list(waypoints[-1])))
    return samples


def interpolate_cartesian(
    T_start: np.ndarray, T_end: np.ndarray, n_steps: int = 8,
) -> list[np.ndarray]:
    """Sample 4x4 poses along the straight-line (Cartesian) path T_start -> T_end.

    Position is linearly interpolated; orientation is slerp'd via the axis-angle of
    the relative rotation (pure numpy, no scipy). Used by predictive safety to model
    a MoveL the way the controller actually executes it (a Cartesian straight line,
    not a joint-linear move), so the validated joint path matches the commanded one.

    Returns n_steps+1 poses (inclusive of both endpoints).
    """
    T0 = np.asarray(T_start, dtype=float)
    T1 = np.asarray(T_end, dtype=float)
    p0, p1 = T0[:3, 3], T1[:3, 3]
    R0, R1 = T0[:3, :3], T1[:3, :3]
    R_rel = R0.T @ R1
    # axis-angle of R_rel. The angle comes from atan2 of the antisymmetric part
    # and the trace, not arccos of the trace alone. Arccos turns rounding noise
    # of an identity R_rel (trace 3 - 1e-16) into an angle near 1.5e-8 while the
    # antisymmetric part is exactly zero, and normalizing it would give NaN poses.
    # Over a MOVL, whose two ends share one orientation, that would make predictive
    # safety refuse a reachable pick (plastic box on the wood box, grasp yaw 143.1 deg).
    v = np.array([R_rel[2, 1] - R_rel[1, 2],
                  R_rel[0, 2] - R_rel[2, 0],
                  R_rel[1, 0] - R_rel[0, 1]])
    angle = float(np.arctan2(0.5 * np.linalg.norm(v), 0.5 * (np.trace(R_rel) - 1.0)))
    if angle < 1e-9:
        axis = np.array([0.0, 0.0, 1.0])               # no rotation
    elif angle < np.pi - 1e-6:
        axis = v / np.linalg.norm(v)
    else:
        # angle ≈ 180°: the antisymmetric part is ~0, so recover the axis from the
        # symmetric part. (R_rel + I) = 2·(axis⊗axis); its largest-norm column is
        # proportional to the axis.
        M = R_rel + np.eye(3)
        col = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
        nrm = np.linalg.norm(col)
        axis = col / nrm if nrm > 1e-12 else np.array([0.0, 0.0, 1.0])
    n = max(1, int(n_steps))
    out: list[np.ndarray] = []
    for k in range(n + 1):
        a = k / n
        T = np.eye(4)
        T[:3, 3] = p0 * (1 - a) + p1 * a
        if angle > 1e-9:
            th = a * angle
            c, s = np.cos(th), np.sin(th)
            x, y, z = axis
            # Rodrigues for the incremental rotation about `axis` by `th`
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.0]])
            R_inc = np.eye(3) + s * K + (1 - c) * (K @ K)
            T[:3, :3] = R0 @ R_inc
        else:
            T[:3, :3] = R0
        out.append(T)
    return out


def movel_joint_frames(
    model, T_flange_tool: np.ndarray,
    start_deg: list[float], end_deg: list[float], n_steps: int = 12,
) -> list[list[float]] | None:
    """Joint frames (degrees) tracing a straight Cartesian TCP line for a MOVL.

    The real YRC1000 executes MOVL as a straight-line TCP motion (Cartesian), not
    a joint-linear move. Joint-lerping the stored endpoints bows off the true line
    (e.g. PP1 P4->P5 deviates ~173mm), so such a simulated path does not match the
    robot. This function reproduces the controller's MOVL: the start/end
    TCP poses (FK·tool) are interpolated (lerp position + slerp orientation, via
    `interpolate_cartesian`) and IK (Pieper nearest, seeded from the previous frame)
    is solved at each step. The final frame is pinned to `end_deg` so the endpoint
    round-trips the stored joints exactly (no IK drift at the taught point).

    Args:
        model: URDF GP7 robot (forward_kinematics_urdf + Pieper-IK compatible).
        T_flange_tool: 4x4 flange->tool(TCP) transform = the active tool frame.
        start_deg, end_deg: joint configs (degrees) at the segment endpoints.
        n_steps: number of Cartesian samples (>=2); more = smoother line.

    Returns:
        Joint frames (degrees) after the start pose (the intermediate steps plus
        the pinned `end_deg`, length == max(2, n_steps)), or None if any
        intermediate IK fails (caller falls back to joint-linear interpolation).
    """
    import math

    from .pieper_gp7 import inverse_kinematics_pieper_gp7_nearest
    from .urdf_chain import forward_kinematics_urdf

    n = max(2, int(n_steps))
    T_flange_tool = np.asarray(T_flange_tool, dtype=float)
    T0 = forward_kinematics_urdf(model, [math.radians(q) for q in start_deg]) @ T_flange_tool
    T1 = forward_kinematics_urdf(model, [math.radians(q) for q in end_deg]) @ T_flange_tool
    tcp_poses = interpolate_cartesian(T0, T1, n_steps=n)      # n+1 poses, incl. endpoints
    inv_tool = np.linalg.inv(T_flange_tool)
    seed = [math.radians(q) for q in start_deg]
    frames: list[list[float]] = []
    for idx in range(1, len(tcp_poses)):                     # skip idx 0 (= start pose)
        if idx == len(tcp_poses) - 1:
            frames.append([float(q) for q in end_deg])       # pin endpoint to stored joints
            break
        sol = inverse_kinematics_pieper_gp7_nearest(
            model, tcp_poses[idx] @ inv_tool, seed)
        if sol is None:
            return None                                      # caller -> joint-lerp fallback
        frames.append([math.degrees(q) for q in sol])
        seed = sol
    return frames


def check_joint_limits(
    model: RobotDHModel,
    samples: list[TrajectorySample],
) -> list[tuple[int, int, float]]:
    """Verify that every sample lies within the model's joint limits.

    Returns:
        List of violations: (sample_idx, joint_idx, value_rad). Empty = OK.
    """
    # Polymorphic: URDFRobot uses `.joints`, RobotDHModel uses `.links`
    link_attr = getattr(model, "joints", None) or getattr(model, "links", None)
    # IK accepts solutions up to ~1e-9 rad over a limit (clamp/round at the boundary);
    # use the SAME tolerance here so a converged on-limit solution is not flagged as a
    # spurious violation.
    _TOL = 1e-9
    violations: list[tuple[int, int, float]] = []
    for s_idx, sample in enumerate(samples):
        for j_idx, (q, link) in enumerate(zip(sample.joints_rad, link_attr)):
            if not (link.joint_min - _TOL <= q <= link.joint_max + _TOL):
                violations.append((s_idx, j_idx, float(q)))
    return violations


# Sphere radii (mm) for self-collision check. Each joint is one sphere center;
# radius approximates the link size at that position. Conservative: over-estimate
# rather than under-estimate. Tune if false positives are frequent.
GP7_LINK_SPHERE_RADII_MM: tuple[float, ...] = (
    100.0,    # base
    120.0,    # J1 (shoulder mount)
    100.0,    # J2 (upper arm)
    90.0,     # J3 (elbow)
    70.0,     # J4 (forearm)
    60.0,     # J5 (wrist)
    50.0,     # J6 (flange)
    40.0,     # TCP / gripper
)


def _sphere_centers_batch(model, joints_batch: np.ndarray) -> list[np.ndarray]:
    """Joint-origin sphere centers per sample, [base, J1..Jn, TCP] each (N,3).

    POLYMORPHIC: for a URDFRobot use the URDF chain FK (joint origins that match
    the real robot + IK + motion); for a DH model use the DH batch FK. The DH
    skeleton's origins do NOT match the physical robot, so self-collision must use
    the URDF geometry whenever the caller passes the URDF model."""
    try:
        from .urdf_chain import URDFRobot, _urdf_consts, fk_with_joint_frames_batch_urdf
        is_urdf = isinstance(model, URDFRobot)
    except Exception:                                  # noqa: BLE001
        is_urdf = False
    if is_urdf:
        T_tcp, p_joints, _ = fk_with_joint_frames_batch_urdf(model, joints_batch)
        N = joints_batch.shape[0]
        base_p = np.broadcast_to(_urdf_consts(model)[0][:3, 3], (N, 3)).copy()
        return ([base_p]
                + [p_joints[:, i, :] for i in range(p_joints.shape[1])]
                + [T_tcp[:, :3, 3]])
    return joint_positions_batch(model, joints_batch)


def check_self_collision_spheres(
    model: RobotDHModel,
    samples: list[TrajectorySample],
    radii_mm: tuple[float, ...] = GP7_LINK_SPHERE_RADII_MM,
    min_non_adjacent_gap: int = 3,
) -> list[tuple[int, int, int, float]]:
    """Sphere-based self-collision check between non-adjacent joint spheres.

    Common pattern: each joint origin = one sphere. Two non-adjacent spheres
    (separated by >= `min_non_adjacent_gap` links) that overlap are flagged as a collision.

    Args:
        model: Robot DH model.
        samples: Trajectory to check.
        radii_mm: Sphere radius for each joint (including base + TCP).
        min_non_adjacent_gap: Minimum link separation before checking. Default 3
            (J1 vs J4, J2 vs J5, ...); smaller gaps are always close due to short
            links, causing high false-positive rates. Increase for DH models with
            very short links (e.g. GP7 wrist).

    Returns:
        List of (sample_idx, joint_i, joint_j, distance_mm). Empty = OK.
    """
    if not samples:
        return []

    # Batch FK for all samples at once (vectorized matmul) instead of N separate calls;
    # positions[p] is an array (N,3), bit-identical to joint_positions for each sample.
    joints_batch = np.array([s.joints_rad for s in samples], dtype=float)
    positions = _sphere_centers_batch(model, joints_batch)
    n = len(positions)
    # The wrist (J4,J5,J6,TCP = last 4 centers of the URDF chain) is a near-rigid
    # sub-assembly: e.g. J4<->TCP is a constant ~80mm at every pose, not a collision.
    # Skip pairs entirely inside it (else a fixed-distance rigid pair false-flags
    # every trajectory). The DH path keeps rigid_tail=0.
    try:
        from .urdf_chain import URDFRobot
        rigid_tail = 4 if isinstance(model, URDFRobot) else 0
    except Exception:                                  # noqa: BLE001
        rigid_tail = 0
    # Match radii to position count; pad with the last value if too short.
    radii = list(radii_mm[:n]) + [radii_mm[-1]] * max(0, n - len(radii_mm))
    # (N, n, 3): positions of all joints for all samples.
    P = np.stack(positions, axis=1)

    violations: list[tuple[int, int, int, float]] = []
    wrist_lo = n - rigid_tail                          # first index of the rigid tail
    for i in range(n):
        for j in range(i + min_non_adjacent_gap, n):
            if rigid_tail and i >= wrist_lo and j >= wrist_lo:
                continue                               # rigid wrist-internal pair
            thr = radii[i] + radii[j]
            diff = P[:, i, :] - P[:, j, :]
            # Vectorized squared distance as a coarse filter (superset):
            # threshold is widened so that no pair with dist < thr is missed (ULP error).
            dist_sq = np.einsum("kc,kc->k", diff, diff)
            thr_sq_pad = (thr * (1.0 + 1e-9) + 1e-6) ** 2
            for k in np.nonzero(dist_sq < thr_sq_pad)[0]:
                # Confirm with the exact formula (np.linalg.norm + < comparison), so
                # the violation list + dist values are bit-identical to a per-sample loop.
                dist = float(np.linalg.norm(P[k, i] - P[k, j]))
                if dist < thr:
                    violations.append((int(k), i, j, dist))
    # Sort by (sample, i, j): the exact order of a nested loop over samples and pairs.
    violations.sort(key=lambda t: (t[0], t[1], t[2]))
    return violations
