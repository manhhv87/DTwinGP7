"""
check_workspace.py

Checks that the Robot Panel WorkSpace (the "kidney"-shaped reach envelope + the R233
inner void) is correct, by comparing the mesh envelope (as the app builds it: J1 applied
analytically) with an independent FK (sweeping the real J1 too and measuring the reach
radius in each direction) and with the reference points of datasheet HW1483944
Fig 5-3(b). The two methods differ, so if they agree the envelope is correct.

Run:  .venv\\Scripts\\python.exe scripts\\check_workspace.py
No OpenGL needed (geometry only, no window is opened).
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np

try:                                   # the Windows console is often cp1252: force UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:                      # noqa: BLE001
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.orchestrator.viewports.gp7_app_qt import GP7AppQt
from src.orchestrator.kinematics.urdf_chain import gp7_urdf, link_frames_urdf

TOL_MM = 80.0          # allowed mesh vs FK difference (robot ~900 mm, so ~9%)
AZ = (0, 45, 90, 135, 180, 225, 270, 315)

# GP7 datasheet reference points (HW1483944 Fig 5-3(b)), P-point = wrist center,
# relative to the floor the base stands on.
DS_R927 = 927.0        # outer horizontal reach
DS_TOP = 1217.0        # envelope top
DS_BOTTOM = -476.0     # envelope bottom
DS_R233 = 233.0        # inner void radius
BASE_Z = 330.0         # height of the J2 (L) axis above the floor: z_relFloor = z_FK + 330


def _build_meshes(mode: str = "wrist"):
    m = gp7_urdf(base_xyz_mm=(0.0, 0.0, 0.0))
    stub = types.SimpleNamespace(
        _model=m, _base_xyz=(0.0, 0.0, 0.0),
        _tool_frames=[("flange", np.eye(4))], _tool_idx=0,
        _reach_envelope_cache={})
    outer, inner = GP7AppQt._compute_reach_envelope_mesh.__get__(stub)(mode)
    return m, outer, inner


def _fk_maxr(model, az_deg, j2_filter) -> float:
    """Farthest horizontal reach radius in one direction, sweeping the real J1, J2, J3
    (ground truth)."""
    jl = [(j.joint_min, j.joint_max) for j in model.joints]
    best = 0.0
    for q1 in np.linspace(jl[0][0], jl[0][1], 120):
        for qL in np.linspace(jl[1][0], jl[1][1], 22):
            if not j2_filter(qL):
                continue
            for qU in np.linspace(jl[2][0], jl[2][1], 22):
                p = dict(link_frames_urdf(model, [q1, qL, qU, 0, 0, 0]))["link_B"][:3, 3]
                r = math.hypot(p[0], p[1])
                a = math.degrees(math.atan2(p[1], p[0]))
                if abs(((a - az_deg + 180) % 360) - 180) < 6 and r > best:
                    best = r
    return best


def _fk_minr_band(model, zlo_mm, zhi_mm) -> float:
    """Horizontal reach radius closest to the axis within a height band (FK z, before +330)."""
    jl = [(j.joint_min, j.joint_max) for j in model.joints]
    best = 1e9
    for q1 in np.linspace(jl[0][0], jl[0][1], 24):
        for qL in np.linspace(jl[1][0], jl[1][1], 30):
            for qU in np.linspace(jl[2][0], jl[2][1], 36):
                p = dict(link_frames_urdf(model, [q1, qL, qU, 0, 0, 0]))["link_B"][:3, 3]
                if zlo_mm <= p[2] <= zhi_mm:
                    r = math.hypot(p[0], p[1])
                    if 1.0 <= r < best:
                        best = r
    return best if best < 1e9 else 0.0


def _mesh_maxr(mesh, az_deg) -> float:
    P = mesh.points
    a = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    r = np.hypot(P[:, 0], P[:, 1]) * 1000.0
    sel = r[np.abs(((a - az_deg + 180) % 360) - 180) < 6]
    return float(sel.max()) if len(sel) else 0.0


def _mesh_minr_band(mesh, zlo_mm, zhi_mm) -> float:
    P = mesh.points
    z = P[:, 2] * 1000.0
    r = np.hypot(P[:, 0], P[:, 1]) * 1000.0
    sel = r[(z >= zlo_mm) & (z <= zhi_mm)]
    return float(sel.min()) if len(sel) else 0.0


def main() -> int:
    m, kidney, inner = _build_meshes("wrist")
    print(f"GP7 WorkSpace check: single envelope (kidney + R233 void), tol +/-{TOL_MM:.0f} mm\n")

    # 1) Outer shell: mesh vs FK in 8 directions
    print(f"{'azimuth':>8} | {'OUTER mesh':>10} {'FK(all)':>8} {'diff':>6}")
    print("-" * 40)
    ok = True
    for az in AZ:
        om, of = _mesh_maxr(kidney, az), _fk_maxr(m, az, lambda q: True)
        do = abs(om - of)
        ok &= do <= TOL_MM
        print(f"{az:4} deg | {om:10.0f} {of:8.0f} {do:6.0f}")

    # 2) Datasheet reference points (z from the floor under the base = z_FK + 330)
    P = kidney.points
    z_rel = P[:, 2] * 1000.0 + BASE_Z
    top, bottom = float(z_rel.max()), float(z_rel.min())
    rmax = float((np.hypot(P[:, 0], P[:, 1]) * 1000.0).max())
    # R233 void: rmin in the middle band (raw FK z around 0); FK as the cross-check
    void_mesh = _mesh_minr_band(kidney, -40.0, 40.0)
    void_fk = _fk_minr_band(m, -40.0, 40.0)
    checks = [
        ("Outer reach (R927)", rmax, DS_R927, 30.0),
        ("Envelope top", top, DS_TOP, 30.0),
        ("Envelope bottom", bottom, DS_BOTTOM, 30.0),
        ("Inner void (R233)", void_mesh, DS_R233, 50.0),
    ]
    print("\nComparison with datasheet HW1483944 Fig 5-3(b):")
    print(f"{'reference':>26} | {'mesh':>7} {'datasheet':>10} {'diff':>6}")
    print("-" * 56)
    ds_ok = True
    for name, val, ds, tol in checks:
        d = abs(val - ds)
        ds_ok &= d <= tol
        print(f"{name:>26} | {val:7.0f} {ds:10.0f} {d:6.0f}")
    print(f"  (void from the FK cross-check = {void_fk:.0f} mm)")

    # 3) Geometric properties: the envelope is one surface (no separate inner
    #    surface); the void lies inside the shell; the shell is dented at the rear.
    single = inner is None
    dent_inside = void_mesh < rmax - 400
    rear_dent = _mesh_maxr(kidney, 0) > _mesh_maxr(kidney, 180) + 50
    print("\nProperties:")
    print(f"  Single envelope (inner=None)?    {'YES' if single else 'NO'}")
    print(f"  Void inside the outer shell?     {'YES' if dent_inside else 'NO'}")
    print(f"  Shell dented at the rear?        {'YES' if rear_dent else 'NO'}")

    verdict = ok and ds_ok and single and dent_inside and rear_dent
    print("\n" + ("PASS: envelope matches FK + datasheet."
                  if verdict else
                  "FAIL: deviations found, see the tables above."))
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
