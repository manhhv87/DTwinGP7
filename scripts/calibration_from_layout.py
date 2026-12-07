#!/usr/bin/env python
"""
calibration_from_layout.py

Generate a sim calibration file (T_BC as .npy) from the camera pose of a cell layout.

In sim, the position + orientation of the virtual camera are known exactly from the
cell layout (camera.pose in YAML), so no real ChArUco calibration is needed.

This script:
  1. Reads camera.pose from the cell layout given by --config
  2. Computes T_BC = camera pose in the world frame (mm + radians)
  3. Saves it to --output (default config/calibration/T_base_camera.npy)

An existing --output file is kept unless --force is given. In this repository the
default file holds the measured hand-eye calibration that real runs read, so write
a sim calibration to another file and point calibration_path of the experiment
config at it. A cell layout without a camera block (such as config/cell_layout.yaml)
has no pose to write.

References:
  - Real mode: run scripts/02_run_calibration.py with the ChArUco board.
  - Orchestrator loads this file via coord_conv.load_calibration().

Convention:
  - T_BC is a 4x4 homogeneous matrix, translation units in mm.
  - p_world = T_BC @ p_camera (p_camera in mm from postprocess.deproject_pixel).
  - Grasp targets stay in the world frame. SimRobot takes them as they are; for the
    HSE backend the orchestrator converts them to the robot base frame with the robot
    pose of the cell layout (frame_convert.world_to_robot_base).

Usage:
    python scripts/calibration_from_layout.py --config config/cell_layout_real.yaml \\
        --output config/calibration/T_base_camera_sim.npy
    python scripts/calibration_from_layout.py --config <cell layout> --output <file> --force
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.cell.cell_models import CellConfig  # noqa: E402
from src.cell.pose_utils import make_homogeneous  # noqa: E402
from src.orchestrator.coord_conv import save_calibration  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config",
        default="config/cell_layout.yaml",
        help="Path to cell layout YAML (default: config/cell_layout.yaml)",
    )
    p.add_argument(
        "--output",
        default="config/calibration/T_base_camera.npy",
        help="Path to output .npy (default: config/calibration/T_base_camera.npy)",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite --output if it exists (default: refuse and keep the file).",
    )
    return p.parse_args()


def main() -> int:
    # The Windows console defaults to cp1252; force UTF-8 so non-ASCII text prints.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    args = parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    print(f"Reading cell config: {cfg_path}")
    cfg = CellConfig.from_yaml(cfg_path)
    cam = cfg.camera
    if cam is None:
        print(f"{cfg_path} has no camera block, so there is no camera pose to write. "
              f"Pass a cell layout with camera.pose, e.g. config/cell_layout_real.yaml.",
              file=sys.stderr)
        return 1
    if cam.pose is None:
        print(f"camera.pose not found in {cfg_path}", file=sys.stderr)
        return 1

    # T_BC = camera pose in world frame (mm + degrees -> 4x4, mm).
    T_BC = make_homogeneous(cam.pose.xyz_mm, cam.pose.rpy_deg)

    if out_path.exists() and not args.force:
        print(f"{out_path} exists and was not overwritten: it may be the measured "
              f"hand-eye calibration of the real cell. Pass another --output, or --force "
              f"to replace it.", file=sys.stderr)
        return 1

    save_calibration(out_path, T_BC)

    print(f"Saved T_BC ({T_BC.shape}) -> {out_path}")
    print(f"  Camera world position (mm): {T_BC[:3, 3].round(1).tolist()}")
    print(f"  Camera world rpy (deg):     {list(cam.pose.rpy_deg)}")
    print()
    print("Sanity: camera point (0, 0, z_depth_mm) projected to world:")
    for z_mm in (0, 100, 700):
        p_cam = np.array([0, 0, z_mm, 1])
        p_world = T_BC @ p_cam
        print(f"  z_cam={z_mm:4d}mm -> world {p_world[:3].round(1).tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
