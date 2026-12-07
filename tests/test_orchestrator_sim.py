"""
Integration test of the Orchestrator with a simulated robot (MagicMock).

Mock robot duck-types interface (Joints, MoveJ, MoveL, MoveJ_Test, setDO,
setSpeed). All poses are world-frame numpy 4x4; the backend handles the frame
conversion.

Run:
    pytest tests/test_orchestrator_sim.py -v
"""
from __future__ import annotations

import queue
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.orchestrator.coord_conv import save_calibration
from src.orchestrator.orchestrator import Orchestrator
from src.orchestrator.state_machine import PickState


def make_detection_msg(objects):
    """Detection message in the perception queue format."""
    return {"timestamp": 0.0, "objects": objects, "fps": 20.0}


def make_object(class_name="bottle", xyz=(400, 0, 100), yaw=0.0):
    """Minimal detected object for the orchestrator."""
    return {
        "class_name": class_name,
        "pose_camera": (xyz[0], xyz[1], xyz[2], yaw),
        "confidence": 0.95,
    }


@pytest.fixture
def calibration_file(tmp_path):
    """Identity calibration file: pose_base = pose_camera."""
    path = tmp_path / "T_base_camera.npy"
    save_calibration(path, np.eye(4))
    return path


@pytest.fixture
def mock_robot():
    """Fake robot: every motion is a no-op, MoveJ_Test always reports reachable."""
    robot = MagicMock(name="MockRobot")
    robot.MoveJ_Test.return_value = 0
    return robot


@pytest.fixture
def orchestrator(calibration_file, mock_robot):
    """Orchestrator ready to run. The robot mock duck-types the backend interface.

    Robot base at (0,0,630) mm (pedestal, as in cell_layout_real.yaml) so that the
    reach envelope (927 mm) covers the whole table workspace (default xyz
    place_position=(700,120,700)).

    use_yrc_ik=True: MoveJ takes the 4x4 pose directly (controller-side IK
    convention), with no client-side DLS that has to converge, which suits a
    MagicMock.
    """
    det_queue: queue.Queue = queue.Queue(maxsize=3)
    config = {
        "calibration_path": str(calibration_file),
        "inter_trial_delay_s": 0.0,
        "gripper_delay_s": 0.0,
        "skip_reachability_check": False,    # the tests exercise the reach check
        "use_yrc_ik": True,                  # MoveJ pose passthrough
        "robot_base_xyz_mm": (0.0, 0.0, 630.0),  # matches the cell-layout pedestal
    }
    return Orchestrator(det_queue, config=config, robot=mock_robot)


class TestSelectObjects:
    def test_transforms_to_base_frame(self, orchestrator):
        msg = make_detection_msg([make_object(xyz=(100, 200, 300))])
        objs = orchestrator._select_objects(msg)
        # Identity calibration: pose_base == pose_camera xyz.
        np.testing.assert_array_almost_equal(objs[0]["pose_base"], [100, 200, 300])

    def test_sorts_top_object_first(self, orchestrator):
        msg = make_detection_msg([
            make_object("bottle", xyz=(400, 0, 50)),
            make_object("cup", xyz=(400, 0, 250)),
        ])
        objs = orchestrator._select_objects(msg)
        assert objs[0]["class_name"] == "cup"  # higher Z is picked first


class TestGripperCcLink:
    """CC-Link path: 2 solenoid (clamp/unclamp) + 3 sensors (X503/X504/X505)."""

    def _make_orch(self, calibration_file, mock_robot, **cc_overrides):
        cc = {
            "clamp_bit": 30010, "unclamp_bit": 30011,
            "clamp_sensor_bit": 30050, "unclamp_sensor_bit": 30051,
            "detect_bit": 30052,
            "wait_sensor_timeout_s": 0.1,
            "wait_sensor_poll_s": 0.01,
            "require_detect_on_close": True,
            **cc_overrides,
        }
        # MagicMock has set_io/read_io auto-created; read_io returns 1 by default
        mock_robot.read_io = MagicMock(return_value=1)
        mock_robot.set_io = MagicMock()
        return Orchestrator(
            queue.Queue(maxsize=3),
            config={"calibration_path": str(calibration_file),
                    "gripper_cc_link": cc, "gripper_delay_s": 0.0,
                    "inter_trial_delay_s": 0.0},
            robot=mock_robot,
        )

    def test_close_sets_clamp_bit_after_unclamp_off(self, calibration_file, mock_robot):
        """Cylinder safety: UnClamp off first, then Clamp on."""
        orch = self._make_orch(calibration_file, mock_robot)
        orch._gripper(close=True, obj_class=None)
        # Order: set_io(unclamp_bit, 0) before set_io(clamp_bit, 1)
        calls = mock_robot.set_io.call_args_list
        assert calls[0].args == (30011, 0)              # unclamp OFF
        assert calls[1].args == (30010, 1)              # clamp ON

    def test_open_sets_unclamp_bit_after_clamp_off(self, calibration_file, mock_robot):
        orch = self._make_orch(calibration_file, mock_robot)
        orch._gripper(close=False, obj_class=None)
        calls = mock_robot.set_io.call_args_list
        assert calls[0].args == (30010, 0)              # clamp OFF
        assert calls[1].args == (30011, 1)              # unclamp ON

    def test_grasp_fail_when_detect_sensor_off(self, calibration_file, mock_robot):
        """X505 detect OFF on close raises grasp_failed."""
        orch = self._make_orch(calibration_file, mock_robot)
        # read_io returns 1 for the position sensor (clamp_sensor), 0 for detect
        def read_io_mock(bit):
            return 0 if bit == 30052 else 1
        mock_robot.read_io.side_effect = read_io_mock
        with pytest.raises(RuntimeError, match="grasp_failed"):
            orch._gripper(close=True, obj_class=None)

    def test_sensor_timeout_raises(self, calibration_file, mock_robot):
        """Position sensor not ON within the timeout raises gripper_timeout."""
        orch = self._make_orch(calibration_file, mock_robot)
        mock_robot.read_io.return_value = 0              # never ON
        with pytest.raises(RuntimeError, match="gripper_timeout"):
            orch._gripper(close=True, obj_class=None)

    def test_require_detect_false_allows_no_object(self, calibration_file, mock_robot):
        """require_detect_on_close=False skips the detect check."""
        orch = self._make_orch(calibration_file, mock_robot, require_detect_on_close=False)
        mock_robot.read_io.side_effect = lambda bit: 0 if bit == 30052 else 1
        orch._gripper(close=True, obj_class=None)        # no raise


class TestRunOneCycle:
    def test_successful_pick(self, orchestrator):
        orchestrator.queue.put(make_detection_msg([make_object()]))
        ok = orchestrator.run_one_cycle(trial_id=1)
        assert ok is True
        assert orchestrator.stats["successful"] == 1
        assert orchestrator.sm.state == PickState.DONE

    def test_no_objects_fails_gracefully(self, orchestrator):
        orchestrator.queue.put(make_detection_msg([]))
        ok = orchestrator.run_one_cycle(trial_id=1)
        assert ok is False
        # A detection-miss IS a counted attempt + failure (dropping it from both
        # counters would inflate the success rate and under-count trials).
        assert orchestrator.stats["attempted"] == 1
        assert orchestrator.stats["failed"] == 1
        assert orchestrator.stats["successful"] == 0

    def test_empty_queue_times_out(self, orchestrator):
        orchestrator.config["detection_timeout_s"] = 0.1
        ok = orchestrator.run_one_cycle(trial_id=1)
        assert ok is False

    def test_unreachable_object_skipped(self, orchestrator):
        """The GP7 reach envelope is ~927mm from the base (0,0,630). An object at
        (4000, 0, 0) lies sqrt(4000² + 630²) ≈ 4050 mm from the base, certainly outside."""
        orchestrator.queue.put(make_detection_msg([make_object(xyz=(4000, 0, 0))]))
        ok = orchestrator.run_one_cycle(trial_id=1)
        assert ok is False
        assert orchestrator.stats["successful"] == 0


class TestRunNTrials:
    def test_runs_all_trials(self, orchestrator):
        for _ in range(3):
            orchestrator.queue.put(make_detection_msg([make_object()]))
        stats = orchestrator.run_n_trials(3)
        assert stats["attempted"] == 3
        assert stats["successful"] == 3
        assert stats["success_rate"] == pytest.approx(1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestPickZReachesTheCommand:
    """The table clamp and the floor must change the pose the robot is sent to.

    Both can be computed and logged while the line that writes them into the
    commanded pose is missing. A test of a helper does not notice that, so these
    tests look at the motion.
    """

    TABLE = 593.9
    BASE_Z = 630.0

    def _grasp_z(self, calibration_file, mock_robot, class_name, top_z):
        config = {
            "calibration_path": str(calibration_file),
            "inter_trial_delay_s": 0.0,
            "gripper_delay_s": 0.0,
            "use_yrc_ik": True,
            "robot_base_xyz_mm": (0.0, 0.0, self.BASE_Z),
            "table_top_z_mm": self.TABLE,
            "table_safety_margin_mm": 20.0,
            "grasp_depth_offset_mm": 0.0,
            "height_tolerance_mm": 20.0,
            "class_sizes_mm": {"inox_box": [[180, 85, 40]],
                               "wood_box": [[190, 190, 150]]},
        }
        orch = Orchestrator(queue.Queue(maxsize=3), config=config,
                            robot=mock_robot)
        orch.queue.put(make_detection_msg(
            [make_object(class_name, xyz=(500, 0, top_z))]))
        assert orch.run_one_cycle(trial_id=1) is True
        # A MagicMock answers to every attribute, so the cycle takes the fixed
        # DTWINRUN path, the one the real experiment uses. Its P000 is the pick
        # pose, a 4x4 in the robot base frame, BASE_Z above the world origin.
        call = mock_robot.backend.run_dtwinrun_motion.call_args
        assert call is not None
        return float(np.asarray(call.kwargs["pick_T_base"])[2, 3]) + self.BASE_Z

    def test_a_reading_at_the_table_is_held_20_mm_above_it(
            self, calibration_file, mock_robot):
        z = self._grasp_z(calibration_file, mock_robot, "inox_box", 600.0)
        assert z == pytest.approx(self.TABLE + 20.0)

    def test_a_collapsed_reading_of_a_tall_part_is_held_at_the_floor(
            self, calibration_file, mock_robot):
        # wood: floor at 150 - 20 = 130 mm above the table, where the table
        # clamp alone would have let 650 through.
        z = self._grasp_z(calibration_file, mock_robot, "wood_box", 650.0)
        assert z == pytest.approx(self.TABLE + 130.0)

    def test_a_sound_reading_is_left_where_it_is(
            self, calibration_file, mock_robot):
        # Development session B3, 14 Oct 2026, trial 24: inox read at 631.2 mm and
        # picked.
        z = self._grasp_z(calibration_file, mock_robot, "inox_box", 631.2)
        assert z == pytest.approx(631.2)
